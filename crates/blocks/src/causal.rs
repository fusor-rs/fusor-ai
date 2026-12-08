//! The causal convolution of the streaming audio blocks (`seanet`, `code2wav`): output row `t`
//! is one matrix times the input rows `t − (window − 1) · dilation ..= t` spaced `dilation`
//! apart, oldest first (the rows before the first are the history, zeros at the start).
//!
//! A transposed conv with kernel `w · s` and stride `s` is such a conv with window `w` whose
//! output row holds the next `s` time steps (its `s` phases), so a row's outputs are final as
//! soon as it is computed: no overlap-add, no pending partial sums. The compiler lays out each
//! matrix as `[phases · out, window · in]` (rows phase-major, columns oldest input first).

use std::ops::Range;

use kernels::{COLUMN_ALIGN, Input, Linear, MatrixStorage, QUAD, QuantizedRows};
use team::{Ctx, SharedBuf};

/// A causal convolution as one matrix: output row `t` holds `phases` time steps of `outputs`
/// channels, from `window` input rows of `inputs` channels.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CausalConv {
    pub(crate) window: usize,
    pub(crate) phases: usize,
    pub(crate) inputs: usize,
    pub(crate) outputs: usize,
    /// Input rows between one tap and the next.
    pub(crate) dilation: usize,
}

impl CausalConv {
    /// Values of one output row.
    pub(crate) fn row(&self) -> usize {
        self.phases * self.outputs
    }

    /// Input rows the conv keeps between calls: the history.
    pub(crate) fn kept(&self) -> usize {
        (self.window - 1) * self.dilation
    }
}

/// One thread's working memory for `project`.
#[derive(Default)]
pub(crate) struct Scratch {
    window: Vec<f32>,
    quant: QuantizedRows,
    band: QuantizedRows,
}

/// One conv's call: `rows` input rows of `input` after its `history`, the results into `target`
/// (`conv.row()` values per row).
pub(crate) struct Product<'call> {
    pub(crate) conv: &'call CausalConv,
    pub(crate) linear: &'call Linear,
    pub(crate) rows: usize,
    pub(crate) history: &'call SharedBuf,
    pub(crate) input: &'call SharedBuf,
    pub(crate) target: &'call SharedBuf,
}

/// This thread's share of a conv: split by output columns while there are fewer rows than
/// columns (whole units of `COLUMN_ALIGN`) and by rows after. Writes the results of the rows and
/// columns it returns.
pub(crate) fn project(
    ctx: &Ctx,
    product: &Product,
    scratch: &mut Scratch,
) -> (Range<usize>, Range<usize>) {
    let matrix = product.linear.matrix();
    let (mine, cols) = split(ctx, product.rows, matrix.rows);
    let input = prepare_input(product, &mine, scratch);
    let row_width = product.conv.row();
    let target = product.target;
    let first = mine.start;
    if cols.start.is_multiple_of(QUAD) && cols.end.is_multiple_of(QUAD) {
        product
            .linear
            .project_quads(&input, cols.clone(), |row, col, values| {
                let at = (first + row) * row_width + col;
                target.part(at..at + QUAD).copy_from_slice(&values);
            });
    } else {
        product
            .linear
            .project(&input, cols.clone(), |row, col, value| {
                target.set((first + row) * row_width + col, value);
            });
    }
    (mine, cols)
}

fn split(ctx: &Ctx, rows: usize, outputs: usize) -> (Range<usize>, Range<usize>) {
    let by_columns = rows < outputs && outputs.is_multiple_of(COLUMN_ALIGN);
    if by_columns {
        (0..rows, ctx.split(outputs, COLUMN_ALIGN))
    } else {
        (ctx.split(rows, 1), 0..outputs)
    }
}

/// Prepares `mine`'s windows as `product.linear`'s input: zero-copy when `window == 1`, or
/// pixel-once quantized band when each input row is whole quantization groups.
fn prepare_input<'call>(
    product: &'call Product<'call>,
    mine: &Range<usize>,
    scratch: &'call mut Scratch,
) -> Input<'call> {
    let conv = product.conv;
    let matrix = product.linear.matrix();
    if conv.window == 1 {
        let span = mine.start * conv.inputs..mine.end * conv.inputs;
        return scratch.quant.input(&matrix, &product.input.read()[span]);
    }
    if let MatrixStorage::Quant { format, .. } = matrix.storage
        && !mine.is_empty()
        && conv.inputs.is_multiple_of(format.group())
    {
        return quantize_band(product, mine, format, scratch);
    }
    scratch.window.resize(mine.len() * matrix.cols, 0.0);
    for (row, window) in mine
        .clone()
        .zip(scratch.window.chunks_exact_mut(matrix.cols))
    {
        gather(product, row, window);
    }
    scratch.quant.input(&matrix, &scratch.window)
}

fn quantize_band<'call>(
    product: &'call Product<'call>,
    mine: &Range<usize>,
    format: kernels::QuantFormat,
    scratch: &'call mut Scratch,
) -> Input<'call> {
    let conv = product.conv;
    let kept = conv.kept();
    let first = mine.start;
    let end = mine.end + kept;
    let hist = &product.history.read()[first.min(kept) * conv.inputs..end.min(kept) * conv.inputs];
    let fresh = &product.input.read()
        [first.saturating_sub(kept) * conv.inputs..end.saturating_sub(kept) * conv.inputs];
    let band = scratch.band.quantize(format, [hist, fresh].into_iter());
    let taps = mine
        .clone()
        .flat_map(|row| (0..conv.window).map(move |tap| Some(row + tap * conv.dilation - first)));
    Input::Quant(scratch.quant.gather(&band, conv.inputs, taps))
}

/// The product of `linear` over `rows` windows (`gather(row, window)` fills a row's), this
/// thread's share of it, stored by `store(row, col, value)`. Returns the rows and columns the
/// thread stored.
pub(crate) fn project_windows(
    ctx: &Ctx,
    (linear, rows): (&Linear, usize),
    scratch: &mut Scratch,
    gather: impl Fn(usize, &mut [f32]),
    store: impl Fn(usize, usize, f32),
) -> (Range<usize>, Range<usize>) {
    let matrix = linear.matrix();
    let (mine, cols) = split(ctx, rows, matrix.rows);
    scratch.window.resize(mine.len() * matrix.cols, 0.0);
    for (row, window) in mine
        .clone()
        .zip(scratch.window.chunks_exact_mut(matrix.cols))
    {
        gather(row, window);
    }
    let input = scratch.quant.input(&matrix, &scratch.window);
    let first = mine.start;
    linear.project(&input, cols.clone(), |row, col, value| {
        store(first + row, col, value);
    });
    (mine, cols)
}

/// The input rows a conv's output row `row` reads, oldest first, from its history and its input.
fn gather(product: &Product, row: usize, window: &mut [f32]) {
    let conv = product.conv;
    let (history, input) = (product.history.read(), product.input.read());
    let kept = conv.kept();
    for (tap, values) in window.chunks_exact_mut(conv.inputs).enumerate() {
        let source = row + tap * conv.dilation;
        let rows = if source < kept {
            &history[source * conv.inputs..]
        } else {
            &input[(source - kept) * conv.inputs..]
        };
        values.copy_from_slice(&rows[..conv.inputs]);
    }
}

/// Makes the last `conv.kept()` rows of the history followed by the first `rows` rows of `input`
/// the conv's history.
pub(crate) fn keep(conv: &CausalConv, input: &SharedBuf, rows: usize, history: &SharedBuf) {
    let kept = conv.kept() * conv.inputs;
    let end = rows * conv.inputs;
    let history = history.part(0..kept);
    let input = &input.read()[..end];
    match end.checked_sub(kept) {
        Some(skipped) => history.copy_from_slice(&input[skipped..]),
        None => {
            history.copy_within(end.., 0);
            history[kept - end..].copy_from_slice(input);
        }
    }
}
