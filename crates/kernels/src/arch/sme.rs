#![cfg_attr(
    target_os = "macos",
    expect(
        unsafe_code,
        reason = "SME2 assembly kernels and runtime feature detection"
    )
)]

#[cfg(not(target_os = "macos"))]
use std::ops::Range;

#[cfg(not(target_os = "macos"))]
use crate::matmul::Quantized;
#[cfg(not(target_os = "macos"))]
use crate::quant::QUAD;
use crate::quant::QuantFormat;

/// Minimum activation rows before `quant_matmul` dispatches to SME2 for `format`.
pub(crate) const fn quant_min_rows(format: QuantFormat) -> usize {
    match format {
        QuantFormat::Q7b32 | QuantFormat::Q4b32 => 10,
        QuantFormat::T2b128 => 5,
    }
}

/// Quantized weight matrix view passed into the SME2 kernel.
#[cfg_attr(
    not(target_os = "macos"),
    expect(
        dead_code,
        reason = "constructed by matmul::quant_matmul before the non-macOS unreachable stub"
    )
)]
pub(crate) struct QuantMatrix<'a> {
    pub(crate) format: QuantFormat,
    pub(crate) quants: &'a [u8],
    pub(crate) scales: &'a [f32],
    pub(crate) width: usize,
}

#[cfg(not(target_os = "macos"))]
pub(crate) fn available() -> bool {
    false
}

#[cfg(not(target_os = "macos"))]
pub(crate) fn f32_matmul(
    _weights: (&[f32], usize),
    _x: &[f32],
    _cols: Range<usize>,
    _store: impl FnMut(usize, usize, [f32; QUAD]),
) {
    unreachable!("SME2 is only enabled when available()")
}

#[cfg(not(target_os = "macos"))]
pub(crate) fn quant_matmul(
    _weights: &QuantMatrix<'_>,
    _x: &Quantized,
    _rows: usize,
    _cols: Range<usize>,
    _store: impl FnMut(usize, usize, [f32; QUAD]),
) {
    unreachable!("SME2 is only enabled when available()")
}

#[cfg(target_os = "macos")]
mod macos {
    use std::arch::aarch64::{
        float32x4_t, vcombine_f32, vdupq_n_f32, vfmaq_f32, vget_high_f32, vget_low_f32,
        vgetq_lane_f32, vld1q_f32, vtrn1q_f32, vtrn2q_f32,
    };
    use std::arch::global_asm;
    use std::ffi::{CStr, c_void};
    use std::mem::MaybeUninit;
    use std::ops::Range;
    use std::ptr::null;
    use std::sync::atomic::{AtomicU8, Ordering};

    use super::QuantMatrix;
    use crate::matmul::Quantized;
    use crate::quant::{BLOCK, QUAD, QuantFormat, TERNARY_GROUP};

    /// Minimum activation rows before `f32_matmul` dispatches to SME2.
    const F32_MIN_ROWS: usize = 5;

    const SVL_BYTES: usize = 64;
    const TILE: usize = 32;
    const F32_M_BLOCK: usize = 64;
    const F32_N_BLOCK: usize = 256;
    const F32_K_TILE: usize = 128;
    const TILE_FLOATS: usize = TILE * TILE;
    const MAX_QUANT_BLOCKS: usize = 128;
    const QUADS_PER_TILE: usize = TILE / QUAD;
    const BLOCK_PACK_BYTES: usize = TILE * BLOCK;
    const QUANT_BATCH_GROUPS: usize = 8;

    static AVAILABLE: AtomicU8 = AtomicU8::new(0);

    pub(crate) fn available() -> bool {
        match AVAILABLE.load(Ordering::Relaxed) {
            2 => true,
            1 => false,
            _ => {
                let detected = detect_sme2();
                AVAILABLE.store(if detected { 2 } else { 1 }, Ordering::Relaxed);
                detected
            }
        }
    }

    fn sysctl_flag(name: &CStr) -> bool {
        let mut value: u32 = 0;
        let mut len = size_of::<u32>();
        // SAFETY: `name` is a valid NUL-terminated C string; `value` and `len` are valid stack
        // destinations matching `len`.
        let status = unsafe {
            sysctlbyname(
                name.as_ptr(),
                (&raw mut value).cast::<c_void>(),
                &raw mut len,
                null(),
                0,
            )
        };
        status == 0 && value == 1
    }

    fn detect_sme2() -> bool {
        if !sysctl_flag(c"hw.optional.arm.FEAT_SME") || !sysctl_flag(c"hw.optional.arm.FEAT_SME2") {
            return false;
        }
        // SAFETY: `FEAT_SME` was confirmed present by `sysctlbyname`, so `rdsvl` is valid.
        unsafe { fusor_sme_read_svl() == SVL_BYTES }
    }

    #[repr(C)]
    struct F32PanelArgs {
        a_ptr: *const f32,
        b_ptr: *const f32,
        c_ptr: *mut f32,
        a_pack: *mut f32,
        b_pack: *mut f32,
        width: usize,
        m_cur: usize,
        n_valid: usize,
        n_tiles: usize,
    }

    #[repr(C)]
    struct QuantTileArgs {
        a_pack: *const u8,
        a_scales: *const f32,
        dots_buf: *mut i32,
        scales_buf: *mut f32,
        sums: *mut f32,
        q_ptrs: [*const u8; QUADS_PER_TILE],
        s_ptrs: [*const f32; QUADS_PER_TILE],
        groups: usize,
        accumulate: usize,
    }

    pub(crate) fn f32_matmul(
        (weights, width): (&[f32], usize),
        x: &[f32],
        cols: Range<usize>,
        mut store: impl FnMut(usize, usize, [f32; QUAD]),
    ) {
        if width == 0 || cols.is_empty() {
            return;
        }
        let rows = x.len() / width;
        if rows < F32_MIN_ROWS {
            f32_matmul_narrow((weights, width), x, cols, store);
            return;
        }
        let outputs = weights.len() / width;
        let mut c_buf = [MaybeUninit::<f32>::uninit(); F32_M_BLOCK * F32_N_BLOCK];
        let mut a_pack = [MaybeUninit::<f32>::uninit(); F32_M_BLOCK * F32_K_TILE];
        let mut b_pack = [MaybeUninit::<f32>::uninit(); TILE * F32_K_TILE];

        for row_start in (0..rows).step_by(F32_M_BLOCK) {
            let m_cur = (rows - row_start).min(F32_M_BLOCK);
            for col_start in cols.clone().step_by(F32_N_BLOCK) {
                let n_cols = (cols.end - col_start).min(F32_N_BLOCK);
                let n_tiles = n_cols.div_ceil(TILE);
                let n_valid = outputs.saturating_sub(col_start).min(n_cols);
                let b_base = if n_valid > 0 {
                    // SAFETY: `col_start < outputs`, so `col_start * width < weights.len()`.
                    unsafe { weights.as_ptr().add(col_start * width) }
                } else {
                    weights.as_ptr()
                };
                let args = F32PanelArgs {
                    // SAFETY: `row_start < rows`, so `row_start * width < x.len()`.
                    a_ptr: unsafe { x.as_ptr().add(row_start * width) },
                    b_ptr: b_base,
                    c_ptr: c_buf.as_mut_ptr().cast(),
                    a_pack: a_pack.as_mut_ptr().cast(),
                    b_pack: b_pack.as_mut_ptr().cast(),
                    width,
                    m_cur,
                    n_valid,
                    n_tiles,
                };
                // SAFETY: `args` pointers cover `m_cur * width`, `n_valid * width`, and the
                // stack scratch buffers; SME2 with SVL=64 was verified by `available()`.
                unsafe { fusor_sme_f32_panel(&raw const args) };
                emit_f32_panel(
                    &c_buf,
                    (row_start, m_cur),
                    (col_start, n_cols, n_tiles),
                    &mut store,
                );
            }
        }
    }

    fn f32_matmul_narrow(
        (weights, width): (&[f32], usize),
        x: &[f32],
        cols: Range<usize>,
        mut store: impl FnMut(usize, usize, [f32; QUAD]),
    ) {
        let (outputs, rows) = (weights.len() / width, x.len() / width);
        let chunks = width / QUAD;
        let tail = chunks * QUAD;
        for first in cols.step_by(QUAD) {
            let valid = outputs.saturating_sub(first).min(QUAD);
            let weight_rows: [&[f32]; QUAD] = std::array::from_fn(|lane| {
                let col = (first + lane).min(outputs - 1);
                &weights[col * width..(col + 1) * width]
            });
            // SAFETY: every weight row and activation row has `width` f32s (`chunks * 4 <= width`).
            let acc = unsafe {
                let mut sums = [vdupq_n_f32(0.0); F32_MIN_ROWS];
                for chunk in 0..chunks {
                    let at = chunk * QUAD;
                    let cols_k = transpose_4x4(weight_rows, at);
                    for (row, sum) in sums[..rows].iter_mut().enumerate() {
                        let act = x.as_ptr().add(row * width + at);
                        *sum = vfmaq_f32(*sum, cols_k[0], vdupq_n_f32(*act));
                        *sum = vfmaq_f32(*sum, cols_k[1], vdupq_n_f32(*act.add(1)));
                        *sum = vfmaq_f32(*sum, cols_k[2], vdupq_n_f32(*act.add(2)));
                        *sum = vfmaq_f32(*sum, cols_k[3], vdupq_n_f32(*act.add(3)));
                    }
                }
                sums
            };
            for (row, &sum) in acc[..rows].iter().enumerate() {
                let row_x = &x[row * width..(row + 1) * width];
                let mut values = finish_narrow_quad(sum, weight_rows, row_x, tail);
                values[valid..].fill(0.0);
                store(row, first, values);
            }
        }
    }

    fn finish_narrow_quad(
        sum: float32x4_t,
        weight_rows: [&[f32]; QUAD],
        row_x: &[f32],
        tail: usize,
    ) -> [f32; QUAD] {
        // SAFETY: NEON is always available on aarch64.
        let mut values = unsafe {
            [
                vgetq_lane_f32::<0>(sum),
                vgetq_lane_f32::<1>(sum),
                vgetq_lane_f32::<2>(sum),
                vgetq_lane_f32::<3>(sum),
            ]
        };
        for (k_idx, &act) in row_x.iter().enumerate().skip(tail) {
            for (lane, slot) in values.iter_mut().enumerate() {
                *slot = act.mul_add(weight_rows[lane][k_idx], *slot);
            }
        }
        values
    }

    /// Loads 4 consecutive f32s from 4 weight rows at `offset` and transposes them into 4 k-vectors.
    ///
    /// # Safety
    /// Every slice in `rows` has at least `offset + 4` readable f32s.
    #[inline(always)]
    unsafe fn transpose_4x4(rows: [&[f32]; QUAD], offset: usize) -> [float32x4_t; QUAD] {
        // SAFETY: caller guarantees `offset + 4 <= row.len()` for every row; NEON loads unaligned.
        unsafe {
            let r0 = vld1q_f32(rows[0].as_ptr().add(offset));
            let r1 = vld1q_f32(rows[1].as_ptr().add(offset));
            let r2 = vld1q_f32(rows[2].as_ptr().add(offset));
            let r3 = vld1q_f32(rows[3].as_ptr().add(offset));
            let t0 = vtrn1q_f32(r0, r1);
            let t1 = vtrn2q_f32(r0, r1);
            let t2 = vtrn1q_f32(r2, r3);
            let t3 = vtrn2q_f32(r2, r3);
            [
                vcombine_f32(vget_low_f32(t0), vget_low_f32(t2)),
                vcombine_f32(vget_low_f32(t1), vget_low_f32(t3)),
                vcombine_f32(vget_high_f32(t0), vget_high_f32(t2)),
                vcombine_f32(vget_high_f32(t1), vget_high_f32(t3)),
            ]
        }
    }

    fn emit_f32_panel(
        c_buf: &[MaybeUninit<f32>; F32_M_BLOCK * F32_N_BLOCK],
        (row_start, m_cur): (usize, usize),
        (col_start, n_cols, n_tiles): (usize, usize, usize),
        store: &mut impl FnMut(usize, usize, [f32; QUAD]),
    ) {
        let m_tiles = m_cur.div_ceil(TILE);
        for m_tile in 0..m_tiles {
            let row_base = m_tile * TILE;
            let row_count = (m_cur - row_base).min(TILE);
            for n_tile in 0..n_tiles {
                let col_base = n_tile * TILE;
                let col_count = (n_cols - col_base).min(TILE);
                let tile_offset = (m_tile * n_tiles + n_tile) * TILE_FLOATS;
                // SAFETY: `fusor_sme_f32_panel` wrote all `TILE_FLOATS` values for every
                // `(m_tile, n_tile)` in `0..m_tiles × 0..n_tiles`.
                let tile = unsafe {
                    std::slice::from_raw_parts(
                        c_buf.as_ptr().add(tile_offset).cast::<f32>(),
                        TILE_FLOATS,
                    )
                };
                emit_tile_quads(
                    tile,
                    (row_start + row_base, row_count),
                    (col_start + col_base, col_count),
                    store,
                );
            }
        }
    }

    fn emit_tile_quads(
        tile: &[f32],
        (row_base, row_count): (usize, usize),
        (col_base, col_count): (usize, usize),
        store: &mut impl FnMut(usize, usize, [f32; QUAD]),
    ) {
        let total_quads = col_count / QUAD;
        let left_quads = total_quads.min(4);
        let right_quads = total_quads.saturating_sub(4);
        let top_rows = row_count.min(16);
        let bot_rows = row_count.saturating_sub(16);
        emit_quadrant_pair(
            (&tile[0..256], &tile[256..512]),
            (row_base, top_rows),
            (col_base, left_quads, right_quads),
            store,
        );
        if bot_rows > 0 {
            emit_quadrant_pair(
                (&tile[512..768], &tile[768..1024]),
                (row_base + 16, bot_rows),
                (col_base, left_quads, right_quads),
                store,
            );
        }
    }

    fn emit_quadrant_pair(
        (left, right): (&[f32], &[f32]),
        (row_base, row_count): (usize, usize),
        (col_base, left_quads, right_quads): (usize, usize, usize),
        store: &mut impl FnMut(usize, usize, [f32; QUAD]),
    ) {
        let rows = left
            .as_chunks::<16>()
            .0
            .iter()
            .zip(right.as_chunks::<16>().0.iter())
            .take(row_count);
        for (local_row, (left_row, right_row)) in rows.enumerate() {
            let row = row_base + local_row;
            for (quad_idx, &quad) in left_row
                .as_chunks::<QUAD>()
                .0
                .iter()
                .take(left_quads)
                .enumerate()
            {
                store(row, col_base + quad_idx * QUAD, quad);
            }
            for (quad_idx, &quad) in right_row
                .as_chunks::<QUAD>()
                .0
                .iter()
                .take(right_quads)
                .enumerate()
            {
                store(row, col_base + 16 + quad_idx * QUAD, quad);
            }
        }
    }

    struct QuantLayout<'a> {
        format: QuantFormat,
        quants: &'a [u8],
        scales: &'a [f32],
        width: usize,
        blocks: usize,
        groups: usize,
        quad_bytes: usize,
    }

    struct QuantScratch {
        a_pack: [MaybeUninit<u8>; MAX_QUANT_BLOCKS * BLOCK_PACK_BYTES],
        a_scales: [MaybeUninit<f32>; MAX_QUANT_BLOCKS * TILE],
        dots_buf: [MaybeUninit<i32>; QUANT_BATCH_GROUPS * TILE_FLOATS],
        scales_buf: [MaybeUninit<f32>; QUANT_BATCH_GROUPS * TILE_FLOATS],
        sums: [MaybeUninit<f32>; TILE_FLOATS],
    }

    pub(crate) fn quant_matmul(
        weights: &QuantMatrix<'_>,
        x: &Quantized,
        rows: usize,
        cols: Range<usize>,
        mut store: impl FnMut(usize, usize, [f32; QUAD]),
    ) {
        let (format, quants, scales, width) = (
            weights.format,
            weights.quants,
            weights.scales,
            weights.width,
        );
        if width == 0 || cols.is_empty() {
            return;
        }
        let blocks = width / BLOCK;
        let blocks_per_group = match format {
            QuantFormat::Q7b32 | QuantFormat::Q4b32 => 1,
            QuantFormat::T2b128 => TERNARY_GROUP / BLOCK,
        };
        let groups = blocks / blocks_per_group;
        let quad_bytes = format.quant_bytes(QUAD * BLOCK);
        let end_quad = cols.end / QUAD;
        assert!(
            quants.len() >= end_quad * blocks * quad_bytes
                && scales.len() >= end_quad * groups * QUAD,
            "weights cover the columns"
        );
        assert!(
            x.quants.len() >= rows * width && x.scales.len() >= rows * groups,
            "activations cover the rows"
        );
        let layout = QuantLayout {
            format,
            quants,
            scales,
            width,
            blocks,
            groups,
            quad_bytes,
        };
        let mut scratch = QuantScratch {
            a_pack: [MaybeUninit::uninit(); MAX_QUANT_BLOCKS * BLOCK_PACK_BYTES],
            a_scales: [MaybeUninit::uninit(); MAX_QUANT_BLOCKS * TILE],
            dots_buf: [MaybeUninit::uninit(); QUANT_BATCH_GROUPS * TILE_FLOATS],
            scales_buf: [MaybeUninit::uninit(); QUANT_BATCH_GROUPS * TILE_FLOATS],
            sums: [MaybeUninit::uninit(); TILE_FLOATS],
        };
        let quad_range = cols.start / QUAD..end_quad;
        for row_start in (0..rows).step_by(TILE) {
            let m_cur = (rows - row_start).min(TILE);
            run_quant_row_strip(
                &layout,
                x,
                ((row_start, m_cur), quad_range.clone()),
                &mut scratch,
                &mut store,
            );
        }
    }

    fn run_quant_row_strip(
        layout: &QuantLayout<'_>,
        x: &Quantized,
        ((row_start, m_cur), quad_range): ((usize, usize), Range<usize>),
        scratch: &mut QuantScratch,
        store: &mut impl FnMut(usize, usize, [f32; QUAD]),
    ) {
        if layout.blocks <= MAX_QUANT_BLOCKS {
            pack_quant_activations(layout, x, (row_start, m_cur), 0..layout.groups, scratch);
            for first_quad in quad_range.clone().step_by(QUADS_PER_TILE) {
                let q_cur = (quad_range.end - first_quad).min(QUADS_PER_TILE);
                run_quant_tile(layout, scratch, (first_quad, q_cur), 0..layout.groups, 0);
                // SAFETY: `run_quant_tile` initialized all `TILE_FLOATS` entries of `sums`.
                let tile = unsafe {
                    std::slice::from_raw_parts(scratch.sums.as_ptr().cast::<f32>(), TILE_FLOATS)
                };
                emit_tile_quads(
                    tile,
                    (row_start, m_cur),
                    (first_quad * QUAD, q_cur * QUAD),
                    store,
                );
            }
            return;
        }
        let max_groups = match layout.format {
            QuantFormat::Q7b32 | QuantFormat::Q4b32 => MAX_QUANT_BLOCKS,
            QuantFormat::T2b128 => MAX_QUANT_BLOCKS / (TERNARY_GROUP / BLOCK),
        };
        for first_quad in quad_range.clone().step_by(QUADS_PER_TILE) {
            let q_cur = (quad_range.end - first_quad).min(QUADS_PER_TILE);
            for group_start in (0..layout.groups).step_by(max_groups) {
                let group_end = (group_start + max_groups).min(layout.groups);
                pack_quant_activations(
                    layout,
                    x,
                    (row_start, m_cur),
                    group_start..group_end,
                    scratch,
                );
                let accumulate = usize::from(group_start > 0);
                run_quant_tile(
                    layout,
                    scratch,
                    (first_quad, q_cur),
                    group_start..group_end,
                    accumulate,
                );
            }
            // SAFETY: `run_quant_tile` initialized all `TILE_FLOATS` entries of `sums`.
            let tile = unsafe {
                std::slice::from_raw_parts(scratch.sums.as_ptr().cast::<f32>(), TILE_FLOATS)
            };
            emit_tile_quads(
                tile,
                (row_start, m_cur),
                (first_quad * QUAD, q_cur * QUAD),
                store,
            );
        }
    }

    fn pack_quant_activations(
        layout: &QuantLayout<'_>,
        x: &Quantized,
        (row_start, m_cur): (usize, usize),
        group_range: Range<usize>,
        scratch: &mut QuantScratch,
    ) {
        let blocks_per_group = layout.blocks / layout.groups;
        let first_block = group_range.start * blocks_per_group;
        let block_count = group_range.len() * blocks_per_group;
        // SAFETY: `row_start + m_cur <= rows` and `(first_block + block_count) * BLOCK <= width`.
        unsafe {
            fusor_sme_pack_a_quant(
                x.quants
                    .as_ptr()
                    .add(row_start * layout.width + first_block * BLOCK)
                    .cast::<u8>(),
                scratch.a_pack.as_mut_ptr().cast::<u8>(),
                layout.width,
                m_cur,
                block_count,
            );
        }
        let group_count = group_range.len();
        for group_idx in 0..group_count {
            let group = group_range.start + group_idx;
            let dst_base = group_idx * TILE;
            for local_row in 0..m_cur {
                let src_idx = (row_start + local_row) * layout.groups + group;
                // SAFETY: `src_idx < rows * groups` (asserted in `quant_matmul`).
                unsafe {
                    scratch.a_scales[dst_base + local_row].write(*x.scales.get_unchecked(src_idx));
                }
            }
            for local_row in m_cur..TILE {
                scratch.a_scales[dst_base + local_row].write(0.0);
            }
        }
    }

    fn run_quant_tile(
        layout: &QuantLayout<'_>,
        scratch: &mut QuantScratch,
        (first_quad, q_cur): (usize, usize),
        group_range: Range<usize>,
        accumulate: usize,
    ) {
        let blocks_per_group = layout.blocks / layout.groups;
        let first_block = group_range.start * blocks_per_group;
        let q_ptrs: [*const u8; QUADS_PER_TILE] = std::array::from_fn(|lane| {
            let quad = first_quad + lane.min(q_cur - 1);
            let offset = (quad * layout.blocks + first_block) * layout.quad_bytes;
            // SAFETY: `quad < end_quad` and `first_block < blocks` (asserted in `quant_matmul`).
            unsafe { layout.quants.as_ptr().add(offset) }
        });
        let s_ptrs: [*const f32; QUADS_PER_TILE] = std::array::from_fn(|lane| {
            let quad = first_quad + lane.min(q_cur - 1);
            let offset = (quad * layout.groups + group_range.start) * QUAD;
            // SAFETY: `quad < end_quad` and `group_range.start < groups` (asserted).
            unsafe { layout.scales.as_ptr().add(offset) }
        });
        let args = QuantTileArgs {
            a_pack: scratch.a_pack.as_ptr().cast(),
            a_scales: scratch.a_scales.as_ptr().cast(),
            dots_buf: scratch.dots_buf.as_mut_ptr().cast(),
            scales_buf: scratch.scales_buf.as_mut_ptr().cast(),
            sums: scratch.sums.as_mut_ptr().cast(),
            q_ptrs,
            s_ptrs,
            groups: group_range.len(),
            accumulate,
        };
        // SAFETY: `args` pointers are valid for `groups` groups and SME2 SVL=64 was verified.
        unsafe {
            match layout.format {
                QuantFormat::Q7b32 => fusor_sme_quant_tile_q7(&raw const args),
                QuantFormat::Q4b32 => fusor_sme_quant_tile_q4(&raw const args),
                QuantFormat::T2b128 => fusor_sme_quant_tile_t2(&raw const args),
            }
        }
    }

    unsafe extern "C" {
        fn sysctlbyname(
            name: *const i8,
            oldp: *mut c_void,
            oldlenp: *mut usize,
            newp: *const c_void,
            newlen: usize,
        ) -> i32;
        fn fusor_sme_read_svl() -> usize;
        fn fusor_sme_f32_panel(args: *const F32PanelArgs);
        fn fusor_sme_pack_a_quant(
            src: *const u8,
            dst: *mut u8,
            stride: usize,
            nrows: usize,
            blocks: usize,
        );
        fn fusor_sme_quant_tile_q7(args: *const QuantTileArgs);
        fn fusor_sme_quant_tile_q4(args: *const QuantTileArgs);
        fn fusor_sme_quant_tile_t2(args: *const QuantTileArgs);
    }

    global_asm!(
        r#"
.arch_extension sme
.arch_extension sme2

.p2align 4
.globl _fusor_sme_read_svl
_fusor_sme_read_svl:
    rdsvl x0, #1
    ret

// Dumps za0h..za3h to [dst..dst+4096]. Clobbers x8, w12..w15, z0..z7.
.macro DUMP_ZA_4KB dstreg
    mov w12, #0
    mov w13, #4
    mov w14, #8
    mov w15, #12
    mov x8, \dstreg
    mova {z0.s-z3.s}, za0h.s[w12, 0:3]
    st1w {z0.s-z3.s}, pn8, [x8]
    mova {z4.s-z7.s}, za0h.s[w13, 0:3]
    st1w {z4.s-z7.s}, pn8, [x8, #4, mul vl]
    mova {z0.s-z3.s}, za0h.s[w14, 0:3]
    st1w {z0.s-z3.s}, pn8, [x8, #8, mul vl]
    mova {z4.s-z7.s}, za0h.s[w15, 0:3]
    st1w {z4.s-z7.s}, pn8, [x8, #12, mul vl]
    add x8, x8, #1024
    mova {z0.s-z3.s}, za1h.s[w12, 0:3]
    st1w {z0.s-z3.s}, pn8, [x8]
    mova {z4.s-z7.s}, za1h.s[w13, 0:3]
    st1w {z4.s-z7.s}, pn8, [x8, #4, mul vl]
    mova {z0.s-z3.s}, za1h.s[w14, 0:3]
    st1w {z0.s-z3.s}, pn8, [x8, #8, mul vl]
    mova {z4.s-z7.s}, za1h.s[w15, 0:3]
    st1w {z4.s-z7.s}, pn8, [x8, #12, mul vl]
    add x8, x8, #1024
    mova {z0.s-z3.s}, za2h.s[w12, 0:3]
    st1w {z0.s-z3.s}, pn8, [x8]
    mova {z4.s-z7.s}, za2h.s[w13, 0:3]
    st1w {z4.s-z7.s}, pn8, [x8, #4, mul vl]
    mova {z0.s-z3.s}, za2h.s[w14, 0:3]
    st1w {z0.s-z3.s}, pn8, [x8, #8, mul vl]
    mova {z4.s-z7.s}, za2h.s[w15, 0:3]
    st1w {z4.s-z7.s}, pn8, [x8, #12, mul vl]
    add x8, x8, #1024
    mova {z0.s-z3.s}, za3h.s[w12, 0:3]
    st1w {z0.s-z3.s}, pn8, [x8]
    mova {z4.s-z7.s}, za3h.s[w13, 0:3]
    st1w {z4.s-z7.s}, pn8, [x8, #4, mul vl]
    mova {z0.s-z3.s}, za3h.s[w14, 0:3]
    st1w {z0.s-z3.s}, pn8, [x8, #8, mul vl]
    mova {z4.s-z7.s}, za3h.s[w15, 0:3]
    st1w {z4.s-z7.s}, pn8, [x8, #12, mul vl]
.endm

// Transposes up to 32 rows x k_cur f32s into 4-vector blocks dst[k/4][2][4][16].
// x0 = src, x1 = dst, x2 = stride_bytes, x3 = nrows (0..=32), x4 = k_cur (1..=128).
.p2align 4
_fusor_sme_f32_transpose_32:
    mov x5, #0
    mov x11, #16
1:
    cmp x5, x4
    b.hs 9f
    sub x8, x4, x5
    cmp x3, #32
    b.ne 10f
    cmp x8, #32
    b.lo 11f

    zero {za}
    add x7, x0, x5, lsl #2
    mov w12, #0
    mov w13, #4
    mov w14, #8
    mov w15, #12
    ld1w {za0h.s[w12, 0]}, p0/z, [x7]
    ld1w {za2h.s[w12, 0]}, p0/z, [x7, x11, lsl #2]
    add x7, x7, x2
    ld1w {za0h.s[w12, 1]}, p0/z, [x7]
    ld1w {za2h.s[w12, 1]}, p0/z, [x7, x11, lsl #2]
    add x7, x7, x2
    ld1w {za0h.s[w12, 2]}, p0/z, [x7]
    ld1w {za2h.s[w12, 2]}, p0/z, [x7, x11, lsl #2]
    add x7, x7, x2
    ld1w {za0h.s[w12, 3]}, p0/z, [x7]
    ld1w {za2h.s[w12, 3]}, p0/z, [x7, x11, lsl #2]
    add x7, x7, x2
    ld1w {za0h.s[w13, 0]}, p0/z, [x7]
    ld1w {za2h.s[w13, 0]}, p0/z, [x7, x11, lsl #2]
    add x7, x7, x2
    ld1w {za0h.s[w13, 1]}, p0/z, [x7]
    ld1w {za2h.s[w13, 1]}, p0/z, [x7, x11, lsl #2]
    add x7, x7, x2
    ld1w {za0h.s[w13, 2]}, p0/z, [x7]
    ld1w {za2h.s[w13, 2]}, p0/z, [x7, x11, lsl #2]
    add x7, x7, x2
    ld1w {za0h.s[w13, 3]}, p0/z, [x7]
    ld1w {za2h.s[w13, 3]}, p0/z, [x7, x11, lsl #2]
    add x7, x7, x2
    ld1w {za0h.s[w14, 0]}, p0/z, [x7]
    ld1w {za2h.s[w14, 0]}, p0/z, [x7, x11, lsl #2]
    add x7, x7, x2
    ld1w {za0h.s[w14, 1]}, p0/z, [x7]
    ld1w {za2h.s[w14, 1]}, p0/z, [x7, x11, lsl #2]
    add x7, x7, x2
    ld1w {za0h.s[w14, 2]}, p0/z, [x7]
    ld1w {za2h.s[w14, 2]}, p0/z, [x7, x11, lsl #2]
    add x7, x7, x2
    ld1w {za0h.s[w14, 3]}, p0/z, [x7]
    ld1w {za2h.s[w14, 3]}, p0/z, [x7, x11, lsl #2]
    add x7, x7, x2
    ld1w {za0h.s[w15, 0]}, p0/z, [x7]
    ld1w {za2h.s[w15, 0]}, p0/z, [x7, x11, lsl #2]
    add x7, x7, x2
    ld1w {za0h.s[w15, 1]}, p0/z, [x7]
    ld1w {za2h.s[w15, 1]}, p0/z, [x7, x11, lsl #2]
    add x7, x7, x2
    ld1w {za0h.s[w15, 2]}, p0/z, [x7]
    ld1w {za2h.s[w15, 2]}, p0/z, [x7, x11, lsl #2]
    add x7, x7, x2
    ld1w {za0h.s[w15, 3]}, p0/z, [x7]
    ld1w {za2h.s[w15, 3]}, p0/z, [x7, x11, lsl #2]
    add x7, x7, x2
    ld1w {za1h.s[w12, 0]}, p0/z, [x7]
    ld1w {za3h.s[w12, 0]}, p0/z, [x7, x11, lsl #2]
    add x7, x7, x2
    ld1w {za1h.s[w12, 1]}, p0/z, [x7]
    ld1w {za3h.s[w12, 1]}, p0/z, [x7, x11, lsl #2]
    add x7, x7, x2
    ld1w {za1h.s[w12, 2]}, p0/z, [x7]
    ld1w {za3h.s[w12, 2]}, p0/z, [x7, x11, lsl #2]
    add x7, x7, x2
    ld1w {za1h.s[w12, 3]}, p0/z, [x7]
    ld1w {za3h.s[w12, 3]}, p0/z, [x7, x11, lsl #2]
    add x7, x7, x2
    ld1w {za1h.s[w13, 0]}, p0/z, [x7]
    ld1w {za3h.s[w13, 0]}, p0/z, [x7, x11, lsl #2]
    add x7, x7, x2
    ld1w {za1h.s[w13, 1]}, p0/z, [x7]
    ld1w {za3h.s[w13, 1]}, p0/z, [x7, x11, lsl #2]
    add x7, x7, x2
    ld1w {za1h.s[w13, 2]}, p0/z, [x7]
    ld1w {za3h.s[w13, 2]}, p0/z, [x7, x11, lsl #2]
    add x7, x7, x2
    ld1w {za1h.s[w13, 3]}, p0/z, [x7]
    ld1w {za3h.s[w13, 3]}, p0/z, [x7, x11, lsl #2]
    add x7, x7, x2
    ld1w {za1h.s[w14, 0]}, p0/z, [x7]
    ld1w {za3h.s[w14, 0]}, p0/z, [x7, x11, lsl #2]
    add x7, x7, x2
    ld1w {za1h.s[w14, 1]}, p0/z, [x7]
    ld1w {za3h.s[w14, 1]}, p0/z, [x7, x11, lsl #2]
    add x7, x7, x2
    ld1w {za1h.s[w14, 2]}, p0/z, [x7]
    ld1w {za3h.s[w14, 2]}, p0/z, [x7, x11, lsl #2]
    add x7, x7, x2
    ld1w {za1h.s[w14, 3]}, p0/z, [x7]
    ld1w {za3h.s[w14, 3]}, p0/z, [x7, x11, lsl #2]
    add x7, x7, x2
    ld1w {za1h.s[w15, 0]}, p0/z, [x7]
    ld1w {za3h.s[w15, 0]}, p0/z, [x7, x11, lsl #2]
    add x7, x7, x2
    ld1w {za1h.s[w15, 1]}, p0/z, [x7]
    ld1w {za3h.s[w15, 1]}, p0/z, [x7, x11, lsl #2]
    add x7, x7, x2
    ld1w {za1h.s[w15, 2]}, p0/z, [x7]
    ld1w {za3h.s[w15, 2]}, p0/z, [x7, x11, lsl #2]
    add x7, x7, x2
    ld1w {za1h.s[w15, 3]}, p0/z, [x7]
    ld1w {za3h.s[w15, 3]}, p0/z, [x7, x11, lsl #2]

    add x9, x1, x5, lsl #7
    mova {z0.s-z3.s}, za0v.s[w12, 0:3]
    st1w {z0.s-z3.s}, pn8, [x9]
    mova {z4.s-z7.s}, za1v.s[w12, 0:3]
    st1w {z4.s-z7.s}, pn8, [x9, #4, mul vl]
    mova {z0.s-z3.s}, za0v.s[w13, 0:3]
    st1w {z0.s-z3.s}, pn8, [x9, #8, mul vl]
    mova {z4.s-z7.s}, za1v.s[w13, 0:3]
    st1w {z4.s-z7.s}, pn8, [x9, #12, mul vl]
    add x9, x9, #1024
    mova {z0.s-z3.s}, za0v.s[w14, 0:3]
    st1w {z0.s-z3.s}, pn8, [x9]
    mova {z4.s-z7.s}, za1v.s[w14, 0:3]
    st1w {z4.s-z7.s}, pn8, [x9, #4, mul vl]
    mova {z0.s-z3.s}, za0v.s[w15, 0:3]
    st1w {z0.s-z3.s}, pn8, [x9, #8, mul vl]
    mova {z4.s-z7.s}, za1v.s[w15, 0:3]
    st1w {z4.s-z7.s}, pn8, [x9, #12, mul vl]
    add x9, x9, #1024
    mova {z0.s-z3.s}, za2v.s[w12, 0:3]
    st1w {z0.s-z3.s}, pn8, [x9]
    mova {z4.s-z7.s}, za3v.s[w12, 0:3]
    st1w {z4.s-z7.s}, pn8, [x9, #4, mul vl]
    mova {z0.s-z3.s}, za2v.s[w13, 0:3]
    st1w {z0.s-z3.s}, pn8, [x9, #8, mul vl]
    mova {z4.s-z7.s}, za3v.s[w13, 0:3]
    st1w {z4.s-z7.s}, pn8, [x9, #12, mul vl]
    add x9, x9, #1024
    mova {z0.s-z3.s}, za2v.s[w14, 0:3]
    st1w {z0.s-z3.s}, pn8, [x9]
    mova {z4.s-z7.s}, za3v.s[w14, 0:3]
    st1w {z4.s-z7.s}, pn8, [x9, #4, mul vl]
    mova {z0.s-z3.s}, za2v.s[w15, 0:3]
    st1w {z0.s-z3.s}, pn8, [x9, #8, mul vl]
    mova {z4.s-z7.s}, za3v.s[w15, 0:3]
    st1w {z4.s-z7.s}, pn8, [x9, #12, mul vl]
    add x5, x5, #32
    b 1b

11:
    cmp x8, #16
    b.lo 10f

    zero {za}
    add x7, x0, x5, lsl #2
    mov w12, #0
    mov w13, #4
    mov w14, #8
    mov w15, #12
    ld1w {za0h.s[w12, 0]}, p0/z, [x7]
    add x7, x7, x2
    ld1w {za0h.s[w12, 1]}, p0/z, [x7]
    add x7, x7, x2
    ld1w {za0h.s[w12, 2]}, p0/z, [x7]
    add x7, x7, x2
    ld1w {za0h.s[w12, 3]}, p0/z, [x7]
    add x7, x7, x2
    ld1w {za0h.s[w13, 0]}, p0/z, [x7]
    add x7, x7, x2
    ld1w {za0h.s[w13, 1]}, p0/z, [x7]
    add x7, x7, x2
    ld1w {za0h.s[w13, 2]}, p0/z, [x7]
    add x7, x7, x2
    ld1w {za0h.s[w13, 3]}, p0/z, [x7]
    add x7, x7, x2
    ld1w {za0h.s[w14, 0]}, p0/z, [x7]
    add x7, x7, x2
    ld1w {za0h.s[w14, 1]}, p0/z, [x7]
    add x7, x7, x2
    ld1w {za0h.s[w14, 2]}, p0/z, [x7]
    add x7, x7, x2
    ld1w {za0h.s[w14, 3]}, p0/z, [x7]
    add x7, x7, x2
    ld1w {za0h.s[w15, 0]}, p0/z, [x7]
    add x7, x7, x2
    ld1w {za0h.s[w15, 1]}, p0/z, [x7]
    add x7, x7, x2
    ld1w {za0h.s[w15, 2]}, p0/z, [x7]
    add x7, x7, x2
    ld1w {za0h.s[w15, 3]}, p0/z, [x7]
    add x7, x7, x2
    ld1w {za1h.s[w12, 0]}, p0/z, [x7]
    add x7, x7, x2
    ld1w {za1h.s[w12, 1]}, p0/z, [x7]
    add x7, x7, x2
    ld1w {za1h.s[w12, 2]}, p0/z, [x7]
    add x7, x7, x2
    ld1w {za1h.s[w12, 3]}, p0/z, [x7]
    add x7, x7, x2
    ld1w {za1h.s[w13, 0]}, p0/z, [x7]
    add x7, x7, x2
    ld1w {za1h.s[w13, 1]}, p0/z, [x7]
    add x7, x7, x2
    ld1w {za1h.s[w13, 2]}, p0/z, [x7]
    add x7, x7, x2
    ld1w {za1h.s[w13, 3]}, p0/z, [x7]
    add x7, x7, x2
    ld1w {za1h.s[w14, 0]}, p0/z, [x7]
    add x7, x7, x2
    ld1w {za1h.s[w14, 1]}, p0/z, [x7]
    add x7, x7, x2
    ld1w {za1h.s[w14, 2]}, p0/z, [x7]
    add x7, x7, x2
    ld1w {za1h.s[w14, 3]}, p0/z, [x7]
    add x7, x7, x2
    ld1w {za1h.s[w15, 0]}, p0/z, [x7]
    add x7, x7, x2
    ld1w {za1h.s[w15, 1]}, p0/z, [x7]
    add x7, x7, x2
    ld1w {za1h.s[w15, 2]}, p0/z, [x7]
    add x7, x7, x2
    ld1w {za1h.s[w15, 3]}, p0/z, [x7]

    add x9, x1, x5, lsl #7
    mova {z0.s-z3.s}, za0v.s[w12, 0:3]
    st1w {z0.s-z3.s}, pn8, [x9]
    mova {z4.s-z7.s}, za1v.s[w12, 0:3]
    st1w {z4.s-z7.s}, pn8, [x9, #4, mul vl]
    mova {z0.s-z3.s}, za0v.s[w13, 0:3]
    st1w {z0.s-z3.s}, pn8, [x9, #8, mul vl]
    mova {z4.s-z7.s}, za1v.s[w13, 0:3]
    st1w {z4.s-z7.s}, pn8, [x9, #12, mul vl]
    add x9, x9, #1024
    mova {z0.s-z3.s}, za0v.s[w14, 0:3]
    st1w {z0.s-z3.s}, pn8, [x9]
    mova {z4.s-z7.s}, za1v.s[w14, 0:3]
    st1w {z4.s-z7.s}, pn8, [x9, #4, mul vl]
    mova {z0.s-z3.s}, za0v.s[w15, 0:3]
    st1w {z0.s-z3.s}, pn8, [x9, #8, mul vl]
    mova {z4.s-z7.s}, za1v.s[w15, 0:3]
    st1w {z4.s-z7.s}, pn8, [x9, #12, mul vl]
    add x5, x5, #16
    b 1b

10:
    whilelt p1.s, x5, x4
    zero {za}
    cmp x3, #16
    csel x6, x3, x11, lo
    add x7, x0, x5, lsl #2
    mov w12, #0
2:
    cmp w12, w6
    b.hs 3f
    ld1w {za0h.s[w12, 0]}, p1/z, [x7]
    add x7, x7, x2
    add w12, w12, #1
    b 2b
3:
    subs x6, x3, #16
    b.le 5f
    mov w12, #0
4:
    cmp w12, w6
    b.hs 5f
    ld1w {za1h.s[w12, 0]}, p1/z, [x7]
    add x7, x7, x2
    add w12, w12, #1
    b 4b
5:
    sub x8, x4, x5
    add x8, x8, #3
    bic x8, x8, #3
    cmp x8, #16
    csel x8, x8, x11, lo
    add x9, x1, x5, lsl #7
    mov w12, #0
6:
    cmp w12, w8
    b.hs 7f
    mova {z0.s-z3.s}, za0v.s[w12, 0:3]
    st1w {z0.s-z3.s}, pn8, [x9]
    mova {z4.s-z7.s}, za1v.s[w12, 0:3]
    st1w {z4.s-z7.s}, pn8, [x9, #4, mul vl]
    add x9, x9, #512
    add w12, w12, #4
    b 6b
7:
    add x5, x5, #16
    b 1b
9:
    ret

// 32x32 FMOPA over k_quad (multiple of 4) steps in 4-vector packed layout.
.p2align 4
_fusor_sme_f32_fmopa_32x32:
    mov w12, #0
    mov w13, #4
    mov w14, #8
    mov w15, #12
    cbnz x4, 1f
    mov x5, x2
    ld1w {z0.s-z3.s}, pn8/z, [x5]
    mova za0h.s[w12, 0:3], {z0.s-z3.s}
    ld1w {z4.s-z7.s}, pn8/z, [x5, #4, mul vl]
    mova za0h.s[w13, 0:3], {z4.s-z7.s}
    ld1w {z0.s-z3.s}, pn8/z, [x5, #8, mul vl]
    mova za0h.s[w14, 0:3], {z0.s-z3.s}
    ld1w {z4.s-z7.s}, pn8/z, [x5, #12, mul vl]
    mova za0h.s[w15, 0:3], {z4.s-z7.s}
    add x5, x5, #1024
    ld1w {z0.s-z3.s}, pn8/z, [x5]
    mova za1h.s[w12, 0:3], {z0.s-z3.s}
    ld1w {z4.s-z7.s}, pn8/z, [x5, #4, mul vl]
    mova za1h.s[w13, 0:3], {z4.s-z7.s}
    ld1w {z0.s-z3.s}, pn8/z, [x5, #8, mul vl]
    mova za1h.s[w14, 0:3], {z0.s-z3.s}
    ld1w {z4.s-z7.s}, pn8/z, [x5, #12, mul vl]
    mova za1h.s[w15, 0:3], {z4.s-z7.s}
    add x5, x5, #1024
    ld1w {z0.s-z3.s}, pn8/z, [x5]
    mova za2h.s[w12, 0:3], {z0.s-z3.s}
    ld1w {z4.s-z7.s}, pn8/z, [x5, #4, mul vl]
    mova za2h.s[w13, 0:3], {z4.s-z7.s}
    ld1w {z0.s-z3.s}, pn8/z, [x5, #8, mul vl]
    mova za2h.s[w14, 0:3], {z0.s-z3.s}
    ld1w {z4.s-z7.s}, pn8/z, [x5, #12, mul vl]
    mova za2h.s[w15, 0:3], {z4.s-z7.s}
    add x5, x5, #1024
    ld1w {z0.s-z3.s}, pn8/z, [x5]
    mova za3h.s[w12, 0:3], {z0.s-z3.s}
    ld1w {z4.s-z7.s}, pn8/z, [x5, #4, mul vl]
    mova za3h.s[w13, 0:3], {z4.s-z7.s}
    ld1w {z0.s-z3.s}, pn8/z, [x5, #8, mul vl]
    mova za3h.s[w14, 0:3], {z0.s-z3.s}
    ld1w {z4.s-z7.s}, pn8/z, [x5, #12, mul vl]
    mova za3h.s[w15, 0:3], {z4.s-z7.s}
    b 2f
1:
    zero {za}
2:
    lsr x6, x3, #2
3:
    ld1w {z0.s-z3.s}, pn8/z, [x0]
    ld1w {z4.s-z7.s}, pn8/z, [x0, #4, mul vl]
    ld1w {z8.s-z11.s}, pn8/z, [x1]
    ld1w {z12.s-z15.s}, pn8/z, [x1, #4, mul vl]
    fmopa za0.s, p0/m, p0/m, z0.s, z8.s
    fmopa za1.s, p0/m, p0/m, z0.s, z12.s
    fmopa za2.s, p0/m, p0/m, z4.s, z8.s
    fmopa za3.s, p0/m, p0/m, z4.s, z12.s
    fmopa za0.s, p0/m, p0/m, z1.s, z9.s
    fmopa za1.s, p0/m, p0/m, z1.s, z13.s
    fmopa za2.s, p0/m, p0/m, z5.s, z9.s
    fmopa za3.s, p0/m, p0/m, z5.s, z13.s
    fmopa za0.s, p0/m, p0/m, z2.s, z10.s
    fmopa za1.s, p0/m, p0/m, z2.s, z14.s
    fmopa za2.s, p0/m, p0/m, z6.s, z10.s
    fmopa za3.s, p0/m, p0/m, z6.s, z14.s
    fmopa za0.s, p0/m, p0/m, z3.s, z11.s
    fmopa za1.s, p0/m, p0/m, z3.s, z15.s
    fmopa za2.s, p0/m, p0/m, z7.s, z11.s
    fmopa za3.s, p0/m, p0/m, z7.s, z15.s
    add x0, x0, #512
    add x1, x1, #512
    subs x6, x6, #1
    b.ne 3b

    DUMP_ZA_4KB x2
    ret

.p2align 4
.globl _fusor_sme_f32_panel
_fusor_sme_f32_panel:
    stp x29, x30, [sp, #-160]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    stp x23, x24, [sp, #48]
    stp x25, x26, [sp, #64]
    stp x27, x28, [sp, #80]
    stp d8, d9, [sp, #96]
    stp d10, d11, [sp, #112]
    stp d12, d13, [sp, #128]
    stp d14, d15, [sp, #144]

    mov x19, x0
    ldr x20, [x19, #40]
    lsl x21, x20, #2
    ldr x22, [x19, #48]
    ldr x23, [x19, #56]
    ldr x24, [x19, #64]
    mov x25, #0

    smstart
    ptrue p0.s
    ptrue pn8.s

1:
    cmp x25, x20
    b.hs 9f
    sub x26, x20, x25
    mov x8, #128
    cmp x26, x8
    csel x26, x26, x8, lo

    ldr x0, [x19, #0]
    add x0, x0, x25, lsl #2
    ldr x1, [x19, #24]
    mov x2, x21
    mov x8, #32
    cmp x22, x8
    csel x3, x22, x8, lo
    mov x4, x26
    bl _fusor_sme_f32_transpose_32

    subs x3, x22, #32
    b.le 2f
    ldr x0, [x19, #0]
    add x0, x0, x21, lsl #5
    add x0, x0, x25, lsl #2
    ldr x1, [x19, #24]
    add x1, x1, #16384
    mov x2, x21
    mov x4, x26
    bl _fusor_sme_f32_transpose_32
2:
    mov x27, #0
    add x28, x26, #3
    bic x28, x28, #3
3:
    cmp x27, x24
    b.hs 8f

    lsl x8, x27, #5
    subs x3, x23, x8
    csel x3, x3, xzr, hi
    mov x9, #32
    cmp x3, x9
    csel x3, x3, x9, lo

    ldr x0, [x19, #8]
    mul x10, x8, x21
    add x0, x0, x10
    add x0, x0, x25, lsl #2
    ldr x1, [x19, #32]
    mov x2, x21
    mov x4, x26
    bl _fusor_sme_f32_transpose_32

    ldr x0, [x19, #24]
    ldr x1, [x19, #32]
    ldr x2, [x19, #16]
    add x2, x2, x27, lsl #12
    mov x3, x28
    cmp x25, #0
    cset x4, eq
    bl _fusor_sme_f32_fmopa_32x32

    cmp x22, #32
    b.ls 4f
    ldr x0, [x19, #24]
    add x0, x0, #16384
    ldr x1, [x19, #32]
    ldr x2, [x19, #16]
    add x8, x24, x27
    add x2, x2, x8, lsl #12
    mov x3, x28
    cmp x25, #0
    cset x4, eq
    bl _fusor_sme_f32_fmopa_32x32
4:
    add x27, x27, #1
    b 3b
8:
    add x25, x25, x26
    b 1b
9:
    smstop
    ldp d14, d15, [sp, #144]
    ldp d12, d13, [sp, #128]
    ldp d10, d11, [sp, #112]
    ldp d8, d9, [sp, #96]
    ldp x27, x28, [sp, #80]
    ldp x25, x26, [sp, #64]
    ldp x23, x24, [sp, #48]
    ldp x21, x22, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #160
    ret

.p2align 4
.globl _fusor_sme_pack_a_quant
_fusor_sme_pack_a_quant:
    stp d8, d9, [sp, #-64]!
    stp d10, d11, [sp, #16]
    stp d12, d13, [sp, #32]
    stp d14, d15, [sp, #48]

    smstart
    ptrue p0.s
    ptrue pn8.s

    mov x5, #0
    mov x11, #16
1:
    sub x6, x4, x5
    cbz x6, 9f
    cmp x6, #2
    b.lo 5f

    zero {za}
    cmp x3, #16
    csel x7, x3, x11, lo
    add x8, x0, x5, lsl #5
    mov w12, #0
2:
    cmp w12, w7
    b.hs 3f
    ld1w {za0h.s[w12, 0]}, p0/z, [x8]
    add x8, x8, x2
    add w12, w12, #1
    b 2b
3:
    subs x7, x3, #16
    b.le 4f
    mov w12, #0
31:
    cmp w12, w7
    b.hs 4f
    ld1w {za1h.s[w12, 0]}, p0/z, [x8]
    add x8, x8, x2
    add w12, w12, #1
    b 31b
4:
    mov w12, #0
    mov w13, #4
    mov w14, #8
    mov w15, #12
    mova {z0.s-z3.s}, za0v.s[w12, 0:3]
    st1w {z0.s-z3.s}, pn8, [x1]
    mova {z4.s-z7.s}, za1v.s[w12, 0:3]
    st1w {z4.s-z7.s}, pn8, [x1, #4, mul vl]
    mova {z0.s-z3.s}, za0v.s[w13, 0:3]
    st1w {z0.s-z3.s}, pn8, [x1, #8, mul vl]
    mova {z4.s-z7.s}, za1v.s[w13, 0:3]
    st1w {z4.s-z7.s}, pn8, [x1, #12, mul vl]
    add x1, x1, #1024
    mova {z0.s-z3.s}, za0v.s[w14, 0:3]
    st1w {z0.s-z3.s}, pn8, [x1]
    mova {z4.s-z7.s}, za1v.s[w14, 0:3]
    st1w {z4.s-z7.s}, pn8, [x1, #4, mul vl]
    mova {z0.s-z3.s}, za0v.s[w15, 0:3]
    st1w {z0.s-z3.s}, pn8, [x1, #8, mul vl]
    mova {z4.s-z7.s}, za1v.s[w15, 0:3]
    st1w {z4.s-z7.s}, pn8, [x1, #12, mul vl]
    add x1, x1, #1024
    add x5, x5, #2
    b 1b

5:
    ptrue p1.s, vl8
    zero {za}
    cmp x3, #16
    csel x7, x3, x11, lo
    add x8, x0, x5, lsl #5
    mov w12, #0
6:
    cmp w12, w7
    b.hs 7f
    ld1w {za0h.s[w12, 0]}, p1/z, [x8]
    add x8, x8, x2
    add w12, w12, #1
    b 6b
7:
    subs x7, x3, #16
    b.le 8f
    mov w12, #0
71:
    cmp w12, w7
    b.hs 8f
    ld1w {za1h.s[w12, 0]}, p1/z, [x8]
    add x8, x8, x2
    add w12, w12, #1
    b 71b
8:
    mov w12, #0
    mov w13, #4
    mova {z0.s-z3.s}, za0v.s[w12, 0:3]
    st1w {z0.s-z3.s}, pn8, [x1]
    mova {z4.s-z7.s}, za1v.s[w12, 0:3]
    st1w {z4.s-z7.s}, pn8, [x1, #4, mul vl]
    mova {z0.s-z3.s}, za0v.s[w13, 0:3]
    st1w {z0.s-z3.s}, pn8, [x1, #8, mul vl]
    mova {z4.s-z7.s}, za1v.s[w13, 0:3]
    st1w {z4.s-z7.s}, pn8, [x1, #12, mul vl]
9:
    smstop
    ldp d14, d15, [sp, #48]
    ldp d12, d13, [sp, #32]
    ldp d10, d11, [sp, #16]
    ldp d8, d9, [sp], #64
    ret

// Loads 8 quads at byte offset `offreg` and 4-way 128-bit zips into z8..z15.
.macro LOAD_ZIP_8QUADS offreg
    ld1b {z0.b}, p0/z, [x0, \offreg]
    ld1b {z1.b}, p0/z, [x1, \offreg]
    ld1b {z2.b}, p0/z, [x2, \offreg]
    ld1b {z3.b}, p0/z, [x3, \offreg]
    zip {z4.q, z5.q}, z0.q, z2.q
    zip {z6.q, z7.q}, z1.q, z3.q
    zip {z8.q, z9.q}, z4.q, z6.q
    zip {z10.q, z11.q}, z5.q, z7.q

    ld1b {z0.b}, p0/z, [x4, \offreg]
    ld1b {z1.b}, p0/z, [x5, \offreg]
    ld1b {z2.b}, p0/z, [x6, \offreg]
    ld1b {z3.b}, p0/z, [x7, \offreg]
    zip {z4.q, z5.q}, z0.q, z2.q
    zip {z6.q, z7.q}, z1.q, z3.q
    zip {z12.q, z13.q}, z4.q, z6.q
    zip {z14.q, z15.q}, z5.q, z7.q
.endm

// Computes one group's 32x32 scale outer product via FMOPA into [dst..+4096].
.macro FMOPA_SCALES a_ptr, ws0, ws1, dst
    zero {za}
    ld1w {z0.s}, p1/z, [\a_ptr]
    ld1w {z1.s}, p1/z, [\a_ptr, #1, mul vl]
    fmopa za0.s, p1/m, p1/m, z0.s, \ws0\().s
    fmopa za1.s, p1/m, p1/m, z0.s, \ws1\().s
    fmopa za2.s, p1/m, p1/m, z1.s, \ws0\().s
    fmopa za3.s, p1/m, p1/m, z1.s, \ws1\().s
    DUMP_ZA_4KB \dst
.endm

// Scales and accumulates `x28` (1..=8) batched groups into running sums via ZA.
// Preserves x0..x7, x19, x21..x25, z27.
.p2align 4
_fusor_sme_quant_batch_epilogue:
    mov x13, x28
    mov x9, x20
    mov x10, x22
19:
    mov x14, #4
    cmp x13, x14
    csel x15, x13, x14, lo
    lsl x16, x15, #2
    whilelt p2.s, xzr, x16
    lsr x17, x26, #2

    ldp x8, x12, [x24, #104]
    ldp x14, x16, [x24, #120]
    ld1w {z0.s}, p2/z, [x8, x17, lsl #2]
    ld1w {z1.s}, p2/z, [x12, x17, lsl #2]
    ld1w {z2.s}, p2/z, [x14, x17, lsl #2]
    ld1w {z3.s}, p2/z, [x16, x17, lsl #2]
    zip {z4.q, z5.q}, z0.q, z2.q
    zip {z6.q, z7.q}, z1.q, z3.q
    zip {z16.q, z17.q}, z4.q, z6.q
    zip {z18.q, z19.q}, z5.q, z7.q

    ldp x8, x12, [x24, #136]
    ldp x14, x16, [x24, #152]
    ld1w {z0.s}, p2/z, [x8, x17, lsl #2]
    ld1w {z1.s}, p2/z, [x12, x17, lsl #2]
    ld1w {z2.s}, p2/z, [x14, x17, lsl #2]
    ld1w {z3.s}, p2/z, [x16, x17, lsl #2]
    zip {z4.q, z5.q}, z0.q, z2.q
    zip {z6.q, z7.q}, z1.q, z3.q
    zip {z20.q, z21.q}, z4.q, z6.q
    zip {z22.q, z23.q}, z5.q, z7.q

    add x26, x26, x15, lsl #4

    // Keep sub in x11 and rem in x17 across FMOPA_SCALES (which clobbers x8, w12..w15).
    mov x11, x15
    mov x17, x13
    FMOPA_SCALES x9, z16, z20, x10
    add x9, x9, #128
    add x10, x10, #4096
    cmp x11, #1
    b.eq 20f
    FMOPA_SCALES x9, z17, z21, x10
    add x9, x9, #128
    add x10, x10, #4096
    cmp x11, #2
    b.eq 20f
    FMOPA_SCALES x9, z18, z22, x10
    add x9, x9, #128
    add x10, x10, #4096
    cmp x11, #3
    b.eq 20f
    FMOPA_SCALES x9, z19, z23, x10
    add x9, x9, #128
    add x10, x10, #4096
20:
    subs x13, x17, x11
    b.ne 19b
    mov x20, x9

    ldr x11, [x24, #32]
    cbz x27, 21f
    mov w8, #0
    mov x12, x11
22:
    ld1w {z0.s-z3.s}, pn8/z, [x12]
    mova za.s[w8, 0, vgx4], {z0.s-z3.s}
    add x12, x12, #256
    add w8, w8, #1
    cmp w8, #16
    b.lo 22b
    b 23f
21:
    zero {za}
    mov x27, #1
23:
    mov x16, x28
    mov x12, x21
    mov x14, x22
24:
    mov w8, #0
    mov w9, #1
25:
    ld1w {z0.s-z3.s}, pn8/z, [x12]
    ld1w {z4.s-z7.s}, pn8/z, [x14]
    ld1w {z8.s-z11.s}, pn8/z, [x12, #4, mul vl]
    ld1w {z12.s-z15.s}, pn8/z, [x14, #4, mul vl]
    scvtf {z0.s-z3.s}, {z0.s-z3.s}
    scvtf {z8.s-z11.s}, {z8.s-z11.s}
    fmla za.s[w8, 0, vgx4], {z0.s-z3.s}, {z4.s-z7.s}
    fmla za.s[w9, 0, vgx4], {z8.s-z11.s}, {z12.s-z15.s}
    add x12, x12, #512
    add x14, x14, #512
    add w8, w8, #2
    add w9, w9, #2
    cmp w8, #16
    b.lo 25b
    subs x16, x16, #1
    b.ne 24b

    mov w8, #0
    mov x12, x11
26:
    mova {z0.s-z3.s}, za.s[w8, 0, vgx4]
    st1w {z0.s-z3.s}, pn8, [x12]
    add x12, x12, #256
    add w8, w8, #1
    cmp w8, #16
    b.lo 26b
    ret

.macro QUANT_PROLOGUE
    stp x29, x30, [sp, #-160]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    stp x23, x24, [sp, #48]
    stp x25, x26, [sp, #64]
    stp x27, x28, [sp, #80]
    stp d8, d9, [sp, #96]
    stp d10, d11, [sp, #112]
    stp d12, d13, [sp, #128]
    stp d14, d15, [sp, #144]

    mov x24, x0
    ldr x19, [x24, #0]
    ldr x20, [x24, #8]
    ldr x21, [x24, #16]
    ldr x22, [x24, #24]
    ldr x23, [x24, #168]
    ldr x27, [x24, #176]
    ldp x0, x1, [x24, #40]
    ldp x2, x3, [x24, #56]
    ldp x4, x5, [x24, #72]
    ldp x6, x7, [x24, #88]
    mov x25, #0
    mov x26, #0

    smstart
    ptrue p0.b
    ptrue p1.s
    ptrue pn8.s
.endm

.macro QUANT_EPILOGUE
    smstop
    ldp d14, d15, [sp, #144]
    ldp d12, d13, [sp, #128]
    ldp d10, d11, [sp, #112]
    ldp d8, d9, [sp, #96]
    ldp x27, x28, [sp, #80]
    ldp x25, x26, [sp, #64]
    ldp x23, x24, [sp, #48]
    ldp x21, x22, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #160
    ret
.endm

.p2align 4
.globl _fusor_sme_quant_tile_q7
_fusor_sme_quant_tile_q7:
    QUANT_PROLOGUE
1:
    cbz x23, 9f
    mov x8, #8
    cmp x23, x8
    csel x28, x23, x8, lo

    mov x16, x28
    mov x17, x21
2:
    zero {za}
    LOAD_ZIP_8QUADS x25
    sub z8.b, z8.b, #64
    sub z9.b, z9.b, #64
    sub z10.b, z10.b, #64
    sub z11.b, z11.b, #64
    sub z12.b, z12.b, #64
    sub z13.b, z13.b, #64
    sub z14.b, z14.b, #64
    sub z15.b, z15.b, #64
    ld1w {z16.s-z19.s}, pn8/z, [x19]
    ld1w {z20.s-z23.s}, pn8/z, [x19, #4, mul vl]
    smopa za0.s, p0/m, p0/m, z16.b, z8.b
    smopa za1.s, p0/m, p0/m, z16.b, z12.b
    smopa za2.s, p0/m, p0/m, z20.b, z8.b
    smopa za3.s, p0/m, p0/m, z20.b, z12.b
    smopa za0.s, p0/m, p0/m, z17.b, z9.b
    smopa za1.s, p0/m, p0/m, z17.b, z13.b
    smopa za2.s, p0/m, p0/m, z21.b, z9.b
    smopa za3.s, p0/m, p0/m, z21.b, z13.b
    smopa za0.s, p0/m, p0/m, z18.b, z10.b
    smopa za1.s, p0/m, p0/m, z18.b, z14.b
    smopa za2.s, p0/m, p0/m, z22.b, z10.b
    smopa za3.s, p0/m, p0/m, z22.b, z14.b
    smopa za0.s, p0/m, p0/m, z19.b, z11.b
    smopa za1.s, p0/m, p0/m, z19.b, z15.b
    smopa za2.s, p0/m, p0/m, z23.b, z11.b
    smopa za3.s, p0/m, p0/m, z23.b, z15.b

    add x8, x25, #64
    LOAD_ZIP_8QUADS x8
    sub z8.b, z8.b, #64
    sub z9.b, z9.b, #64
    sub z10.b, z10.b, #64
    sub z11.b, z11.b, #64
    sub z12.b, z12.b, #64
    sub z13.b, z13.b, #64
    sub z14.b, z14.b, #64
    sub z15.b, z15.b, #64
    ld1w {z16.s-z19.s}, pn8/z, [x19, #8, mul vl]
    ld1w {z20.s-z23.s}, pn8/z, [x19, #12, mul vl]
    smopa za0.s, p0/m, p0/m, z16.b, z8.b
    smopa za1.s, p0/m, p0/m, z16.b, z12.b
    smopa za2.s, p0/m, p0/m, z20.b, z8.b
    smopa za3.s, p0/m, p0/m, z20.b, z12.b
    smopa za0.s, p0/m, p0/m, z17.b, z9.b
    smopa za1.s, p0/m, p0/m, z17.b, z13.b
    smopa za2.s, p0/m, p0/m, z21.b, z9.b
    smopa za3.s, p0/m, p0/m, z21.b, z13.b
    smopa za0.s, p0/m, p0/m, z18.b, z10.b
    smopa za1.s, p0/m, p0/m, z18.b, z14.b
    smopa za2.s, p0/m, p0/m, z22.b, z10.b
    smopa za3.s, p0/m, p0/m, z22.b, z14.b
    smopa za0.s, p0/m, p0/m, z19.b, z11.b
    smopa za1.s, p0/m, p0/m, z19.b, z15.b
    smopa za2.s, p0/m, p0/m, z23.b, z11.b
    smopa za3.s, p0/m, p0/m, z23.b, z15.b

    DUMP_ZA_4KB x17
    add x17, x17, #4096
    add x19, x19, #1024
    add x25, x25, #128
    subs x16, x16, #1
    b.ne 2b

    bl _fusor_sme_quant_batch_epilogue
    sub x23, x23, x28
    b 1b
9:
    QUANT_EPILOGUE

.p2align 4
.globl _fusor_sme_quant_tile_q4
_fusor_sme_quant_tile_q4:
    QUANT_PROLOGUE
    mov z27.b, #0x0f
1:
    cbz x23, 9f
    mov x8, #8
    cmp x23, x8
    csel x28, x23, x8, lo

    mov x16, x28
    mov x17, x21
2:
    zero {za}
    LOAD_ZIP_8QUADS x25

    ld1w {z16.s-z19.s}, pn8/z, [x19]
    ld1w {z20.s-z23.s}, pn8/z, [x19, #4, mul vl]
    and z0.d, z8.d, z27.d
    and z1.d, z12.d, z27.d
    sub z0.b, z0.b, #8
    sub z1.b, z1.b, #8
    smopa za0.s, p0/m, p0/m, z16.b, z0.b
    smopa za1.s, p0/m, p0/m, z16.b, z1.b
    smopa za2.s, p0/m, p0/m, z20.b, z0.b
    smopa za3.s, p0/m, p0/m, z20.b, z1.b
    and z2.d, z9.d, z27.d
    and z3.d, z13.d, z27.d
    sub z2.b, z2.b, #8
    sub z3.b, z3.b, #8
    smopa za0.s, p0/m, p0/m, z17.b, z2.b
    smopa za1.s, p0/m, p0/m, z17.b, z3.b
    smopa za2.s, p0/m, p0/m, z21.b, z2.b
    smopa za3.s, p0/m, p0/m, z21.b, z3.b
    and z0.d, z10.d, z27.d
    and z1.d, z14.d, z27.d
    sub z0.b, z0.b, #8
    sub z1.b, z1.b, #8
    smopa za0.s, p0/m, p0/m, z18.b, z0.b
    smopa za1.s, p0/m, p0/m, z18.b, z1.b
    smopa za2.s, p0/m, p0/m, z22.b, z0.b
    smopa za3.s, p0/m, p0/m, z22.b, z1.b
    and z2.d, z11.d, z27.d
    and z3.d, z15.d, z27.d
    sub z2.b, z2.b, #8
    sub z3.b, z3.b, #8
    smopa za0.s, p0/m, p0/m, z19.b, z2.b
    smopa za1.s, p0/m, p0/m, z19.b, z3.b
    smopa za2.s, p0/m, p0/m, z23.b, z2.b
    smopa za3.s, p0/m, p0/m, z23.b, z3.b

    ld1w {z16.s-z19.s}, pn8/z, [x19, #8, mul vl]
    ld1w {z20.s-z23.s}, pn8/z, [x19, #12, mul vl]
    lsr z0.b, z8.b, #4
    lsr z1.b, z12.b, #4
    sub z0.b, z0.b, #8
    sub z1.b, z1.b, #8
    smopa za0.s, p0/m, p0/m, z16.b, z0.b
    smopa za1.s, p0/m, p0/m, z16.b, z1.b
    smopa za2.s, p0/m, p0/m, z20.b, z0.b
    smopa za3.s, p0/m, p0/m, z20.b, z1.b
    lsr z2.b, z9.b, #4
    lsr z3.b, z13.b, #4
    sub z2.b, z2.b, #8
    sub z3.b, z3.b, #8
    smopa za0.s, p0/m, p0/m, z17.b, z2.b
    smopa za1.s, p0/m, p0/m, z17.b, z3.b
    smopa za2.s, p0/m, p0/m, z21.b, z2.b
    smopa za3.s, p0/m, p0/m, z21.b, z3.b
    lsr z0.b, z10.b, #4
    lsr z1.b, z14.b, #4
    sub z0.b, z0.b, #8
    sub z1.b, z1.b, #8
    smopa za0.s, p0/m, p0/m, z18.b, z0.b
    smopa za1.s, p0/m, p0/m, z18.b, z1.b
    smopa za2.s, p0/m, p0/m, z22.b, z0.b
    smopa za3.s, p0/m, p0/m, z22.b, z1.b
    lsr z2.b, z11.b, #4
    lsr z3.b, z15.b, #4
    sub z2.b, z2.b, #8
    sub z3.b, z3.b, #8
    smopa za0.s, p0/m, p0/m, z19.b, z2.b
    smopa za1.s, p0/m, p0/m, z19.b, z3.b
    smopa za2.s, p0/m, p0/m, z23.b, z2.b
    smopa za3.s, p0/m, p0/m, z23.b, z3.b

    DUMP_ZA_4KB x17
    add x17, x17, #4096
    add x19, x19, #1024
    add x25, x25, #64
    subs x16, x16, #1
    b.ne 2b

    bl _fusor_sme_quant_batch_epilogue
    sub x23, x23, x28
    b 1b
9:
    QUANT_EPILOGUE

.macro T2_BLOCK w0l, w1l, w0h, w1h
    ld1w {z16.s-z19.s}, pn8/z, [x19]
    ld1w {z20.s-z23.s}, pn8/z, [x19, #4, mul vl]
    and z0.d, \w0l\().d, z27.d
    and z1.d, \w0h\().d, z27.d
    sub z0.b, z0.b, #1
    sub z1.b, z1.b, #1
    smopa za0.s, p0/m, p0/m, z16.b, z0.b
    smopa za1.s, p0/m, p0/m, z16.b, z1.b
    smopa za2.s, p0/m, p0/m, z20.b, z0.b
    smopa za3.s, p0/m, p0/m, z20.b, z1.b
    and z2.d, \w1l\().d, z27.d
    and z3.d, \w1h\().d, z27.d
    sub z2.b, z2.b, #1
    sub z3.b, z3.b, #1
    smopa za0.s, p0/m, p0/m, z17.b, z2.b
    smopa za1.s, p0/m, p0/m, z17.b, z3.b
    smopa za2.s, p0/m, p0/m, z21.b, z2.b
    smopa za3.s, p0/m, p0/m, z21.b, z3.b
    lsr z0.b, \w0l\().b, #2
    lsr z1.b, \w0h\().b, #2
    and z0.d, z0.d, z27.d
    and z1.d, z1.d, z27.d
    sub z0.b, z0.b, #1
    sub z1.b, z1.b, #1
    smopa za0.s, p0/m, p0/m, z18.b, z0.b
    smopa za1.s, p0/m, p0/m, z18.b, z1.b
    smopa za2.s, p0/m, p0/m, z22.b, z0.b
    smopa za3.s, p0/m, p0/m, z22.b, z1.b
    lsr z2.b, \w1l\().b, #2
    lsr z3.b, \w1h\().b, #2
    and z2.d, z2.d, z27.d
    and z3.d, z3.d, z27.d
    sub z2.b, z2.b, #1
    sub z3.b, z3.b, #1
    smopa za0.s, p0/m, p0/m, z19.b, z2.b
    smopa za1.s, p0/m, p0/m, z19.b, z3.b
    smopa za2.s, p0/m, p0/m, z23.b, z2.b
    smopa za3.s, p0/m, p0/m, z23.b, z3.b

    ld1w {z16.s-z19.s}, pn8/z, [x19, #8, mul vl]
    ld1w {z20.s-z23.s}, pn8/z, [x19, #12, mul vl]
    lsr z0.b, \w0l\().b, #4
    lsr z1.b, \w0h\().b, #4
    and z0.d, z0.d, z27.d
    and z1.d, z1.d, z27.d
    sub z0.b, z0.b, #1
    sub z1.b, z1.b, #1
    smopa za0.s, p0/m, p0/m, z16.b, z0.b
    smopa za1.s, p0/m, p0/m, z16.b, z1.b
    smopa za2.s, p0/m, p0/m, z20.b, z0.b
    smopa za3.s, p0/m, p0/m, z20.b, z1.b
    lsr z2.b, \w1l\().b, #4
    lsr z3.b, \w1h\().b, #4
    and z2.d, z2.d, z27.d
    and z3.d, z3.d, z27.d
    sub z2.b, z2.b, #1
    sub z3.b, z3.b, #1
    smopa za0.s, p0/m, p0/m, z17.b, z2.b
    smopa za1.s, p0/m, p0/m, z17.b, z3.b
    smopa za2.s, p0/m, p0/m, z21.b, z2.b
    smopa za3.s, p0/m, p0/m, z21.b, z3.b
    lsr z0.b, \w0l\().b, #6
    lsr z1.b, \w0h\().b, #6
    sub z0.b, z0.b, #1
    sub z1.b, z1.b, #1
    smopa za0.s, p0/m, p0/m, z18.b, z0.b
    smopa za1.s, p0/m, p0/m, z18.b, z1.b
    smopa za2.s, p0/m, p0/m, z22.b, z0.b
    smopa za3.s, p0/m, p0/m, z22.b, z1.b
    lsr z2.b, \w1l\().b, #6
    lsr z3.b, \w1h\().b, #6
    sub z2.b, z2.b, #1
    sub z3.b, z3.b, #1
    smopa za0.s, p0/m, p0/m, z19.b, z2.b
    smopa za1.s, p0/m, p0/m, z19.b, z3.b
    smopa za2.s, p0/m, p0/m, z23.b, z2.b
    smopa za3.s, p0/m, p0/m, z23.b, z3.b
    add x19, x19, #1024
.endm

.p2align 4
.globl _fusor_sme_quant_tile_t2
_fusor_sme_quant_tile_t2:
    QUANT_PROLOGUE
    mov z27.b, #0x03
1:
    cbz x23, 9f
    mov x8, #8
    cmp x23, x8
    csel x28, x23, x8, lo

    mov x16, x28
    mov x17, x21
2:
    zero {za}
    LOAD_ZIP_8QUADS x25
    T2_BLOCK z8, z9, z12, z13
    T2_BLOCK z10, z11, z14, z15

    add x8, x25, #64
    LOAD_ZIP_8QUADS x8
    T2_BLOCK z8, z9, z12, z13
    T2_BLOCK z10, z11, z14, z15

    DUMP_ZA_4KB x17
    add x17, x17, #4096
    add x25, x25, #128
    subs x16, x16, #1
    b.ne 2b

    bl _fusor_sme_quant_batch_epilogue
    sub x23, x23, x28
    b 1b
9:
    QUANT_EPILOGUE
"#,
        options(raw)
    );
}

#[cfg(target_os = "macos")]
pub(crate) use macos::{available, f32_matmul, quant_matmul};
