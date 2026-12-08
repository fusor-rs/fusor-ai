#![deny(unsafe_code)]

use std::hint::black_box;
use std::ops::Range;

use kernels::{DType, Matrix, QuantizedRows, Tensor, matmul, ops};
use team::{SharedBuf, Team};

#[cfg(target_arch = "wasm32")]
pub mod wasm;

pub const PREFILL_M: usize = 64;
pub const PREFILL_K: usize = 1024;
pub const PREFILL_N: usize = 1024;

pub const DECODE_M: usize = 1;
pub const DECODE_K: usize = 1024;
pub const DECODE_N: usize = 4096;

pub const SOFTMAX_LEN: usize = 65_536;
pub const NORM_ROWS: usize = 64;
pub const NORM_WIDTH: usize = 1024;
pub const QUANT_ROWS: usize = 64;
pub const QUANT_COLS: usize = 1024;

const COL_ALIGN: usize = 64;
#[cfg(not(feature = "compat-v010"))]
const NORM_EPS: f32 = 1e-6;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Throughput,
    Latency,
}

#[derive(Clone, Copy, Debug)]
pub struct CaseSpec {
    pub id: &'static str,
    pub label: &'static str,
    pub group: &'static str,
    pub kind: Kind,
    pub work_units: u64,
    pub unit: &'static str,
    pub supported_on_8t: bool,
}

pub const CASES: &[CaseSpec] = &[
    CaseSpec {
        id: "matmul_f32_prefill",
        label: "F32 prefill (64×1024×1024)",
        group: "prefill",
        kind: Kind::Throughput,
        work_units: (PREFILL_M * PREFILL_K * PREFILL_N) as u64,
        unit: "GMAC/s",
        supported_on_8t: true,
    },
    CaseSpec {
        id: "matmul_q7_prefill",
        label: "Q7b32 prefill (64×1024×1024)",
        group: "prefill",
        kind: Kind::Throughput,
        work_units: (PREFILL_M * PREFILL_K * PREFILL_N) as u64,
        unit: "GMAC/s",
        supported_on_8t: true,
    },
    CaseSpec {
        id: "matmul_q4_prefill",
        label: "Q4b32 prefill (64×1024×1024)",
        group: "prefill",
        kind: Kind::Throughput,
        work_units: (PREFILL_M * PREFILL_K * PREFILL_N) as u64,
        unit: "GMAC/s",
        supported_on_8t: true,
    },
    CaseSpec {
        id: "matmul_t2_prefill",
        label: "T2b128 prefill (64×1024×1024)",
        group: "prefill",
        kind: Kind::Throughput,
        work_units: (PREFILL_M * PREFILL_K * PREFILL_N) as u64,
        unit: "GMAC/s",
        supported_on_8t: true,
    },
    CaseSpec {
        id: "matmul_q7_decode",
        label: "Q7b32 decode (1×1024×4096)",
        group: "decode",
        kind: Kind::Throughput,
        work_units: (DECODE_M * DECODE_K * DECODE_N) as u64,
        unit: "GMAC/s",
        supported_on_8t: true,
    },
    CaseSpec {
        id: "matmul_q4_decode",
        label: "Q4b32 decode (1×1024×4096)",
        group: "decode",
        kind: Kind::Throughput,
        work_units: (DECODE_M * DECODE_K * DECODE_N) as u64,
        unit: "GMAC/s",
        supported_on_8t: true,
    },
    CaseSpec {
        id: "matmul_t2_decode",
        label: "T2b128 decode (1×1024×4096)",
        group: "decode",
        kind: Kind::Throughput,
        work_units: (DECODE_M * DECODE_K * DECODE_N) as u64,
        unit: "GMAC/s",
        supported_on_8t: true,
    },
    CaseSpec {
        id: "softmax_64k",
        label: "Softmax (65,536 f32)",
        group: "ops",
        kind: Kind::Latency,
        work_units: SOFTMAX_LEN as u64,
        unit: "ns/val",
        supported_on_8t: false,
    },
    CaseSpec {
        id: "rms_norm_1024",
        label: "RMSNorm (64×1024 f32)",
        group: "ops",
        kind: Kind::Latency,
        work_units: (NORM_ROWS * NORM_WIDTH) as u64,
        unit: "ns/val",
        supported_on_8t: false,
    },
    CaseSpec {
        id: "quantize_q7_64x1024",
        label: "Quantize Q7b32 (64×1024)",
        group: "ops",
        kind: Kind::Latency,
        work_units: (QUANT_ROWS * QUANT_COLS) as u64,
        unit: "ns/val",
        supported_on_8t: false,
    },
];

pub fn case_supported(id: &str) -> bool {
    #[cfg(feature = "compat-v010")]
    if matches!(id, "matmul_t2_prefill" | "matmul_t2_decode" | "softmax_64k") {
        return false;
    }
    CASES.iter().any(|case| case.id == id)
}

fn fill_pseudo_random(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed | 1;
    let mut values = Vec::with_capacity(len);
    for _ in 0..len {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        let bits = ((state >> 40) as u32) as f32 / (u32::MAX >> 8) as f32;
        values.push((bits * 2.0 - 1.0) * scale);
    }
    values
}

#[cfg(not(feature = "compat-v010"))]
fn fill_ternary(len: usize, seed: u64) -> Vec<f32> {
    let mut state = seed | 1;
    let mut values = Vec::with_capacity(len);
    for _ in 0..len {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        let val = match (state >> 61) % 3 {
            0 => -0.25_f32,
            1 => 0.0_f32,
            _ => 0.25_f32,
        };
        values.push(val);
    }
    values
}

#[cfg(feature = "compat-v010")]
struct EncodedWeight(Tensor);

#[cfg(not(feature = "compat-v010"))]
struct EncodedWeight(kernels::Table);

impl EncodedWeight {
    fn encode(dtype: DType, n: usize, k: usize, values: &[f32]) -> Self {
        #[cfg(feature = "compat-v010")]
        {
            Self(Tensor::encode(dtype, vec![n, k], values))
        }
        #[cfg(not(feature = "compat-v010"))]
        {
            let tensor = Tensor::encode(dtype, vec![n, k], values)
                .expect("benchmark dimensions are valid multiples of group size");
            let table = kernels::Table::new(tensor).expect("encoded benchmark matrix is valid");
            Self(table)
        }
    }

    fn matrix(&self) -> Matrix<'_> {
        #[cfg(feature = "compat-v010")]
        {
            self.0.matrix().expect("benchmark matrix is valid")
        }
        #[cfg(not(feature = "compat-v010"))]
        {
            self.0.matrix()
        }
    }
}

struct MatmulTarget<'a> {
    #[cfg(feature = "compat-v010")]
    rows: usize,
    cols_total: usize,
    out: &'a SharedBuf,
}

fn run_matmul_slice(
    weights: &Matrix<'_>,
    input: &kernels::Input<'_>,
    cols: Range<usize>,
    target: &MatmulTarget<'_>,
) {
    let n = target.cols_total;
    #[cfg(feature = "compat-v010")]
    {
        matmul(weights, input, target.rows, cols, |row, col, val| {
            target.out.set(row * n + col, val);
        });
    }
    #[cfg(feature = "compat-v012")]
    {
        matmul(weights, input, cols, |row, col, val| {
            target.out.set(row * n + col, val);
        });
    }
    #[cfg(all(not(feature = "compat-v010"), not(feature = "compat-v012")))]
    {
        matmul(weights, input, cols, |row, col, vals| {
            let base = row * n + col;
            target.out.part(base..base + 4).copy_from_slice(&vals);
        });
    }
}

pub struct MatmulCase {
    #[cfg(feature = "compat-v010")]
    rows: usize,
    n: usize,
    weights: EncodedWeight,
    x: Vec<f32>,
    qrows: QuantizedRows,
    out: SharedBuf,
}

impl MatmulCase {
    pub fn new(dtype: DType, rows: usize, k: usize, n: usize, seed: u64) -> Self {
        let raw_w = match dtype {
            #[cfg(not(feature = "compat-v010"))]
            DType::T2b128 => fill_ternary(n * k, seed),
            _ => fill_pseudo_random(n * k, seed, 0.5),
        };
        let weights = EncodedWeight::encode(dtype, n, k, &raw_w);
        let x = fill_pseudo_random(rows * k, seed ^ 0x9E37_79B9, 1.0);
        Self {
            #[cfg(feature = "compat-v010")]
            rows,
            n,
            weights,
            x,
            qrows: QuantizedRows::default(),
            out: SharedBuf::new(rows * n),
        }
    }

    pub fn run(&mut self, team: &Team, iters: u32) -> f32 {
        let matrix = self.weights.matrix();
        #[cfg(feature = "compat-v010")]
        let input = self.qrows.input(&matrix, &self.x, self.rows);
        #[cfg(not(feature = "compat-v010"))]
        let input = self.qrows.input(&matrix, &self.x);

        let target = MatmulTarget {
            #[cfg(feature = "compat-v010")]
            rows: self.rows,
            cols_total: self.n,
            out: &self.out,
        };
        let n = self.n;
        if team.threads() > 1 {
            team.run(|ctx| {
                let cols = ctx.split(n, COL_ALIGN);
                for _ in 0..iters {
                    run_matmul_slice(&matrix, &input, cols.clone(), &target);
                    ctx.barrier();
                }
            });
            return black_box(target.out.get(0));
        }
        let mut checksum = 0.0_f32;
        for _ in 0..iters {
            run_matmul_slice(&matrix, &input, 0..n, &target);
            checksum += black_box(target.out.get(0));
        }
        black_box(checksum)
    }
}

pub struct SoftmaxCase {
    #[cfg(not(feature = "compat-v010"))]
    scores: Vec<f32>,
}

impl SoftmaxCase {
    pub fn new(seed: u64) -> Self {
        #[cfg(feature = "compat-v010")]
        {
            let _ = seed;
            Self {}
        }
        #[cfg(not(feature = "compat-v010"))]
        Self {
            scores: fill_pseudo_random(SOFTMAX_LEN, seed, 4.0),
        }
    }

    pub fn run(&mut self, iters: u32) -> f32 {
        #[cfg(feature = "compat-v010")]
        {
            let _ = iters;
            0.0
        }
        #[cfg(not(feature = "compat-v010"))]
        {
            let mut checksum = 0.0_f32;
            for iter in 0..iters {
                let idx = (iter as usize) & (SOFTMAX_LEN - 1);
                self.scores[idx] = 2.0;
                ops::softmax(&mut self.scores);
                checksum += black_box(self.scores[idx]);
            }
            black_box(checksum)
        }
    }
}

pub struct RmsNormCase {
    x: Vec<f32>,
    weight: Vec<f32>,
    out: Vec<f32>,
}

impl RmsNormCase {
    pub fn new(seed: u64) -> Self {
        Self {
            x: fill_pseudo_random(NORM_ROWS * NORM_WIDTH, seed, 1.0),
            weight: fill_pseudo_random(NORM_WIDTH, seed ^ 0x517C_C1B7, 1.0),
            out: vec![0.0_f32; NORM_ROWS * NORM_WIDTH],
        }
    }

    pub fn run(&mut self, iters: u32) -> f32 {
        let mut checksum = 0.0_f32;
        for _ in 0..iters {
            for row in 0..NORM_ROWS {
                let start = row * NORM_WIDTH;
                let end = start + NORM_WIDTH;
                #[cfg(feature = "compat-v010")]
                ops::rms_norm(&self.x[start..end], &self.weight, &mut self.out[start..end]);
                #[cfg(not(feature = "compat-v010"))]
                ops::rms_norm(
                    &self.x[start..end],
                    &self.weight,
                    NORM_EPS,
                    &mut self.out[start..end],
                );
            }
            checksum += black_box(self.out[0]);
        }
        black_box(checksum)
    }
}

pub struct QuantizeCase {
    weights: EncodedWeight,
    x: Vec<f32>,
    qrows: QuantizedRows,
}

impl QuantizeCase {
    pub fn new(seed: u64) -> Self {
        let raw_w = fill_pseudo_random(COL_ALIGN * QUANT_COLS, seed, 0.5);
        Self {
            weights: EncodedWeight::encode(DType::Q7b32, COL_ALIGN, QUANT_COLS, &raw_w),
            x: fill_pseudo_random(QUANT_ROWS * QUANT_COLS, seed ^ 0x243F_6A88, 1.0),
            qrows: QuantizedRows::default(),
        }
    }

    pub fn run(&mut self, iters: u32) -> f32 {
        let matrix = self.weights.matrix();
        let mut checksum = 0.0_f32;
        for iter in 0..iters {
            self.x[(iter as usize) & (QUANT_COLS - 1)] += 1e-4;
            #[cfg(feature = "compat-v010")]
            let input = self.qrows.input(&matrix, &self.x, QUANT_ROWS);
            #[cfg(not(feature = "compat-v010"))]
            let input = self.qrows.input(&matrix, &self.x);
            let _ = black_box(input);
            checksum += 1.0;
        }
        black_box(checksum)
    }
}

pub enum PreparedCase {
    Matmul(MatmulCase),
    Softmax(SoftmaxCase),
    RmsNorm(RmsNormCase),
    Quantize(QuantizeCase),
}

impl PreparedCase {
    pub fn prepare(id: &str) -> Option<Self> {
        if !case_supported(id) {
            return None;
        }
        match id {
            "matmul_f32_prefill" => Some(Self::Matmul(MatmulCase::new(
                DType::F32,
                PREFILL_M,
                PREFILL_K,
                PREFILL_N,
                1,
            ))),
            "matmul_q7_prefill" => Some(Self::Matmul(MatmulCase::new(
                DType::Q7b32,
                PREFILL_M,
                PREFILL_K,
                PREFILL_N,
                2,
            ))),
            "matmul_q4_prefill" => Some(Self::Matmul(MatmulCase::new(
                DType::Q4b32,
                PREFILL_M,
                PREFILL_K,
                PREFILL_N,
                3,
            ))),
            #[cfg(not(feature = "compat-v010"))]
            "matmul_t2_prefill" => Some(Self::Matmul(MatmulCase::new(
                DType::T2b128,
                PREFILL_M,
                PREFILL_K,
                PREFILL_N,
                4,
            ))),
            "matmul_q7_decode" => Some(Self::Matmul(MatmulCase::new(
                DType::Q7b32,
                DECODE_M,
                DECODE_K,
                DECODE_N,
                5,
            ))),
            "matmul_q4_decode" => Some(Self::Matmul(MatmulCase::new(
                DType::Q4b32,
                DECODE_M,
                DECODE_K,
                DECODE_N,
                6,
            ))),
            #[cfg(not(feature = "compat-v010"))]
            "matmul_t2_decode" => Some(Self::Matmul(MatmulCase::new(
                DType::T2b128,
                DECODE_M,
                DECODE_K,
                DECODE_N,
                7,
            ))),
            "softmax_64k" => Some(Self::Softmax(SoftmaxCase::new(8))),
            "rms_norm_1024" => Some(Self::RmsNorm(RmsNormCase::new(9))),
            "quantize_q7_64x1024" => Some(Self::Quantize(QuantizeCase::new(10))),
            _ => None,
        }
    }

    pub fn run(&mut self, team: &Team, iters: u32) -> f32 {
        match self {
            Self::Matmul(case) => case.run(team, iters),
            Self::Softmax(case) => case.run(iters),
            Self::RmsNorm(case) => case.run(iters),
            Self::Quantize(case) => case.run(iters),
        }
    }
}
