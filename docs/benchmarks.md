# Kernel, Block, Media, SME2 and WebAssembly Optimization Ledger

Measurements of `fusor-ai` from base commit `9445ef6` on Apple M4 Pro (10P+4E cores, 24 GB RAM,
`FEAT_SME` + `FEAT_SME2`, 64-byte SVL), Rust `1.99.0`, and Node `v22.16.0` (V8 `12.4`,
`+simd128` and `+simd128,+relaxed-simd`).

These figures come from standalone native and Node V8 microbenchmarks against the workspace
crates (`crates/kernels`, `crates/media`, `crates/blocks`, `models/indra-ocr`, `models/parakeet`,
`models/phonon`, `models/ming`). Browser page wall-clock figures (`knowledge.md`) require running
`just integrate --all --bench` against sibling product checkouts with model weights.

## Summary of cumulative gains (base `9445ef6` to current tree)

### Native aarch64 (Apple M4 Pro: ARMv9 SME2 `fmopa`/`smopa` + NEON)

| Workload | Base (1T) | Current (1T) | 1T Speedup | Current (8T) |
| --- | ---: | ---: | ---: | ---: |
| `matmul_f32` 64×576×256 (`indra-ocr`) | ~17 GMAC/s | 341–411 GMAC/s | ~20–24× | 306 GMAC/s |
| `matmul_f32` 64×768×1152 (VLM patch) | 30.8 GMAC/s | 358–420 GMAC/s | 11.6–13.6× | 685 GMAC/s |
| `matmul_f32` 64×1024×1024 | ~31 GMAC/s | 348 GMAC/s | ~11× | 728 GMAC/s (1.46 TFLOPS) |
| `matmul_t2` 64×4096×1024 (`parakeet`) | ~105 GMAC/s | 1,070.6 GMAC/s | ~10.2× | 1,773.2 GMAC/s (3.55 TOPS) |
| `matmul_t2` 64×1024×1024 | ~119 GMAC/s | 746.8 GMAC/s | 6.3× | 1,447.5 GMAC/s (2.90 TOPS) |
| `matmul_q4` 64×4096×1024 | ~70 GMAC/s | 518.4 GMAC/s | ~7.4× | 915.3 GMAC/s |
| `matmul_q7` 64×4096×1024 | ~72 GMAC/s | 503.3 GMAC/s | ~7.0× | 905.9 GMAC/s |
| `matmul_t2` / `q4` / `q7` decode 1×4096×1024 | — | 92.3 / 87.4 / 75.2 GMAC/s | 1.13–1.45× over Wave 1 | — |
| `conv2d_f32` 64×64×64→64 k=3×3 | 5.525 ms | 0.813 ms | 6.8× | 0.241 ms (625 GMAC/s) |
| `conformer_t2` 64 frames (full layer) | 5.684 ms | 1.439 ms | 3.95× | 0.534 ms (10.6× vs base 1T) |
| `indra_skew` 800×600 | 114.2 ms | 53.8 ms | 2.12× | 11.37 ms (10.05× E2E, ~12.4× search) |
| `media_resize_lanczos` 640×480→384×288 | 5.840 ms | 1.548 ms | 3.77× | — |
| `media_fbank` 1 s 16 kHz 80-mel | 1.114 ms | 0.524 ms | 2.13× | — |
| `softmax` 65,536 f32 | 1.035 ns/val | 0.444 ns/val | 2.33× | — |

### WebAssembly Relaxed SIMD (`+simd128,+relaxed-simd`, 1 core, Node v22 V8)

| Workload | Base | Current | Speedup |
| --- | ---: | ---: | ---: |
| `matmul_f32` 64×576×256 | 22.4 GMAC/s (0.421 ms) | 50.60 GMAC/s (0.186 ms) | 2.26× |
| `matmul_f32` 64×768×1152 | 23.6 GMAC/s (2.398 ms) | 51.91 GMAC/s | 2.20× |
| `matmul_t2` 64×4096×1024 | ~118 GMAC/s | 159.78 GMAC/s (1.680 ms) | ~1.35× |
| `matmul_t2` 64×1024×1024 | 119.6 GMAC/s (0.561 ms) | 156.51 GMAC/s (0.429 ms) | 1.31× |
| `matmul_q7` 64×1024×1024 | 118.2 GMAC/s (0.568 ms) | 145.31 GMAC/s (0.462 ms) | 1.23× |
| `matmul_q4` 64×1024×1024 | 111.3 GMAC/s (0.603 ms) | 136.85 GMAC/s (0.490 ms) | 1.23× |
| `matmul_q7` cold decode 1×1024×16384 | 1.276 ms | 0.570 ms | 2.24× |
| `matmul_t2` / `q4` warm decode 1×1024×16384 | 49.2 / 65.8 GMAC/s (Wave 1) | 91.88 / 78.63 GMAC/s | 1.87× / 1.20× over Wave 1 |
| `quantize_rows` 64×1024 (`Q7b32` / `T2b128`) | ~0.33 ns/val | 0.137 / 0.141 ns/val | ~2.4× |
| `depthwise` 3×3 / 5×5 | 0.435 / 0.465 ms | 0.153 / 0.172 ms | 2.84× / 2.70× |
| `softmax` 65,536 f32 | 1.079 ns/val | 0.433 ns/val | 2.49× |
| `elu_sweep` 65,536 f32 | 0.094 ms | 0.023 ms (0.357 ns/val) | 4.1× |
| `exp` / `silu` / `gelu_tanh` / `glu` 65,536 f32 | 0.505–0.660 ns/val (Wave 2A) | 0.295–0.427 ns/val | 1.49–1.71× over Wave 2A |
| `attention::attend` 8h×64d×256 (`Fast`) | ~1.8 ms | 1.013 ms | ~1.8× |
| `media_resize_lanczos` 640×480→384×288 | ~6.40 ms | 2.258 ms | ~2.8× |
| `indra_lines_decode` 512×512×3 | 2.128 ms | 1.063 ms | 2.00× |

### WebAssembly SIMD128 (`+simd128`, non-relaxed, 1 core, Node v22 V8)

| Workload | Base | Current | Speedup |
| --- | ---: | ---: | ---: |
| `matmul_t2` 64×4096×1024 / 64×1024×1024 | 24.3 GMAC/s (2.766 ms) | 75.55 / 75.41 GMAC/s | 3.11× |
| `matmul_q4` 64×1024×1024 | 25.0 GMAC/s (2.687 ms) | 60.26 GMAC/s | 2.41× |
| `matmul_q7` 64×1024×1024 | 25.8 GMAC/s (2.603 ms) | 51.14 GMAC/s | 1.98× |
| `matmul_q7` cold decode 1×1024×16384 | 2.706 ms | 1.027 ms | 2.63× |
| `matmul_t2` / `q4` / `q7` warm decode 1×1024×16384 | 33.4 / 30.3 / 32.1 (Wave 1) | 56.74 / 42.86 / 44.18 GMAC/s | 1.38–1.70× over Wave 1 |
| `matmul_f32` 64×576×256 | 0.420 ms | 0.307 ms (30.70 GMAC/s) | 1.37× |
| `depthwise` 3×3 | 0.438 ms | 0.154 ms | 2.84× |
| `softmax` 65,536 f32 | 1.088 ns/val | 0.601 ns/val | 1.81× |
| `elu_sweep` 65,536 f32 | 0.095 ms | 0.033 ms | 2.88× |

## Stage-by-stage changes and mechanisms

### Wave 1 — Bit-exact core kernel multipliers
- **Non-relaxed WASM SIMD128 quantized matmul** (`crates/kernels/src/arch/wasm.rs`, `matmul.rs`):
  Replaced per-chunk `extmul` + `extadd_pairwise` + `shuffle` with pre-widened `i16x8`
  accumulation and deferred horizontal reduction (overflow-free per group for `T2b128`/`Q4b32`,
  and per 4 words for `Q7b32`), plus branchless `T2b128` bit-pair extraction on WASM and NEON.
  - SIMD128 prefill: `T2` 2.50×, `Q4` 2.19×, `Q7` 1.77×; `conv2d_q7` 1.57×; `attention_attend` 1.47×.
- **Cold LM head V8 Liftoff tiering fix and single-row decode** (`matmul.rs`, `blocks/src/lm.rs`):
  Column-chunked `quant_single` (`COLS_PER_CALL = 64`, register-resident sums with no volatile
  stack spills) so V8 TurboFan tiers up on the first 64 columns instead of executing wide
  vocabulary heads in Liftoff; `Prediction::predict` uses `head.project_quads`; `lm::Reader::read`
  caps 1-row decode at `DECODE_THREADS = 8` via `team.run_on`.
  - Cold `lm_head_q7`: 2.95× on SIMD128, 1.56× on Relaxed SIMD.
- **4×4 register-blocked `f32_matmul` (`dot_f32_tile`)** (`matmul.rs`, `arch/wasm.rs`, `arch/neon.rs`):
  Eliminates 4× redundant activation reloads and the `strip` staging buffer.
  - Native NEON `f32`: 1.73× (53.4 GMAC/s); WASM `f32`: 1.19× (28.2 GMAC/s unfused ceiling).
- **NEON backend catch-up** (`arch/neon.rs`):
  `TILE = 4` (eliminating 34-register spills on 32-register aarch64: NEON `Q7` 1.44× to
  128.8 GMAC/s), 4-accumulator `maximum`, `ROUNDING` (`1.5·2²³`) + `vuzp1` `quantize_block`,
  2-run `exp_sweep` with integer exponent addition, and tree `absmax`.

### Wave 2A — Bit-exact SIMD convolutions, activation/norm/RoPE sweeps and media preprocessing
- **`Depthwise2d` + quad-store convolutions** (`crates/kernels/src/conv.rs`, `arch/*`):
  Structural `(image, row, col)` loops with precomputed tap offsets and interior `depthwise_quad`
  fast path (4 interior pixels × vector channels held in registers across taps); added
  `Conv2d::forward_quads`, `forward_upsampled_quads`, and `project_rows_quads`.
  - `depthwise_3x3`: 2.03× WASM / 1.59× NEON; `depthwise_5x5`: 1.88× SIMD128 / 1.79× Relaxed.
- **Explicit SIMD sweeps and fast `Q7b32` KV packing** (`ops.rs`, `quant.rs`, `blocks/src/attention.rs`):
  Added `gelu_erf_sweep`, `elu_sweep` (1.84× WASM), `hard_swish_sweep`, `quick_gelu_sweep`,
  `glu_f32`, `mul_add_f32`, explicit SIMD `rms_norm`/`layer_norm` affine passes, `rope_half` and
  `rope_interleaved`, plus `pack_q7_lane` and single `keys.extend(keys)` in attention.
- **Media preprocessing** (`crates/media/src/{image.rs, mel.rs, fbank.rs}`):
  Flattened `Weights` into `(spans, taps)`, row-major vertical pass, and 4-row auto-vectorized
  horizontal `horizontal_const::<C>` in `Pixels::resize` (3.77× NEON, ~2.82× WASM); 4-aligned
  sparse triangular mel filters and hoisted FFT scratch in `mel.rs` and `fbank.rs` (2.13× NEON,
  ~1.51× WASM).

### Wave 2B — Bit-exact shared block upgrades (`crates/blocks`)
- **Conformer** (`conformer.rs`, `conformer/attention.rs`, `conformer/subsampling/kernel.rs`):
  Team-shared `SharedQuant` buffers (`prepare_normed`, `prepare_buffer`, shared `table_quant`,
  removing 7/8 of quantization on 8 workers), `ROWS_PER_CALL`-chunked `project_quads` + L1-hot
  `silu_sweep`, SIMD `glu_f32` and `mul_add_f32`, 4-key `axpy_f32_many` in `mix`, and division-free
  subsampler indexing.
  - Single-thread gain: 1.20–1.22× NEON, 1.16–1.17× Relaxed, 1.07–1.11× SIMD128; 8-thread NEON
    `conformer_q7_64f` 7.63× and `conformer_t2_64f` 6.12× vs pre-Wave-2B 1T.
- **Vocoders, flow heads and vision towers** (`causal.rs`, `seanet.rs`, `convnext.rs`,
  `adaln_mlp.rs`, `code2wav.rs`, `istft.rs`, `vit/tower.rs`, `attention.rs`):
  Zero-copy `window == 1` path, pixel-once `Band` int8 quantization in `causal.rs`,
  `project_quads`, `elu_sweep`/`gelu_erf_sweep`/`silu_sweep`, modulo-free `Snake` chunking,
  amortized `istft` head cursor, and `move` PV store closure in `attention.rs`.
  - `seanet_q7_8f`: 1.43× Relaxed / 1.33× NEON; `convnext_q7_16r`: 1.42× NEON / 1.38× Relaxed.

### Wave 3 — Bit-exact OCR, STT and TTS model pipelines
- **`indra-ocr`** (`media/src/opencv.rs`, `models/indra-ocr/model/src/{page,session,lines,plane,mobile,detector,sequence,lm}.rs`):
  Fused zero-allocation `rotated_row_sums` with analytical interior x-clipping and zero-ink fast
  paths parallelized over `Team` (`indra_skew_800x600`: 114.2 → 11.37 ms on 8T, 10.05× E2E);
  background-skipping `lines::decode` (2.00× WASM); quad-store convs and `hard_swish_sweep`;
  cache-linear row-major `Block::squeeze`; cached `[f64; 8]` backoffs and zero-`HashMap` flat
  beam lookup in CTC `lm.rs`.
- **`parakeet` / `phonon` / `ming`** (`parakeet/features.rs`, `phonon/{lm,mimi}.rs`, `ming/vocoder.rs`):
  Precomputed per-frame power spectrum and frame-major `normalize()` in `parakeet` (1.32× NEON /
  1.23× WASM); reused `QuantizedRows` and scratch buffers across frames in `phonon` and `ming`,
  and hoisted team-shared `prepare_spectrum` (`final_norm` + `quantize_rows`) in `ming/vocoder.rs`.

### Prong 1 — Apple M4 Pro / ARMv9 SME2 Matrix Engine (`crates/kernels/src/arch/sme.rs`)
- **Runtime detection**: `sysctlbyname` checks `hw.optional.arm.FEAT_SME == 1` and
  `FEAT_SME2 == 1` on macOS, then confirms `rdsvl == 64` (cached in `AtomicU8`). Non-SME CPUs
  fall back cleanly to NEON.
- **F32 `fmopa` kernel (`f32_matmul`)**: 64×256 panel blocking (`K_TILE = 128`, stack-only),
  hardware `ZA` 32×32 transpose consuming 128-byte cache lines, 4×-unrolled 32×32 `fmopa` inner
  loop, and sequential-`k` NEON `f32_matmul_narrow` for `rows < 5` to preserve streaming bit-exact
  parity tests.
  - 1T: 6.9–11.7× over Wave 1 NEON (280–358 GMAC/s); 8T: 2.6–3.5× (559–728 GMAC/s).
- **Quantized `smopa` kernel (`Q7b32`, `Q4b32`, `T2b128`, unchanged quad weight layout)**:
  Hardware `ZA` activation packing, zero-stack in-register weight transposition (`ld1b` + SME2
  `zip {z.q, z.q}`), and four epilogue optimizations cutting epilogue cost from 307 to ~49 ns/group
  (6.3×):
  1. 4-group predicated `ld1w` + `zip .q` scale loading (eliminating 79 ns store-forwarding stall).
  2. In-register `zero_point` subtraction + signed `smopa` (eliminating `a_corrs` packing and 64 `add`s).
  3. 4 `fmopa` outer products of `a_scales × w_scales` replacing 64 single-vector SVE `fmul`s
     (89.4 → 1.9 ns, 46× faster).
  4. 8-group batched accumulation directly into `ZA` via SME2 4-vector `fmla za.s[w8, 0, vgx4]`.
  - 1T: `T2b128` 6.3–9.0× (747–940 GMAC/s), `Q4b32` 3.9–5.5× (397–443 GMAC/s), `Q7b32` 3.8–4.3×
    (389–442 GMAC/s); 8T: `T2b128` up to 1,773 GMAC/s (3.55 TOPS), `Q4`/`Q7` up to 906–915 GMAC/s.

### Prong 2 — Unchained WebAssembly Relaxed SIMD, SIMD128 & Cross-Target Math
*Relaxes strict bit-for-bit rounding against unfused scalar while preserving all f64 reference
tests (`every_backend_matches_the_dequantized_product`, `exp_and_activations_match_the_f64_reference`,
Relaxed-vs-SIMD128 matmul max diff `≤ 2.86e-6`).*

- **FMA across WASM Relaxed SIMD & NEON** (`arch/wasm.rs`, `arch/neon.rs`, `ops.rs`):
  `f32x4_relaxed_madd` / `vfmaq_f32` in `dot_f32*`, `mul_add_f32`, `depthwise_quad`, `exp`,
  `gelu_tanh`, `gelu_erf`, `hard_swish` (`matmul_f32` Relaxed: 29.97 → 51.91 GMAC/s, 1.73×).
- **Reciprocal multiplication replacing vector divisions** (`arch/wasm.rs`, `arch/neon.rs`, `ops.rs`,
  `matmul.rs`, `blocks/src/attention.rs`):
  `quantize_block_inv` + 2-block interleaved `quantize_blocks_32` with `#[cold]` subnormal
  division fallback (`quantize_rows` 1.31× over Wave 1, ~2.4× over base); `softmax` via
  `Exponentials::Exact.apply` + `scale_f32(1.0 / total)` (2.49× Relaxed, 2.33× Native, 1.81× SIMD128);
  precomputed `1.0 / sum` per query in `attention.rs`.
- **Minimax FMA `exp` & 4-quad sweeps** (`ops.rs`, `arch/wasm.rs`, `arch/neon.rs`):
  Degree-6 minimax FMA `exp` (`1.10e-7` max relative error on `[-20, 20]`, `elu < 4.6e-8`),
  degree-4 minimax `exp_fast` (`3.70e-6`, 16× below the `6e-5` bound), and 4-quad unrolled sweeps
  (1.49–1.71× over Wave 2A).
- **WASM Relaxed SIMD & SIMD128 matmul breakthroughs** (`matmul.rs`, `arch/wasm.rs`):
  - Relaxed prefill: `TILE = 4, QUADS = 3` register-resident `sums` (12 dots + 12 sums, zero
    inner-loop spills), `BROADCAST_COLS = 4096`, wide-K L1-resident `quant_tile_kpanels`, and
    single-load `accumulate_q4_word_outer` (`T2` 159.8, `Q7` 145.3, `Q4` 136.9 GMAC/s).
  - Non-relaxed SIMD128: `Weights = v128` with raw `v128_load32_splat` + `i16x8_extmul_low/high`
    and `u32x4_shr` + opaque mask (preventing LLVM from proving bit 7 == 0 and lowering
    `extmul_s` into `sxtl + uxtl + mla`, unlocking V8 TurboFan's fused `smlal`/`smlal2`: SIMD128
    `T2` 64×4096 +32% to 75.55 GMAC/s, `T2` decode +72% to 56.74 GMAC/s).
  - Single-row decode (`ROWS == 1`): pre-broadcast row once (`k ≤ 4096`), `store`-independent
    `quant_single` (one shared TurboFan compilation across every linear layer), and 2-quad
    multi-accumulator `single_group_pair` (`T2` decode 91.9 GMAC/s Relaxed, 93.7 GMAC/s Native).

## Verification

Passed across the full 88-crate workspace on Rust `1.99.0`:
- `cargo +1.99.0 fmt --all -- --check`
- `cargo +1.99.0 test --workspace --features fusor-ai-team/threads --locked`
- `cargo +1.99.0 clippy --workspace --all-targets --features fusor-ai-team/threads --locked -- -D warnings`
- `cargo +1.99.0 doc --workspace --no-deps --locked`
- `cargo +1.99.0 clippy --workspace --target wasm32-unknown-unknown --locked -- -D warnings`
  (plain `+simd128` and `target/relaxed` `+simd128,+relaxed-simd`)
- `node scripts/check-wasm-imports.mjs --selftest`, host JS/shell/Python syntax checks

Pending outside-sandbox checks:
- `just layers`
- `just integrate --all --bench` (and `--bless` where Prong 2's FMA / reciprocal rounding shifts
  outputs within reference parity) to measure full browser page timings before updating
  `knowledge.md` or model baselines.
