# fusor-ai Benchmarks

Reproducible, version-tracked kernel performance across every release of `fusor-ai`, measured apples-to-apples on **Apple M4 Pro** (14 cores, 24 GB RAM, `rustc 1.99.0 (b940084d7 2026-09-28)`, Node `v22.16.0` / V8 `12.4.254.21`).

Every data point is the median of 7 timed samples (after adaptive warmup to ≥ 120 ms per sample) produced by the standalone [benchmark suite](suite/) and stored as an immutable JSON snapshot under [results/](results/).

## Prefill Matmul Throughput by Version

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="charts/prefill-throughput-dark.svg">
    <img src="charts/prefill-throughput-light.svg" alt="fusor-ai prefill matmul throughput across releases">
  </picture>
</p>

## Single-Row LM Decode & Core Ops by Version

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="charts/decode-and-ops-dark.svg">
    <img src="charts/decode-and-ops-light.svg" alt="fusor-ai single-row decode speed and core ops across releases">
  </picture>
</p>

## Version-over-Version Results

### Native aarch64 · 1 Thread

| Workload | `v0.1.0` | `v0.1.2` | `v0.1.3` | `v0.1.4` | `v0.1.5` | `v0.1.7` | Gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| T2b128 prefill 64×1024×1024 (GMAC/s) | — | 86.6 | 69.0 | 68.7 | 104 | 533 | **6.16×** |
| Q4b32 prefill 64×1024×1024 (GMAC/s) | 55.4 | 66.8 | 37.0 | 52.9 | 87.1 | 284 | **5.13×** |
| Q7b32 prefill 64×1024×1024 (GMAC/s) | 54.9 | 71.2 | 53.4 | 53.2 | 100 | 278 | **5.07×** |
| F32 prefill 64×1024×1024 (GMAC/s) | 5.1 | 13.2 | 13.1 | 13.1 | 22.7 | 307 | **60.75×** |
| T2b128 decode 1×1024×4096 (GMAC/s) | — | 37.2 | 43.3 | 43.6 | 45.2 | 66.8 | **1.79×** |
| Q4b32 decode 1×1024×4096 (GMAC/s) | 46.2 | 51.0 | 51.4 | 52.0 | 52.1 | 62.3 | **1.35×** |
| Q7b32 decode 1×1024×4096 (GMAC/s) | 41.4 | 41.7 | 46.5 | 46.4 | 46.5 | 53.4 | **1.29×** |
| Softmax 65,536 f32 (ns/val) | — | 1.13 | 1.68 | 1.66 | 1.67 | 0.57 | **1.99×** |
| RMSNorm 64×1024 (ns/val) | 0.38 | 0.38 | 0.37 | 0.37 | 0.37 | 0.41 | **0.91×** |
| Quantize Q7b32 64×1024 (ns/val) | 0.20 | 0.22 | 0.22 | 0.22 | 0.21 | 0.14 | **1.36×** |

### Native aarch64 · 8 Threads

| Workload | `v0.1.0` | `v0.1.2` | `v0.1.3` | `v0.1.4` | `v0.1.5` | `v0.1.7` | Gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| T2b128 prefill 64×1024×1024 (GMAC/s) | — | 321 | 236 | 230 | 290 | 850 | **2.65×** |
| Q4b32 prefill 64×1024×1024 (GMAC/s) | 137 | 222 | 190 | 197 | 188 | 524 | **3.84×** |
| Q7b32 prefill 64×1024×1024 (GMAC/s) | 138 | 240 | 172 | 179 | 302 | 445 | **3.22×** |
| F32 prefill 64×1024×1024 (GMAC/s) | 25.2 | 96.8 | 88.2 | 87.2 | 62.3 | 457 | **18.12×** |
| T2b128 decode 1×1024×4096 (GMAC/s) | — | 156 | 161 | 156 | 158 | 202 | **1.30×** |
| Q4b32 decode 1×1024×4096 (GMAC/s) | 119 | 152 | 155 | 157 | 146 | 200 | **1.68×** |
| Q7b32 decode 1×1024×4096 (GMAC/s) | 111 | 131 | 125 | 125 | 87.1 | 129 | **1.16×** |

### WebAssembly Relaxed SIMD · 1 Core (V8)

| Workload | `v0.1.0` | `v0.1.2` | `v0.1.3` | `v0.1.4` | `v0.1.5` | `v0.1.7` | Gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| T2b128 prefill 64×1024×1024 (GMAC/s) | — | 51.2 | 87.3 | 87.5 | 104 | 113 | **2.21×** |
| Q4b32 prefill 64×1024×1024 (GMAC/s) | 34.2 | 47.0 | 66.7 | 66.9 | 91.7 | 99.1 | **2.90×** |
| Q7b32 prefill 64×1024×1024 (GMAC/s) | 33.6 | 49.9 | 61.5 | 61.5 | 89.1 | 101 | **3.01×** |
| F32 prefill 64×1024×1024 (GMAC/s) | 6.5 | 11.6 | 11.5 | 11.5 | 20.1 | 36.4 | **5.61×** |
| T2b128 decode 1×1024×4096 (GMAC/s) | — | 20.7 | 34.0 | 34.2 | 34.1 | 65.8 | **3.18×** |
| Q4b32 decode 1×1024×4096 (GMAC/s) | 27.4 | 39.4 | 48.8 | 48.8 | 48.9 | 57.8 | **2.11×** |
| Q7b32 decode 1×1024×4096 (GMAC/s) | 28.3 | 39.8 | 45.5 | 46.2 | 46.0 | 48.5 | **1.71×** |
| Softmax 65,536 f32 (ns/val) | — | 4.51 | 1.69 | 1.69 | 1.56 | 0.52 | **8.70×** |
| RMSNorm 64×1024 (ns/val) | 0.31 | 0.32 | 0.32 | 0.32 | 0.32 | 0.40 | **0.79×** |
| Quantize Q7b32 64×1024 (ns/val) | 0.43 | 0.46 | 0.46 | 0.46 | 0.26 | 0.19 | **2.32×** |

### WebAssembly SIMD128 · 1 Core (V8)

| Workload | `v0.1.0` | `v0.1.2` | `v0.1.3` | `v0.1.4` | `v0.1.5` | `v0.1.7` | Gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| T2b128 prefill 64×1024×1024 (GMAC/s) | — | 25.5 | 20.4 | 20.4 | 17.6 | 54.3 | **2.13×** |
| Q4b32 prefill 64×1024×1024 (GMAC/s) | 20.9 | 24.3 | 19.1 | 19.1 | 18.0 | 43.2 | **2.07×** |
| Q7b32 prefill 64×1024×1024 (GMAC/s) | 22.2 | 25.1 | 16.0 | 16.0 | 18.6 | 36.1 | **1.63×** |
| F32 prefill 64×1024×1024 (GMAC/s) | 6.5 | 11.6 | 11.6 | 11.4 | 20.1 | 22.2 | **3.40×** |
| T2b128 decode 1×1024×4096 (GMAC/s) | — | 13.2 | 15.5 | 15.5 | 10.6 | 39.8 | **3.02×** |
| Q4b32 decode 1×1024×4096 (GMAC/s) | 18.1 | 18.8 | 16.2 | 16.0 | 12.4 | 31.2 | **1.73×** |
| Q7b32 decode 1×1024×4096 (GMAC/s) | 19.9 | 32.1 | 8.9 | 8.8 | 18.7 | 32.6 | **1.64×** |
| Softmax 65,536 f32 (ns/val) | — | 4.51 | 1.70 | 1.71 | 1.56 | 0.74 | **6.05×** |
| RMSNorm 64×1024 (ns/val) | 0.31 | 0.32 | 0.32 | 0.32 | 0.32 | 0.32 | **0.99×** |
| Quantize Q7b32 64×1024 (ns/val) | 0.43 | 0.44 | 0.46 | 0.46 | 0.26 | 0.21 | **2.05×** |

## Recorded Releases

| Version | Commit | Date | Raw JSON |
| --- | --- | --- | --- |
| `v0.1.0` | `2ce7d68` | 2026-10-19 | [v0.1.0.json](results/v0.1.0.json) |
| `v0.1.2` | `7dda3bf` | 2026-10-21 | [v0.1.2.json](results/v0.1.2.json) |
| `v0.1.3` | `4f7ccf7` | 2026-10-28 | [v0.1.3.json](results/v0.1.3.json) |
| `v0.1.4` | `ab27611` | 2026-10-28 | [v0.1.4.json](results/v0.1.4.json) |
| `v0.1.5` | `33b1c20` | 2026-11-12 | [v0.1.5.json](results/v0.1.5.json) |
| `v0.1.7` | `e7b1d6f` | 2026-12-07 | [v0.1.7.json](results/v0.1.7.json) |

## Running & Updating Benchmarks

Record a new release against the current working tree (automatically writes `benchmarks/results/v<version>.json`, regenerates all SVG charts, and refreshes this page):

```sh
just bench
```

Backfill or re-measure any historical git tag or commit on your hardware:

```sh
node benchmarks/run.mjs --rev v0.1.5
```

Re-render charts and tables from existing JSON snapshots without re-running benchmarks:

```sh
just bench-chart
```

For the detailed wave-by-wave engineering breakdown of kernel, SME2, media, and block optimizations, see [docs/benchmarks.md](../docs/benchmarks.md).
