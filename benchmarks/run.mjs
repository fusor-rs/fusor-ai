#!/usr/bin/env node
// Runs the reproducible fusor-ai benchmark suite across Native (1T, 8T),
// WebAssembly Relaxed SIMD, and WebAssembly SIMD128, writes a canonical JSON
// snapshot under `benchmarks/results/<version>.json`, and regenerates charts.
//
// Usage:
//   node benchmarks/run.mjs                          # measure working tree
//   node benchmarks/run.mjs --rev v0.1.5             # measure historical git tag
//   node benchmarks/run.mjs --rev v0.1.5 --no-render # skip chart regeneration

import { execFileSync } from "node:child_process";
import { cpSync, existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import os from "node:os";
import { dirname, join, resolve } from "node:path";
import { performance } from "node:perf_hooks";
import { fileURLToPath } from "node:url";

const HERE = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = resolve(HERE, "..");
const SUITE_SRC = join(HERE, "suite");
const RESULTS_DIR = join(HERE, "results");
const SHARED_TARGET_DIR = "/tmp/fusor-ai-bench-target";

const TARGET_SAMPLE_MS = 120;
const SAMPLES = 7;

const CASES = [
  { id: "matmul_f32_prefill", label: "F32 prefill (64×1024×1024)", group: "prefill", kind: "throughput", workUnits: 64 * 1024 * 1024, unit: "GMAC/s" },
  { id: "matmul_q7_prefill", label: "Q7b32 prefill (64×1024×1024)", group: "prefill", kind: "throughput", workUnits: 64 * 1024 * 1024, unit: "GMAC/s" },
  { id: "matmul_q4_prefill", label: "Q4b32 prefill (64×1024×1024)", group: "prefill", kind: "throughput", workUnits: 64 * 1024 * 1024, unit: "GMAC/s" },
  { id: "matmul_t2_prefill", label: "T2b128 prefill (64×1024×1024)", group: "prefill", kind: "throughput", workUnits: 64 * 1024 * 1024, unit: "GMAC/s" },
  { id: "matmul_q7_decode", label: "Q7b32 decode (1×1024×4096)", group: "decode", kind: "throughput", workUnits: 1024 * 4096, unit: "GMAC/s" },
  { id: "matmul_q4_decode", label: "Q4b32 decode (1×1024×4096)", group: "decode", kind: "throughput", workUnits: 1024 * 4096, unit: "GMAC/s" },
  { id: "matmul_t2_decode", label: "T2b128 decode (1×1024×4096)", group: "decode", kind: "throughput", workUnits: 1024 * 4096, unit: "GMAC/s" },
  { id: "softmax_64k", label: "Softmax (65,536 f32)", group: "ops", kind: "latency", workUnits: 65_536, unit: "ns/val" },
  { id: "rms_norm_1024", label: "RMSNorm (64×1024 f32)", group: "ops", kind: "latency", workUnits: 64 * 1024, unit: "ns/val" },
  { id: "quantize_q7_64x1024", label: "Quantize Q7b32 (64×1024)", group: "ops", kind: "latency", workUnits: 64 * 1024, unit: "ns/val" },
];

function parseArgs(argv) {
  const opts = { rev: null, label: null, out: null, render: true };
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === "--rev") opts.rev = argv[++i];
    else if (arg === "--label") opts.label = argv[++i];
    else if (arg === "--out") opts.out = argv[++i];
    else if (arg === "--no-render") opts.render = false;
    else throw new Error(`unknown option: ${arg}`);
  }
  return opts;
}

function git(args, cwd = REPO_ROOT) {
  return execFileSync("git", args, {
    cwd,
    encoding: "utf8",
    env: { ...process.env, GIT_CONFIG_GLOBAL: "/dev/null" },
  }).trim();
}

function extractRevision(rev, destDir) {
  rmSync(destDir, { recursive: true, force: true });
  mkdirSync(destDir, { recursive: true });
  const archive = execFileSync("git", ["archive", "--format=tar", rev], {
    cwd: REPO_ROOT,
    maxBuffer: 128 * 1024 * 1024,
    env: { ...process.env, GIT_CONFIG_GLOBAL: "/dev/null" },
  });
  execFileSync("tar", ["-x", "-C", destDir], { input: archive });
}

function readWorkspaceVersion(rootDir) {
  const toml = readFileSync(join(rootDir, "Cargo.toml"), "utf8");
  const match = toml.match(/\[workspace\.package\][\s\S]*?^\s*version\s*=\s*"([^"]+)"/m);
  if (!match) throw new Error(`could not read workspace version from ${rootDir}/Cargo.toml`);
  return `v${match[1]}`;
}

function detectCompatFeature(rootDir) {
  const matmulSrc = readFileSync(join(rootDir, "crates/kernels/src/matmul.rs"), "utf8");
  const pubMatmul = matmulSrc.match(/pub fn matmul\([\s\S]*?\{/)?.[0] ?? "";
  if (pubMatmul.includes("rows: usize")) return "compat-v010";
  if (pubMatmul.includes("FnMut(usize, usize, f32)")) return "compat-v012";
  return null;
}

function stageSuiteCrate(sourceRoot, stageDir) {
  rmSync(stageDir, { recursive: true, force: true });
  mkdirSync(stageDir, { recursive: true });
  cpSync(join(SUITE_SRC, "src"), join(stageDir, "src"), { recursive: true });
  const cargoToml = readFileSync(join(SUITE_SRC, "Cargo.toml"), "utf8")
    .replace("../../crates/kernels", join(sourceRoot, "crates/kernels"))
    .replace("../../crates/team", join(sourceRoot, "crates/team"));
  writeFileSync(join(stageDir, "Cargo.toml"), cargoToml);
  if (existsSync(join(SUITE_SRC, "Cargo.lock"))) {
    cpSync(join(SUITE_SRC, "Cargo.lock"), join(stageDir, "Cargo.lock"));
  }
}

function cargoBuild(manifestPath, extraArgs, extraEnv = {}) {
  execFileSync("cargo", ["+1.99.0", "build", "--release", "--offline", "--manifest-path", manifestPath, ...extraArgs], {
    cwd: REPO_ROOT,
    stdio: "inherit",
    env: {
      ...process.env,
      CARGO_INCREMENTAL: "0",
      ...extraEnv,
    },
  });
}

function runNative(binaryPath, threads) {
  const stdout = execFileSync(binaryPath, [], {
    encoding: "utf8",
    env: { ...process.env, RAYON_NUM_THREADS: String(threads) },
  });
  return JSON.parse(stdout).results;
}

async function runWasm(wasmPath) {
  const bytes = readFileSync(wasmPath);
  const { instance } = await WebAssembly.instantiate(bytes);
  const { prepare_case: prepareCase, run_case: runCase } = instance.exports;
  const results = {};

  for (let index = 0; index < CASES.length; index++) {
    const spec = CASES[index];
    if (prepareCase(index) === 0) continue;
    runCase(index, 2);

    let iters = 1;
    for (;;) {
      const t0 = performance.now();
      runCase(index, iters);
      const elapsedMs = performance.now() - t0;
      if (elapsedMs >= TARGET_SAMPLE_MS || iters >= 65_536) break;
      const scale = Math.max(2, Math.min(16, Math.ceil(TARGET_SAMPLE_MS / Math.max(0.05, elapsedMs))));
      iters = Math.min(65_536, iters * scale);
    }

    const perIterS = [];
    for (let sample = 0; sample < SAMPLES; sample++) {
      const t0 = performance.now();
      runCase(index, iters);
      perIterS.push((performance.now() - t0) / 1000 / iters);
    }
    perIterS.sort((a, b) => a - b);

    const medianS = perIterS[Math.floor(SAMPLES / 2)];
    const minS = perIterS[0];
    const maxS = perIterS[SAMPLES - 1];
    const value = spec.kind === "throughput"
      ? spec.workUnits / medianS / 1e9
      : (medianS * 1e9) / spec.workUnits;
    const best = spec.kind === "throughput"
      ? spec.workUnits / minS / 1e9
      : (minS * 1e9) / spec.workUnits;
    const spreadPct = ((maxS - minS) / medianS) * 100;

    results[spec.id] = {
      value: +value.toFixed(3),
      best: +best.toFixed(3),
      median_ms: +(medianS * 1000).toFixed(4),
      spread_pct: +spreadPct.toFixed(2),
      iters,
      unit: spec.unit,
    };
  }
  return results;
}

function collectHostInfo() {
  let cpu = os.cpus()[0]?.model ?? "unknown";
  try {
    cpu = execFileSync("sysctl", ["-n", "machdep.cpu.brand_string"], { encoding: "utf8" }).trim();
  } catch {
    // Non-macOS fallback already set from os.cpus().
  }
  const rustc = execFileSync("rustc", ["+1.99.0", "--version"], { encoding: "utf8" }).trim();
  return {
    cpu,
    cores: os.cpus().length,
    ram_gb: Math.round(os.totalmem() / 1024 ** 3),
    os: `${process.platform}-${process.arch}`,
    rustc,
    node: process.version,
    v8: process.versions.v8,
  };
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  const safeId = (opts.label ?? opts.rev ?? "working-tree").replace(/[^a-zA-Z0-9._-]/g, "_");
  const extractDir = opts.rev ? `/tmp/fusor-ai-bench-src-${safeId}` : null;
  const stageDir = `/tmp/fusor-ai-bench-crate-${safeId}`;
  const sourceRoot = extractDir ?? REPO_ROOT;

  if (extractDir) {
    extractRevision(opts.rev, extractDir);
  }

  try {
    const revSpec = opts.rev ?? "HEAD";
    const version = opts.label ?? readWorkspaceVersion(sourceRoot);
    const commit = git(["rev-parse", "--short", revSpec]);
    const date = git(["show", "-s", "--format=%cs", revSpec]);
    const compat = detectCompatFeature(sourceRoot);
    const featureArgs = compat ? ["--features", `threads,${compat}`] : ["--features", "threads"];
    const wasmFeatureArgs = compat ? ["--features", compat] : [];

    console.log(`\n=== Benchmarking ${version} (${commit}, ${date})${compat ? ` [${compat}]` : ""} ===`);
    stageSuiteCrate(sourceRoot, stageDir);
    const manifestPath = join(stageDir, "Cargo.toml");

    const nativeTarget = join(SHARED_TARGET_DIR, "native");
    cargoBuild(manifestPath, ["--bin", "fusor-bench", "--target-dir", nativeTarget, ...featureArgs]);
    const nativeBin = join(nativeTarget, "release", "fusor-bench");

    console.log("  -> Native 1T");
    const native1t = runNative(nativeBin, 1);
    console.log("  -> Native 8T");
    const native8t = runNative(nativeBin, 8);

    const simdTarget = join(SHARED_TARGET_DIR, "wasm-simd128");
    cargoBuild(
      manifestPath,
      ["--lib", "--target", "wasm32-unknown-unknown", "--target-dir", simdTarget, ...wasmFeatureArgs],
      { RUSTFLAGS: "-C target-feature=+simd128" },
    );
    console.log("  -> WASM SIMD128 (V8)");
    const wasmSimd128 = await runWasm(join(simdTarget, "wasm32-unknown-unknown", "release", "fusor_ai_bench.wasm"));

    const relaxedTarget = join(SHARED_TARGET_DIR, "wasm-relaxed");
    cargoBuild(
      manifestPath,
      ["--lib", "--target", "wasm32-unknown-unknown", "--target-dir", relaxedTarget, ...wasmFeatureArgs],
      { RUSTFLAGS: "-C target-feature=+simd128,+relaxed-simd" },
    );
    console.log("  -> WASM Relaxed SIMD (V8)");
    const wasmRelaxed = await runWasm(join(relaxedTarget, "wasm32-unknown-unknown", "release", "fusor_ai_bench.wasm"));

    const snapshot = {
      schema: 1,
      version,
      commit,
      date,
      measured_at: new Date().toISOString(),
      host: collectHostInfo(),
      cases: Object.fromEntries(
        CASES.map(({ id, label, group, kind, workUnits, unit }) => [id, { label, group, kind, work_units: workUnits, unit }]),
      ),
      targets: {
        native_1t: native1t,
        native_8t: native8t,
        wasm_relaxed: wasmRelaxed,
        wasm_simd128: wasmSimd128,
      },
    };

    mkdirSync(RESULTS_DIR, { recursive: true });
    const outPath = opts.out ? resolve(opts.out) : join(RESULTS_DIR, `${version}.json`);
    writeFileSync(outPath, `${JSON.stringify(snapshot, null, 2)}\n`);
    console.log(`  -> Wrote ${outPath}`);

    if (opts.render) {
      execFileSync("node", [join(HERE, "render-charts.mjs")], { cwd: REPO_ROOT, stdio: "inherit" });
    }
  } finally {
    rmSync(stageDir, { recursive: true, force: true });
    if (extractDir) rmSync(extractDir, { recursive: true, force: true });
  }
}

await main();
