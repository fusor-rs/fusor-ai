#!/usr/bin/env node
// Generates light & dark vector line charts (`benchmarks/charts/*.svg`) and
// `benchmarks/README.md` from the versioned JSON snapshots in `benchmarks/results/`.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const HERE = dirname(fileURLToPath(import.meta.url));
const RESULTS_DIR = join(HERE, "results");
const CHARTS_DIR = join(HERE, "charts");

const THEMES = {
  light: {
    canvas: "#FAF9F6",
    card: "#FFFFFF",
    border: "#E6E3DC",
    grid: "#EFECE6",
    axis: "#D4CFC5",
    ink: "#272A2C",
    muted: "#62676C",
    faint: "#8E9398",
    badgeBg: "#FDEEEB",
    badgeFg: "#A83228",
    brandUpper: "#DF5036",
    brandBolt: "#A83228",
    series: {
      t2: "#DF5036",
      q4: "#0D9488",
      q7: "#4338CA",
      f32: "#D97706",
      native: "#DF5036",
      relaxed: "#0D9488",
      simd128: "#4338CA",
      t2Simd: "#7C3AED",
    },
  },
  dark: {
    canvas: "#141618",
    card: "#1B1E21",
    border: "#2B3036",
    grid: "#25292E",
    axis: "#393F46",
    ink: "#FAF9F6",
    muted: "#A7AEB6",
    faint: "#747B83",
    badgeBg: "#3A1E1B",
    badgeFg: "#FF8973",
    brandUpper: "#DF5036",
    brandBolt: "#A83228",
    series: {
      t2: "#FF6B52",
      q4: "#2DD4BF",
      q7: "#818CF8",
      f32: "#FBBF24",
      native: "#FF6B52",
      relaxed: "#2DD4BF",
      simd128: "#818CF8",
      t2Simd: "#C084FC",
    },
  },
};

function compareSemver(a, b) {
  const parse = (ver) =>
    ver.replace(/^v/, "").split(/[.-]/).map((part) => (/^\d+$/.test(part) ? Number(part) : part));
  const pa = parse(a);
  const pb = parse(b);
  for (let i = 0; i < Math.max(pa.length, pb.length); i++) {
    const va = pa[i] ?? 0;
    const vb = pb[i] ?? 0;
    if (va !== vb) return va < vb ? -1 : 1;
  }
  return 0;
}

function loadSnapshots() {
  const files = readdirSync(RESULTS_DIR)
    .filter((name) => name.endsWith(".json"))
    .sort((a, b) => compareSemver(a.replace(/\.json$/, ""), b.replace(/\.json$/, "")));
  if (files.length === 0) throw new Error(`no benchmark JSON files found in ${RESULTS_DIR}`);
  return files.map((file) => JSON.parse(readFileSync(join(RESULTS_DIR, file), "utf8")));
}

function escapeXml(text) {
  return String(text)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function niceCeiling(maxVal) {
  if (maxVal <= 0) return 1;
  const rough = maxVal * 1.14;
  const mag = 10 ** Math.floor(Math.log10(rough));
  const norm = rough / mag;
  const step = norm <= 1.2 ? 1.2 : norm <= 1.6 ? 1.6 : norm <= 2 ? 2 : norm <= 2.4 ? 2.4 : norm <= 3.2 ? 3.2 : norm <= 4 ? 4 : norm <= 4.8 ? 4.8 : norm <= 6 ? 6 : norm <= 8 ? 8 : 10;
  return step * mag;
}

function formatNumber(value, unit) {
  if (value == null) return "—";
  if (unit === "ns/val") return value >= 10 ? value.toFixed(1) : value.toFixed(2);
  if (value >= 1000) return `${Math.round(value).toLocaleString("en-US")}`;
  if (value >= 100) return value.toFixed(0);
  return value.toFixed(1);
}

function formatTick(value, unit) {
  if (unit === "ns/val") return value === 0 ? "0" : value < 1 ? value.toFixed(2) : value < 10 ? value.toFixed(1) : value.toFixed(0);
  return value >= 1000 ? `${(value / 1000).toFixed(value % 1000 === 0 ? 0 : 1)}k` : `${Math.round(value)}`;
}

function drawMarker(shape, cx, cy, color, bg) {
  const stroke = `stroke="${bg}" stroke-width="2"`;
  if (shape === "diamond") {
    return `<polygon points="${cx},${cy - 5} ${cx + 5},${cy} ${cx},${cy + 5} ${cx - 5},${cy}" fill="${color}" ${stroke}/>`;
  }
  if (shape === "square") {
    return `<rect x="${cx - 3.8}" y="${cy - 3.8}" width="7.6" height="7.6" rx="1.4" fill="${color}" ${stroke}/>`;
  }
  if (shape === "triangle") {
    return `<polygon points="${cx},${cy - 5} ${cx + 4.8},${cy + 4} ${cx - 4.8},${cy + 4}" fill="${color}" ${stroke}/>`;
  }
  return `<circle cx="${cx}" cy="${cy}" r="4.2" fill="${color}" ${stroke}/>`;
}

function resolveLabelPositions(entries, minY, maxY, minGap = 15) {
  const sorted = [...entries].sort((a, b) => a.y - b.y);
  for (let i = 1; i < sorted.length; i++) {
    if (sorted[i].y - sorted[i - 1].y < minGap) {
      sorted[i].y = sorted[i - 1].y + minGap;
    }
  }
  if (sorted.length > 0 && sorted[sorted.length - 1].y > maxY) {
    sorted[sorted.length - 1].y = maxY;
    for (let i = sorted.length - 2; i >= 0; i--) {
      if (sorted[i + 1].y - sorted[i].y < minGap) {
        sorted[i].y = sorted[i + 1].y - minGap;
      }
    }
  }
  for (const item of sorted) {
    item.y = Math.max(minY, Math.min(maxY, item.y));
  }
  return sorted;
}

function renderPanel({ x, y, width, height, title, subtitle, unit, higherIsBetter, versions, series, badgeSeriesIndex = 0, theme, panelIndex }) {
  const pad = { top: 56, right: 112, bottom: 38, left: 52 };
  const plotX = x + pad.left;
  const plotY = y + pad.top;
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const allValues = series.flatMap((s) => s.points.map((p) => p.value).filter((v) => v != null));
  const maxVal = niceCeiling(Math.max(...allValues, 0.1));
  const ticks = 4;

  const xOf = (idx) => (versions.length <= 1 ? plotX + plotW / 2 : plotX + (idx / (versions.length - 1)) * plotW);
  const yOf = (val) => plotY + plotH - (val / maxVal) * plotH;

  let badgeSvg = "";
  const primary = series[badgeSeriesIndex] ?? series[0];
  const validPrimary = primary.points.filter((p) => p.value != null);
  if (validPrimary.length >= 2) {
    const first = validPrimary[0];
    const last = validPrimary[validPrimary.length - 1];
    const ratio = higherIsBetter ? last.value / first.value : first.value / last.value;
    if (Number.isFinite(ratio) && ratio >= 1.05) {
      const badgeText = `${primary.shortLabel} ${ratio.toFixed(1)}× vs ${first.version}`;
      const badgeW = badgeText.length * 6.5 + 18;
      const badgeX = x + width - 16 - badgeW;
      const badgeY = y + 16;
      badgeSvg = [
        `<rect x="${badgeX.toFixed(1)}" y="${badgeY}" width="${badgeW.toFixed(1)}" height="22" rx="11" fill="${theme.badgeBg}"/>`,
        `<text x="${(badgeX + badgeW / 2).toFixed(1)}" y="${badgeY + 14.5}" text-anchor="middle" font-size="11" font-weight="600" fill="${theme.badgeFg}">${escapeXml(badgeText)}</text>`,
      ].join("");
    }
  }

  const gridLines = [];
  for (let i = 0; i <= ticks; i++) {
    const val = (maxVal * i) / ticks;
    const py = yOf(val);
    gridLines.push(
      `<line x1="${plotX}" y1="${py.toFixed(1)}" x2="${plotX + plotW}" y2="${py.toFixed(1)}" stroke="${i === 0 ? theme.axis : theme.grid}" stroke-width="1"/>`,
      `<text x="${plotX - 8}" y="${(py + 3.5).toFixed(1)}" text-anchor="end" font-size="11" fill="${theme.faint}" class="mono">${escapeXml(formatTick(val, unit))}</text>`,
    );
  }

  const xLabels = versions.map((ver, idx) => {
    const px = xOf(idx);
    const isLatest = idx === versions.length - 1;
    return [
      `<line x1="${px.toFixed(1)}" y1="${plotY + plotH}" x2="${px.toFixed(1)}" y2="${plotY + plotH + 4}" stroke="${theme.axis}" stroke-width="1"/>`,
      `<text x="${px.toFixed(1)}" y="${plotY + plotH + 19}" text-anchor="middle" font-size="11" font-weight="${isLatest ? "700" : "500"}" fill="${isLatest ? theme.ink : theme.muted}" class="mono">${escapeXml(ver)}</text>`,
    ].join("");
  });

  const gradId = `area-grad-${panelIndex}`;
  const defs = [];
  const linesSvg = [];
  const markersSvg = [];
  const labelRequests = [];

  series.forEach((s, seriesIdx) => {
    const defined = s.points
      .map((p, idx) => (p.value == null ? null : { x: xOf(idx), y: yOf(p.value), value: p.value }))
      .filter(Boolean);
    if (defined.length === 0) return;

    if (seriesIdx === 0 && defined.length >= 2) {
      defs.push(
        `<linearGradient id="${gradId}" x1="0" y1="0" x2="0" y2="1">` +
          `<stop offset="0%" stop-color="${s.color}" stop-opacity="0.16"/>` +
          `<stop offset="100%" stop-color="${s.color}" stop-opacity="0.01"/>` +
          `</linearGradient>`,
      );
      const first = defined[0];
      const last = defined[defined.length - 1];
      const areaPath =
        `M ${first.x.toFixed(1)} ${(plotY + plotH).toFixed(1)} ` +
        defined.map((pt) => `L ${pt.x.toFixed(1)} ${pt.y.toFixed(1)}`).join(" ") +
        ` L ${last.x.toFixed(1)} ${(plotY + plotH).toFixed(1)} Z`;
      linesSvg.push(`<path d="${areaPath}" fill="url(#${gradId})"/>`);
    }

    const dash = s.dashed ? ' stroke-dasharray="5 4"' : "";
    const linePath = defined.map((pt, i) => `${i === 0 ? "M" : "L"} ${pt.x.toFixed(1)} ${pt.y.toFixed(1)}`).join(" ");
    linesSvg.push(
      `<path d="${linePath}" fill="none" stroke="${s.color}" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"${dash}/>`,
    );

    for (const pt of defined) {
      markersSvg.push(drawMarker(s.shape, +pt.x.toFixed(1), +pt.y.toFixed(1), s.color, theme.card));
    }

    const last = defined[defined.length - 1];
    labelRequests.push({
      rawY: last.y,
      y: last.y,
      x: last.x,
      color: s.color,
      text: `${s.shortLabel} ${formatNumber(last.value, unit)}`,
    });
  });

  const placedLabels = resolveLabelPositions(labelRequests, plotY + 8, plotY + plotH - 4, 15);
  const labelsSvg = placedLabels.map((lbl) => {
    const lx = plotX + plotW + 10;
    const leader = Math.abs(lbl.y - lbl.rawY) > 3
      ? `<line x1="${(lbl.x + 5).toFixed(1)}" y1="${lbl.rawY.toFixed(1)}" x2="${(lx - 3).toFixed(1)}" y2="${lbl.y.toFixed(1)}" stroke="${lbl.color}" stroke-opacity="0.45" stroke-width="1"/>`
      : "";
    return (
      leader +
      `<text x="${lx.toFixed(1)}" y="${(lbl.y + 3.8).toFixed(1)}" font-size="11" font-weight="600" fill="${lbl.color}" class="mono">${escapeXml(lbl.text)}</text>`
    );
  });

  return {
    defs: defs.join(""),
    body: [
      `<rect x="${x}" y="${y}" width="${width}" height="${height}" rx="12" fill="${theme.card}" stroke="${theme.border}" stroke-width="1"/>`,
      `<text x="${x + 18}" y="${y + 27}" font-size="14" font-weight="700" fill="${theme.ink}">${escapeXml(title)}</text>`,
      `<text x="${x + 18}" y="${y + 44}" font-size="11.5" fill="${theme.muted}">${escapeXml(subtitle)}</text>`,
      badgeSvg,
      ...gridLines,
      ...xLabels,
      ...linesSvg,
      ...markersSvg,
      ...labelsSvg,
    ].join("\n  "),
  };
}

function renderBrandMark(x, y, size, theme) {
  // Exact fusor-ai mark geometry from assets/brand/fusor-ai.svg (640x640 viewBox).
  const scale = size / 640;
  return `<g transform="translate(${x},${y}) scale(${scale.toFixed(6)})">
    <g transform="translate(50 603) scale(.1 -.1)">
      <path fill="${theme.brandUpper}" d="M1760 5583 c-735 -77 -1345 -606 -1497 -1297 l-27 -121 -2 -740 c-3 -622 -1 -734 10 -705 207 549 729 977 1361 1117 l120 27 1000 6 c1114 6 1031 1 1175 76 117 61 176 124 360 383 25 35 106 147 181 250 358 491 709 976 723 999 7 11 -3295 17 -3404 5z"/>
    </g>
    <path fill="${theme.brandBolt}" d="M506 281L215 282.5C149.3 291.7 96.1 331.1 79.1 383C73.6 399.9 73 407 73 453.3H283L180 596L540 380H434Z"/>
  </g>`;
}

function renderChartSvg({ width, height, title, subtitle, legend, panels, footer, theme }) {
  const panelOutputs = panels.map((panel, index) => renderPanel({ ...panel, theme, panelIndex: index }));
  const defs = panelOutputs.map((p) => p.defs).filter(Boolean).join("\n    ");

  let legendX = 28;
  const legendY = 82;
  const legendItems = legend.map((item) => {
    const startX = legendX;
    const itemWidth = item.label.length * 7.1 + 36;
    legendX += itemWidth;
    const dash = item.dashed ? ' stroke-dasharray="4 3"' : "";
    return [
      `<line x1="${startX}" y1="${legendY}" x2="${startX + 18}" y2="${legendY}" stroke="${item.color}" stroke-width="2.6" stroke-linecap="round"${dash}/>`,
      drawMarker(item.shape, startX + 9, legendY, item.color, theme.canvas),
      `<text x="${startX + 25}" y="${legendY + 4}" font-size="12" font-weight="600" fill="${theme.ink}">${escapeXml(item.label)}</text>`,
    ].join("");
  });

  return `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}" role="img" aria-label="${escapeXml(title)}">
  <defs>
    ${defs}
  </defs>
  <style>
    text { font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }
    .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; font-variant-numeric: tabular-nums; }
  </style>
  <rect width="${width}" height="${height}" rx="14" fill="${theme.canvas}"/>
  ${renderBrandMark(22, 18, 34, theme)}
  <text x="58" y="37" font-size="19" font-weight="750" fill="${theme.ink}">${escapeXml(title)}</text>
  <text x="58" y="56" font-size="12.5" fill="${theme.muted}">${escapeXml(subtitle)}</text>
  ${legendItems.join("\n  ")}
  ${panelOutputs.map((p) => p.body).join("\n  ")}
  <text x="28" y="${height - 16}" font-size="11" fill="${theme.faint}" class="mono">${escapeXml(footer)}</text>
  <text x="${width - 28}" y="${height - 16}" text-anchor="end" font-size="11" fill="${theme.faint}">fusor-ai benchmarks · generated from benchmarks/results/*.json</text>
</svg>
`;
}

function pointsFor(snapshots, targetKey, caseId) {
  return snapshots.map((snap) => ({
    version: snap.version,
    value: snap.targets?.[targetKey]?.[caseId]?.value ?? null,
  }));
}

function buildPrefillCharts(snapshots, theme) {
  const versions = snapshots.map((s) => s.version);
  const latest = snapshots[snapshots.length - 1];
  const s = theme.series;
  const makeSeries = (targetKey) => [
    { shortLabel: "T2", color: s.t2, shape: "circle", points: pointsFor(snapshots, targetKey, "matmul_t2_prefill") },
    { shortLabel: "Q4", color: s.q4, shape: "diamond", points: pointsFor(snapshots, targetKey, "matmul_q4_prefill") },
    { shortLabel: "Q7", color: s.q7, shape: "square", points: pointsFor(snapshots, targetKey, "matmul_q7_prefill") },
    { shortLabel: "F32", color: s.f32, shape: "triangle", points: pointsFor(snapshots, targetKey, "matmul_f32_prefill") },
  ];

  const cardW = 564;
  const cardH = 300;
  const gap = 16;
  const startY = 104;
  return renderChartSvg({
    width: 1200,
    height: 752,
    title: "fusor-ai · Prefill Matmul Throughput by Version",
    subtitle: `64×1024×1024 matrix multiply (GMAC/s · higher is better) · ${latest.host.cpu} · ${latest.host.rustc.split(" ").slice(0, 2).join(" ")} · V8 ${latest.host.v8.split("-")[0]}`,
    legend: [
      { label: "T2b128 (ternary)", color: s.t2, shape: "circle" },
      { label: "Q4b32 (4-bit)", color: s.q4, shape: "diamond" },
      { label: "Q7b32 (7-bit)", color: s.q7, shape: "square" },
      { label: "F32 (float32)", color: s.f32, shape: "triangle" },
    ],
    panels: [
      {
        x: 28,
        y: startY,
        width: cardW,
        height: cardH,
        title: "Native aarch64 · 1 Thread",
        subtitle: "NEON (v0.1.0–v0.1.5) → ARMv9 SME2 fmopa/smopa (v0.1.7) · GMAC/s ↑",
        unit: "GMAC/s",
        higherIsBetter: true,
        versions,
        series: makeSeries("native_1t"),
      },
      {
        x: 28 + cardW + gap,
        y: startY,
        width: cardW,
        height: cardH,
        title: "Native aarch64 · 8 Threads",
        subtitle: "SPMD Team column split · GMAC/s ↑",
        unit: "GMAC/s",
        higherIsBetter: true,
        versions,
        series: makeSeries("native_8t"),
      },
      {
        x: 28,
        y: startY + cardH + gap,
        width: cardW,
        height: cardH,
        title: "WebAssembly Relaxed SIMD · 1 Core",
        subtitle: "+simd128,+relaxed-simd in Node V8 · GMAC/s ↑",
        unit: "GMAC/s",
        higherIsBetter: true,
        versions,
        series: makeSeries("wasm_relaxed"),
      },
      {
        x: 28 + cardW + gap,
        y: startY + cardH + gap,
        width: cardW,
        height: cardH,
        title: "WebAssembly SIMD128 · 1 Core",
        subtitle: "+simd128 (portable non-relaxed) in Node V8 · GMAC/s ↑",
        unit: "GMAC/s",
        higherIsBetter: true,
        versions,
        series: makeSeries("wasm_simd128"),
      },
    ],
    footer: `Host: ${latest.host.cpu} (${latest.host.cores} cores, ${latest.host.ram_gb} GB) · Measured: ${latest.date} (${latest.version} @ ${latest.commit}) · Median of 7 runs`,
    theme,
  });
}

function buildDecodeAndOpsCharts(snapshots, theme) {
  const versions = snapshots.map((s) => s.version);
  const latest = snapshots[snapshots.length - 1];
  const s = theme.series;

  const cardW = 564;
  const cardH = 300;
  const gap = 16;
  const startY = 104;

  return renderChartSvg({
    width: 1200,
    height: 752,
    title: "fusor-ai · Single-Row Decode & Core Ops by Version",
    subtitle: `Decode 1×1024×4096 (GMAC/s ↑) · Softmax 64K & Q7 Quantization (ns/val ↓) · ${latest.host.cpu}`,
    legend: [
      { label: "T2b128 / Native 1T", color: s.t2, shape: "circle" },
      { label: "Q4b32 / WASM Relaxed", color: s.q4, shape: "diamond" },
      { label: "Q7b32 / WASM SIMD128", color: s.q7, shape: "square" },
      { label: "T2 SIMD128 (dashed)", color: s.t2Simd, shape: "triangle", dashed: true },
    ],
    panels: [
      {
        x: 28,
        y: startY,
        width: cardW,
        height: cardH,
        title: "LM Decode · Native aarch64 (1 Thread)",
        subtitle: "1×1024×4096 autoregressive decode · GMAC/s ↑",
        unit: "GMAC/s",
        higherIsBetter: true,
        versions,
        series: [
          { shortLabel: "T2", color: s.t2, shape: "circle", points: pointsFor(snapshots, "native_1t", "matmul_t2_decode") },
          { shortLabel: "Q4", color: s.q4, shape: "diamond", points: pointsFor(snapshots, "native_1t", "matmul_q4_decode") },
          { shortLabel: "Q7", color: s.q7, shape: "square", points: pointsFor(snapshots, "native_1t", "matmul_q7_decode") },
        ],
      },
      {
        x: 28 + cardW + gap,
        y: startY,
        width: cardW,
        height: cardH,
        title: "LM Decode · WebAssembly (1 Core, V8)",
        subtitle: "1×1024×4096 Relaxed SIMD & SIMD128 · GMAC/s ↑",
        unit: "GMAC/s",
        higherIsBetter: true,
        versions,
        series: [
          { shortLabel: "T2 rel", color: s.t2, shape: "circle", points: pointsFor(snapshots, "wasm_relaxed", "matmul_t2_decode") },
          { shortLabel: "Q4 rel", color: s.q4, shape: "diamond", points: pointsFor(snapshots, "wasm_relaxed", "matmul_q4_decode") },
          { shortLabel: "Q7 rel", color: s.q7, shape: "square", points: pointsFor(snapshots, "wasm_relaxed", "matmul_q7_decode") },
          { shortLabel: "T2 s128", color: s.t2Simd, shape: "triangle", dashed: true, points: pointsFor(snapshots, "wasm_simd128", "matmul_t2_decode") },
        ],
      },
      {
        x: 28,
        y: startY + cardH + gap,
        width: cardW,
        height: cardH,
        title: "Softmax (65,536 f32)",
        subtitle: "Per-element latency · ns/val ↓ (lower is better)",
        unit: "ns/val",
        higherIsBetter: false,
        badgeSeriesIndex: 1,
        versions,
        series: [
          { shortLabel: "Native", color: s.native, shape: "circle", points: pointsFor(snapshots, "native_1t", "softmax_64k") },
          { shortLabel: "Relaxed", color: s.relaxed, shape: "diamond", points: pointsFor(snapshots, "wasm_relaxed", "softmax_64k") },
          { shortLabel: "SIMD128", color: s.simd128, shape: "square", points: pointsFor(snapshots, "wasm_simd128", "softmax_64k") },
        ],
      },
      {
        x: 28 + cardW + gap,
        y: startY + cardH + gap,
        width: cardW,
        height: cardH,
        title: "Dynamic Activation Quantization (Q7b32)",
        subtitle: "64×1024 f32 → int8 · ns/val ↓ (lower is better)",
        unit: "ns/val",
        higherIsBetter: false,
        badgeSeriesIndex: 1,
        versions,
        series: [
          { shortLabel: "Native", color: s.native, shape: "circle", points: pointsFor(snapshots, "native_1t", "quantize_q7_64x1024") },
          { shortLabel: "Relaxed", color: s.relaxed, shape: "diamond", points: pointsFor(snapshots, "wasm_relaxed", "quantize_q7_64x1024") },
          { shortLabel: "SIMD128", color: s.simd128, shape: "square", points: pointsFor(snapshots, "wasm_simd128", "quantize_q7_64x1024") },
        ],
      },
    ],
    footer: `Host: ${latest.host.cpu} (${latest.host.cores} cores, ${latest.host.ram_gb} GB) · Measured: ${latest.date} (${latest.version} @ ${latest.commit}) · Median of 7 runs`,
    theme,
  });
}

function formatTableRow(snapshots, targetKey, caseId, label, unit, higherIsBetter) {
  const vals = snapshots.map((snap) => snap.targets?.[targetKey]?.[caseId]?.value ?? null);
  const firstIdx = vals.findIndex((v) => v != null);
  const lastVal = vals[vals.length - 1];
  let speedup = "—";
  if (firstIdx >= 0 && lastVal != null && firstIdx < vals.length - 1) {
    const ratio = higherIsBetter ? lastVal / vals[firstIdx] : vals[firstIdx] / lastVal;
    speedup = `**${ratio.toFixed(2)}×**`;
  }
  const cells = vals.map((v) => (v == null ? "—" : formatNumber(v, unit)));
  return `| ${label} | ${cells.join(" | ")} | ${speedup} |`;
}

function buildReadme(snapshots) {
  const latest = snapshots[snapshots.length - 1];
  const verHeaders = snapshots.map((s) => `\`${s.version}\``).join(" | ");
  const verAlign = snapshots.map(() => "---:").join(" | ");

  const targetSection = (title, targetKey, rows) => {
    const lines = [
      `### ${title}`,
      "",
      `| Workload | ${verHeaders} | Gain |`,
      `| --- | ${verAlign} | ---: |`,
      ...rows.map(([id, label, unit, higher]) =>
        formatTableRow(snapshots, targetKey, id, `${label} (${unit})`, unit, higher),
      ),
      "",
    ];
    return lines.join("\n");
  };

  const prefillAndDecode = [
    ["matmul_t2_prefill", "T2b128 prefill 64×1024×1024", "GMAC/s", true],
    ["matmul_q4_prefill", "Q4b32 prefill 64×1024×1024", "GMAC/s", true],
    ["matmul_q7_prefill", "Q7b32 prefill 64×1024×1024", "GMAC/s", true],
    ["matmul_f32_prefill", "F32 prefill 64×1024×1024", "GMAC/s", true],
    ["matmul_t2_decode", "T2b128 decode 1×1024×4096", "GMAC/s", true],
    ["matmul_q4_decode", "Q4b32 decode 1×1024×4096", "GMAC/s", true],
    ["matmul_q7_decode", "Q7b32 decode 1×1024×4096", "GMAC/s", true],
  ];
  const opsRows = [
    ["softmax_64k", "Softmax 65,536 f32", "ns/val", false],
    ["rms_norm_1024", "RMSNorm 64×1024", "ns/val", false],
    ["quantize_q7_64x1024", "Quantize Q7b32 64×1024", "ns/val", false],
  ];

  const releasesTable = snapshots
    .map((s) => `| \`${s.version}\` | \`${s.commit}\` | ${s.date} | [${s.version}.json](results/${s.version}.json) |`)
    .join("\n");

  return `# fusor-ai Benchmarks

Reproducible, version-tracked kernel performance across every release of \`fusor-ai\`, measured apples-to-apples on **${latest.host.cpu}** (${latest.host.cores} cores, ${latest.host.ram_gb} GB RAM, \`${latest.host.rustc}\`, Node \`${latest.host.node}\` / V8 \`${latest.host.v8.split("-")[0]}\`).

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

${targetSection("Native aarch64 · 1 Thread", "native_1t", [...prefillAndDecode, ...opsRows])}
${targetSection("Native aarch64 · 8 Threads", "native_8t", prefillAndDecode)}
${targetSection("WebAssembly Relaxed SIMD · 1 Core (V8)", "wasm_relaxed", [...prefillAndDecode, ...opsRows])}
${targetSection("WebAssembly SIMD128 · 1 Core (V8)", "wasm_simd128", [...prefillAndDecode, ...opsRows])}
## Recorded Releases

| Version | Commit | Date | Raw JSON |
| --- | --- | --- | --- |
${releasesTable}

## Running & Updating Benchmarks

Record a new release against the current working tree (automatically writes \`benchmarks/results/v<version>.json\`, regenerates all SVG charts, and refreshes this page):

\`\`\`sh
just bench
\`\`\`

Backfill or re-measure any historical git tag or commit on your hardware:

\`\`\`sh
node benchmarks/run.mjs --rev v0.1.5
\`\`\`

Re-render charts and tables from existing JSON snapshots without re-running benchmarks:

\`\`\`sh
just bench-chart
\`\`\`

For the detailed wave-by-wave engineering breakdown of kernel, SME2, media, and block optimizations, see [docs/benchmarks.md](../docs/benchmarks.md).
`;
}

function main() {
  const snapshots = loadSnapshots();
  mkdirSync(CHARTS_DIR, { recursive: true });

  for (const [mode, theme] of Object.entries(THEMES)) {
    writeFileSync(
      join(CHARTS_DIR, `prefill-throughput-${mode}.svg`),
      buildPrefillCharts(snapshots, theme),
    );
    writeFileSync(
      join(CHARTS_DIR, `decode-and-ops-${mode}.svg`),
      buildDecodeAndOpsCharts(snapshots, theme),
    );
  }

  writeFileSync(join(HERE, "README.md"), buildReadme(snapshots));
  console.log(
    `Rendered charts (${snapshots.map((s) => s.version).join(" → ")}) into benchmarks/charts/ and updated benchmarks/README.md`,
  );
}

main();
