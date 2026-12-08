#![deny(unsafe_code)]

use std::time::Instant;

use fusor_ai_bench::{CASES, CaseSpec, Kind, PreparedCase};
use team::Team;

const TARGET_SAMPLE_MS: f64 = 120.0;
const SAMPLES: usize = 7;

fn calibrate_iters(case: &mut PreparedCase, team: &Team) -> u32 {
    let mut iters = 1_u32;
    loop {
        let start = Instant::now();
        let _ = case.run(team, iters);
        let elapsed_ms = start.elapsed().as_secs_f64() * 1_000.0;
        if elapsed_ms >= TARGET_SAMPLE_MS || iters >= 65_536 {
            return iters;
        }
        let scale = ((TARGET_SAMPLE_MS / elapsed_ms.max(0.05)).ceil() as u32).clamp(2, 16);
        iters = iters.saturating_mul(scale);
    }
}

fn measure_case(spec: &CaseSpec, team: &Team) -> Option<String> {
    if team.threads() > 1 && !spec.supported_on_8t {
        return None;
    }
    let mut prepared = PreparedCase::prepare(spec.id)?;
    let _ = prepared.run(team, 2);
    let iters = calibrate_iters(&mut prepared, team);

    let mut per_iter_s = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        let start = Instant::now();
        let _ = prepared.run(team, iters);
        per_iter_s.push(start.elapsed().as_secs_f64() / f64::from(iters));
    }
    per_iter_s.sort_by(f64::total_cmp);

    let median_s = per_iter_s[SAMPLES / 2];
    let min_s = per_iter_s[0];
    let max_s = per_iter_s[SAMPLES - 1];
    let value = match spec.kind {
        Kind::Throughput => (spec.work_units as f64) / median_s / 1e9,
        Kind::Latency => (median_s * 1e9) / (spec.work_units as f64),
    };
    let best = match spec.kind {
        Kind::Throughput => (spec.work_units as f64) / min_s / 1e9,
        Kind::Latency => (min_s * 1e9) / (spec.work_units as f64),
    };
    let spread_pct = ((max_s - min_s) / median_s) * 100.0;

    Some(format!(
        "\"{}\":{{\"value\":{:.3},\"best\":{:.3},\"median_ms\":{:.4},\"spread_pct\":{:.2},\"iters\":{},\"unit\":\"{}\"}}",
        spec.id,
        value,
        best,
        median_s * 1_000.0,
        spread_pct,
        iters,
        spec.unit,
    ))
}

fn main() {
    let team = Team::global();
    let entries: Vec<String> = CASES
        .iter()
        .filter_map(|spec| measure_case(spec, &team))
        .collect();
    println!(
        "{{\"threads\":{},\"results\":{{{}}}}}",
        team.threads(),
        entries.join(",")
    );
}
