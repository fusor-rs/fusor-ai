//! LACI's session against the reference's own replay fixtures (the reference repository's
//! `servers/ggml/tests/fixtures/laci-replay`, which its Python, C++ and browser servers all
//! replay): each trace's readings and ends of audio drive our session as
//! `test_ggml_laci_replay.run_laci` drives `LaciSession`, and every attempt's masks, stops,
//! drained rows and continuation, the final drain, the end and the record must be the expected
//! ones. A trace with a duration target belongs to the dub plugin, which the model does not
//! serve: the golden leaves it out.

use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use zonos3_mini::laci::Heads;
use zonos3_mini::laci::session::{Continuation, Handout, Mask, Probe, Session};
use zonos3_mini::laci::short_text::ShortText;
use zonos3_mini::prompt::{COLUMNS, Row};

/// Each attempt's row tags are `attempt · TAG + step`.
const TAG: u32 = 100_000;

#[derive(Deserialize)]
struct Trace {
    text_len: usize,
    heads_json: Heads,
    n_prefill: usize,
    n_codebooks: usize,
    max_tokens: usize,
    seed: u64,
    #[serde(default)]
    hold: bool,
    short_text: Option<usize>,
    steps: Option<Vec<(usize, f64)>>,
    eos_at: Option<usize>,
    #[serde(default)]
    eos_lag: usize,
    attempts: Option<Vec<Attempt>>,
}

#[derive(Clone, Deserialize)]
struct Attempt {
    steps: Vec<(usize, f64)>,
    eos_at: Option<usize>,
    #[serde(default)]
    eos_lag: usize,
    codes: Option<Vec<Vec<u32>>>,
}

/// Replays `trace` (JSON) and compares the result with `expected` (JSON).
pub fn check(name: &str, (trace, expected): (&[u8], &[u8]), short_text: &ShortText) -> Result<()> {
    let trace: Trace = serde_json::from_slice(trace).with_context(|| format!("{name}: trace"))?;
    let mut expected: Value =
        serde_json::from_slice(expected).with_context(|| format!("{name}: expected"))?;
    drop_unserved(&mut expected)?;
    let ours = replay(&trace, short_text);
    ensure!(
        ours == expected,
        "{name}: the session differs:\nours {ours}\nexpected {expected}"
    );
    Ok(())
}

fn replay(trace: &Trace, short_text: &ShortText) -> Value {
    let attempts = trace.attempts.clone().unwrap_or_else(|| {
        vec![Attempt {
            // A trace of one attempt without steps ends before its first.
            steps: trace.steps.clone().unwrap_or_default(),
            eos_at: trace.eos_at,
            eos_lag: trace.eos_lag,
            codes: None,
        }]
    });
    let prefill = vec![[0; COLUMNS]; trace.n_prefill];
    let short = trace.short_text.map(|filler| (short_text.clone(), filler));
    let shape = (trace.seed, trace.max_tokens, trace.n_codebooks);
    let handout = if trace.hold {
        Handout::AtEnd
    } else {
        Handout::AsCommitted
    };
    let mut session = Session::new(trace.heads_json.clone(), prefill, shape, handout, short);
    let mut records = Vec::new();
    for attempt in 0.. {
        let script = &attempts[attempt.min(attempts.len() - 1)];
        let (record, continued) = replay_attempt(&mut session, (attempt as u32 + 1, script), trace);
        records.push(record);
        if !continued {
            break;
        }
    }
    let final_drain = tags(session.drain_final());
    let end = session.end().expect("a replay ends");
    json!({
        "attempts": records,
        "final_drain": final_drain,
        "eos_frame": session.end_frame(),
        "end": [end.name(), end.row()],
        "record": session.record(),
        "stream": tags(&session.stream[trace.n_prefill..]),
    })
}

/// One attempt of `session`, the `number`-th; returns its record and whether it continued.
fn replay_attempt(
    session: &mut Session,
    (number, script): (u32, &Attempt),
    trace: &Trace,
) -> (Value, bool) {
    let row = |tag: u32, step: usize| script_row(script, tag, step);
    let mut probe = Probe {
        text_len: trace.text_len,
        mask: session.probe_mask(),
        stop: false,
    };
    let mask = masks(probe.mask.as_ref());
    session.append(row(number, 0), None);
    let mut drained = tags(session.drain());
    let (mut changes, mut countdown, mut steps_run, mut stop_step, mut boost_step) =
        (Vec::new(), None, 0, None, None);
    for (step, &(position, centroid)) in (1..).zip(&script.steps) {
        let before = masks(probe.mask.as_ref());
        session.observe(&mut probe, step, (position, centroid));
        steps_run = step;
        let after = masks(probe.mask.as_ref());
        if after != before {
            changes.push(json!([step, after]));
        }
        let end = script
            .eos_at
            .filter(|&at| step >= at)
            .map(|at| at - script.eos_lag);
        if end.is_some() && countdown.is_none() {
            countdown = Some(trace.n_codebooks + 1);
        }
        session.append(row(number * TAG + step as u32, step), end);
        if boost_step.is_none() && session.stop_boost() > 0.0 {
            boost_step = Some(step);
        }
        if let Some(left) = &mut countdown {
            *left -= 1;
        }
        if probe.stop || countdown == Some(0) {
            stop_step = probe.stop.then_some(step);
            break;
        }
        drained.extend(tags(session.drain()));
    }
    let continuation = session.finish_attempt();
    let record = json!({
        "mask": mask,
        "mask_changes": changes,
        "steps_run": steps_run,
        "stop_step": stop_step,
        "drained": drained,
        "boost_step": boost_step,
        "continuation": continuation
            .as_ref()
            .map(|continued| continuation_record(session, continued)),
    });
    (record, continuation.is_some())
}

/// A row of the attempt's script: its codes when the trace has them (a short text's), else its tag
/// in column 0.
fn script_row(script: &Attempt, tag: u32, step: usize) -> Row {
    let mut row = [0; COLUMNS];
    match &script.codes {
        Some(codes) => row[..codes[step].len()].copy_from_slice(&codes[step]),
        None => row[0] = tag,
    }
    row
}

fn continuation_record(session: &Session, continued: &Continuation) -> Value {
    json!({
        "n_rows": continued.rows,
        "history_rows": continued.history_rows,
        "seed": continued.seed,
        "max_tokens": continued.max_rows,
        "probe_mask": masks(session.probe_mask().as_ref()),
    })
}

/// A mask as the fixtures list it: `[layer, head, low, high]` per head.
fn masks(mask: Option<&Mask>) -> Value {
    mask.map_or(Value::Null, |heads| {
        heads
            .iter()
            .map(|((layer, head), (low, high))| json!([layer, head, low, high]))
            .collect()
    })
}

fn tags(rows: &[Row]) -> Vec<u32> {
    rows.iter().map(|row| row[0]).collect()
}

/// `expected` without the fields of a duration target, rate buckets and span steering, which the
/// model does not serve, after checking they hold their values without them.
fn drop_unserved(expected: &mut Value) -> Result<()> {
    let record = expected
        .get_mut("record")
        .and_then(Value::as_object_mut)
        .context("no record")?;
    unserved(record, &["pace_retries", "rate_bucket"])?;
    let failures = record.get_mut("failures").and_then(Value::as_array_mut);
    for failure in failures
        .into_iter()
        .flatten()
        .filter_map(Value::as_object_mut)
    {
        unserved(failure, &["retry_bucket"])?;
    }
    let attempts = expected.get_mut("attempts").and_then(Value::as_array_mut);
    for attempt in attempts.into_iter().flatten() {
        if let Some(Value::Object(continuation)) = attempt.get_mut("continuation") {
            unserved(
                continuation,
                &["condition_values", "swap_delta", "steering_delta"],
            )?;
        }
    }
    Ok(())
}

/// Removes `fields` from `object`, each null, false or 0.
fn unserved(object: &mut Map<String, Value>, fields: &[&str]) -> Result<()> {
    for field in fields {
        let value = object.remove(*field).unwrap_or(Value::Null);
        ensure!(
            matches!(value, Value::Null | Value::Bool(false)) || value == json!(0),
            "{field} is {value}: a duration target, rate buckets or span steering"
        );
    }
    Ok(())
}
