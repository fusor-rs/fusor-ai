//! Steering and voice design (`zonos3.tts.steering`): a request's controls, each a direction of
//! the bundle and a dose. Raw directions move the speaker embedding (their doses summed, the
//! result rescaled to the embedding's norm); hidden directions add, on every generated row, to
//! a Full Attention Residuals source (a mixer's output) as it is written. Steer then hold: the
//! hidden controls the release does not exempt keep their full dose for its onset, ramp to `hold`
//! times it, then hold. Voice design is the bundle's `ui`, the page's map from sliders to doses.

use std::collections::BTreeMap;

use bundle::{Error, Store};
use kernels::Vector;
use serde::{Deserialize, Serialize};

use crate::model::FRAMES_PER_SECOND;

/// The bundle's metadata part: the directions in tensor order, the release, the `ui`.
pub const STEERING_PART: &str = "steering.json";
/// Direction `i`'s vector is the tensor `steering.{i}`.
pub const STEERING: &str = "steering";
/// The floor of a moved embedding's norm.
const NORM_FLOOR: f32 = 1e-8;

#[derive(Deserialize)]
struct DirectionSpec {
    id: String,
    /// The source a hidden direction adds to; none for a raw one.
    source: Option<usize>,
}

/// The bundle's steer-then-hold defaults and the directions that stay constant.
#[derive(Debug, Clone, Deserialize)]
struct Release {
    onset_seconds: f32,
    ramp_seconds: f32,
    hold: f32,
    #[serde(default)]
    exempt: Vec<String>,
}

#[derive(Deserialize)]
struct Spec {
    directions: Vec<DirectionSpec>,
    release: Option<Release>,
    ui: serde_json::Value,
}

struct Direction {
    id: String,
    source: Option<usize>,
    vector: Vec<f32>,
}

pub struct Steering {
    directions: Vec<Direction>,
    release: Option<Release>,
    ui: serde_json::Value,
}

/// Whether a take's voice speaks from a speaker embedding, which raw controls move.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Speaking {
    Embedding,
    Recording,
}

/// A request's steer-then-hold overrides (none: the bundle's defaults).
#[derive(Debug, Clone, Copy, Default, Deserialize, Serialize)]
pub struct Schedule {
    pub steer_hold: Option<f32>,
    pub steer_onset_seconds: Option<f32>,
    pub steer_ramp_seconds: Option<f32>,
}

/// What a request's controls do to its take.
pub struct Resolved {
    /// The raw controls' sum, which moves the speaker embedding.
    raw: Option<Vec<f32>>,
    /// Per steered source, its constant delta and its released one.
    sources: Vec<(usize, Vec<f32>, Vec<f32>)>,
    /// The release in rows: onset, ramp and hold.
    release: Option<(usize, usize, f32)>,
}

impl Steering {
    /// # Errors
    /// When the bundle lacks the steering part or a direction.
    pub fn take(store: &mut Store) -> Result<Self, Error> {
        let spec: Spec = serde_json::from_slice(&store.take_blob(STEERING_PART)?)
            .map_err(|error| Error::Format(format!("{STEERING_PART}: {error}")))?;
        let directions = spec
            .directions
            .into_iter()
            .enumerate()
            .map(|(index, direction)| {
                let vector = Vector::new(store.take(&format!("{STEERING}.{index}"))?)?;
                Ok(Direction {
                    id: direction.id,
                    source: direction.source,
                    vector: vector.values().to_vec(),
                })
            })
            .collect::<Result<_, Error>>()?;
        Ok(Self {
            directions,
            release: spec.release,
            ui: spec.ui,
        })
    }

    /// The bundle's `ui`: the voice designer's controls, accents, moods and presets.
    pub fn ui(&self) -> &serde_json::Value {
        &self.ui
    }

    /// The directions that move the speaker embedding, which a voice by its recording lacks.
    pub fn raw(&self) -> impl Iterator<Item = &str> {
        let raw = self
            .directions
            .iter()
            .filter(|direction| direction.source.is_none());
        raw.map(|direction| direction.id.as_str())
    }

    /// The take's steering of `controls` under `schedule`, for a voice `speaking` from a speaker
    /// embedding or from its recording.
    ///
    /// # Errors
    /// When a control is not the bundle's or its dose not finite, a raw control has no embedding
    /// to move, or the schedule is out of range.
    pub fn resolve(
        &self,
        controls: &BTreeMap<String, f32>,
        speaking: Speaking,
        schedule: Schedule,
    ) -> Result<Resolved, Error> {
        let release = self.release(schedule)?;
        let mut moved: Option<Vec<f32>> = None;
        let mut sources: Vec<(usize, Vec<f32>, Vec<f32>)> = Vec::new();
        for (id, &dose) in controls.iter().filter(|(_, dose)| **dose != 0.0) {
            let direction = self.direction(id, dose)?;
            let Some(source) = direction.source else {
                if speaking != Speaking::Embedding {
                    let needs = "it needs a voice by its embedding";
                    return Err(Error::Request(format!(
                        "control {id:?} moves the speaker embedding: {needs}"
                    )));
                }
                let delta = moved.get_or_insert_with(|| vec![0.0; direction.vector.len()]);
                add(delta, dose, &direction.vector);
                continue;
            };
            let slot = match sources.iter().position(|(steered, ..)| *steered == source) {
                Some(slot) => slot,
                None => {
                    let width = direction.vector.len();
                    sources.push((source, vec![0.0; width], vec![0.0; width]));
                    sources.len() - 1
                }
            };
            let exempt = release
                .as_ref()
                .is_none_or(|release| release.exempt.contains(id));
            let (_, constant, released) = &mut sources[slot];
            add(
                if exempt { constant } else { released },
                dose,
                &direction.vector,
            );
        }
        let release = release.map(|release| {
            // Rounded half to even, in f64, as Python's `round` does.
            let rows = |seconds: f32| {
                (f64::from(seconds) * FRAMES_PER_SECOND as f64).round_ties_even() as usize
            };
            (
                rows(release.onset_seconds),
                rows(release.ramp_seconds),
                release.hold,
            )
        });
        Ok(Resolved {
            raw: moved,
            sources,
            release,
        })
    }

    fn direction(&self, id: &str, dose: f32) -> Result<&Direction, Error> {
        if !dose.is_finite() {
            return Err(Error::Request(format!("control {id:?} must be finite")));
        }
        self.directions
            .iter()
            .find(|direction| direction.id == id)
            .ok_or_else(|| Error::Request(format!("unknown control {id:?}")))
    }

    /// The request's release (`zonos3.tts.steering.request_release`): the bundle's defaults
    /// under the request's overrides; none when the controls stay constant (a hold of 1).
    fn release(&self, schedule: Schedule) -> Result<Option<Release>, Error> {
        let Some(defaults) = &self.release else {
            return match schedule.steer_hold {
                Some(hold) if hold != 1.0 => Err(Error::Request(
                    "steer_hold below 1 needs the bundle's steer_release".into(),
                )),
                _ => Ok(None),
            };
        };
        let release = Release {
            onset_seconds: schedule
                .steer_onset_seconds
                .unwrap_or(defaults.onset_seconds),
            ramp_seconds: schedule.steer_ramp_seconds.unwrap_or(defaults.ramp_seconds),
            hold: schedule.steer_hold.unwrap_or(defaults.hold),
            exempt: defaults.exempt.clone(),
        };
        if !(0.0..=1.0).contains(&release.hold) {
            return Err(Error::Request("steer_hold takes 0 to 1".into()));
        }
        let times = [release.onset_seconds, release.ramp_seconds];
        if times
            .iter()
            .any(|seconds| !seconds.is_finite() || *seconds < 0.0)
        {
            return Err(Error::Request(
                "steer_onset_seconds and steer_ramp_seconds take finite times from 0".into(),
            ));
        }
        Ok((release.hold != 1.0).then_some(release))
    }
}

impl Resolved {
    /// The speaker embedding the raw controls moved (the embedding itself without any).
    pub fn moved(&self, embedding: &[f32]) -> Vec<f32> {
        self.raw
            .as_ref()
            .map_or_else(|| embedding.to_vec(), |delta| rescaled(embedding, delta))
    }

    /// Whether any hidden control steers the take.
    pub fn steers(&self) -> bool {
        !self.sources.is_empty()
    }

    /// `deltas`: each steered source's delta at generated row `frame` (counted from 1), the
    /// released part weighted by the release (`zonos3.tts.steering.release_weight`).
    pub fn deltas(&self, frame: usize, deltas: &mut Vec<(usize, Vec<f32>)>) {
        // In f64, as the reference weighs in Python floats.
        let weight = self.release.map_or(1.0, |(onset, ramp, hold)| {
            let hold = f64::from(hold);
            if frame < onset {
                1.0
            } else if frame >= onset + ramp {
                hold
            } else {
                1.0 + (hold - 1.0) * (frame - onset) as f64 / ramp as f64
            }
        }) as f32;
        deltas.resize_with(self.sources.len(), || (0, Vec::new()));
        for ((source, constant, released), (target, delta)) in self.sources.iter().zip(deltas) {
            *target = *source;
            delta.clear();
            let summed = constant.iter().zip(released);
            delta.extend(summed.map(|(constant, released)| constant + weight * released));
        }
    }
}

fn add(sum: &mut [f32], dose: f32, vector: &[f32]) {
    for (value, direction) in sum.iter_mut().zip(vector) {
        *value += dose * direction;
    }
}

/// `base + delta` at `base`'s norm.
fn rescaled(base: &[f32], delta: &[f32]) -> Vec<f32> {
    let norm = |values: &[f32]| values.iter().map(|value| value * value).sum::<f32>().sqrt();
    let moved: Vec<f32> = base
        .iter()
        .zip(delta)
        .map(|(base, delta)| base + delta)
        .collect();
    let scale = norm(base) / norm(&moved).max(NORM_FLOOR);
    moved.iter().map(|value| value * scale).collect()
}
