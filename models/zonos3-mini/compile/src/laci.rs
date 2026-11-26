//! LACI's data (`zonos3_mini::laci`): the alignment heads of every request language
//! (`web/laci/index.json` and the files it names) and the short-text registry (the reference
//! repository's `registries/short_text.json`, its silence classifier's weights as their own
//! part).

use std::collections::BTreeMap;
use std::path::Path;

use compile::{BundleWriter, Error};
use serde_json::{Value, json};
use zonos3_mini::laci::LACI_PART;
use zonos3_mini::laci::short_text::{SHORT_TEXT_PART, SILENCE_PART};
use zonos3_mini::model::{CODEBOOKS, CODES};

use crate::read_json;

const HEADS_DIR: &str = "web/laci";
const HEADS_INDEX: &str = "index.json";
const SHORT_TEXT: &str = "reference/model/src/zonos3/registries/short_text.json";

pub(crate) fn write(checkpoint_dir: &Path, writer: &mut BundleWriter) -> Result<(), Error> {
    let heads = heads(&checkpoint_dir.join(HEADS_DIR))?;
    writer.add_blob(LACI_PART, &to_bytes(&heads)?)?;
    let registry = read_json(&checkpoint_dir.join(SHORT_TEXT))?;
    let (part, weights) = short_text(&registry)?;
    writer.add_blob(SHORT_TEXT_PART, &to_bytes(&part)?)?;
    writer.add_blob(SILENCE_PART, &weights)
}

/// `{"languages": {code: file}, "files": {file: {"frames_per_token", "heads": [{"layer", "head",
/// "radius"}]}}}`: the index and the fields of each file the model reads.
fn heads(dir: &Path) -> Result<Value, Error> {
    let index = read_json(&dir.join(HEADS_INDEX))?;
    let languages = index
        .as_object()
        .ok_or_else(|| Error::Format(format!("{HEADS_INDEX}: not an object")))?;
    let mut files = BTreeMap::new();
    for file in languages.values() {
        let name = file
            .as_str()
            .ok_or_else(|| Error::Format(format!("{HEADS_INDEX}: {file} is not a file name")))?;
        let spec = read_json(&dir.join(name))?;
        let heads: Vec<Value> = spec["heads"]
            .as_array()
            .ok_or_else(|| Error::Format(format!("{name}: no heads")))?
            .iter()
            .map(|head| {
                json!({
                    "layer": head["layer"],
                    "head": head["head"],
                    "radius": head["radius"],
                })
            })
            .collect();
        files.insert(
            name,
            json!({"frames_per_token": spec["frames_per_token"], "heads": heads}),
        );
    }
    Ok(json!({"languages": languages, "files": files}))
}

/// The registry without its classifier, and the classifier's weights as signed bytes.
fn short_text(registry: &Value) -> Result<(Value, Vec<u8>), Error> {
    let silence = &registry["silence"];
    let size = |field: &str| silence[field].as_u64();
    if size("n_codebooks") != Some(CODEBOOKS as u64) || size("codebook_size") != Some(CODES as u64)
    {
        return Err(Error::Format(format!(
            "{SHORT_TEXT}: the silence classifier is not of {CODEBOOKS} codebooks of {CODES}"
        )));
    }
    let threshold = silence["threshold"]
        .as_i64()
        .ok_or_else(|| Error::Format(format!("{SHORT_TEXT}: no threshold")))?;
    let encoded = silence["weights"]
        .as_str()
        .ok_or_else(|| Error::Format(format!("{SHORT_TEXT}: no weights")))?;
    let weights =
        base64::decode(encoded).map_err(|error| Error::Format(format!("{SHORT_TEXT}: {error}")))?;
    let part = json!({
        "pause_marker": registry["pause_marker"],
        "max_words": registry["max_words"],
        "max_ratio": registry["max_ratio"],
        "cut": registry["cut"],
        "threshold": threshold,
        "fillers": registry["fillers"],
    });
    Ok((part, weights))
}

fn to_bytes(value: &Value) -> Result<Vec<u8>, Error> {
    serde_json::to_vec(value).map_err(|error| Error::Format(error.to_string()))
}
