//! The steering bundle (`zonos3_mini::steering`): the reference repository's
//! `assets/steering/studio_bundle_mect60k_x10.json` at its pin, which holds the checkpoint's
//! `gguf/steer.gguf`'s 65 directions bit for bit and its metadata, and the steer-then-hold
//! schedule the GGUF lacks. Each direction is a tensor `steering.{index}`; the rest is a JSON
//! part.

use std::path::Path;

use compile::{BundleWriter, Error, Values, read_npy};
use kernels::{DType, Tensor};
use serde_json::{Value, json};
use zonos3_mini::steering::{STEERING, STEERING_PART};

use crate::read_json;

const BUNDLE: &str = "reference/assets/steering/studio_bundle_mect60k_x10.json";

pub(crate) fn write(checkpoint_dir: &Path, writer: &mut BundleWriter) -> Result<(), Error> {
    let path = checkpoint_dir.join(BUNDLE);
    let bundle = read_json(&path)?;
    let root = path.parent().expect("the bundle lies in a directory");
    let sets = bundle["sets"]
        .as_object()
        .ok_or_else(|| Error::Format(format!("{BUNDLE}: no sets")))?;
    let mut directions = Vec::new();
    for (set, directory) in sets {
        let directory = root.join(text(directory, set)?);
        let manifest = read_json(&directory.join("manifest.json"))?;
        let source = source(&manifest, set)?;
        let entries = manifest["directions"]
            .as_object()
            .ok_or_else(|| Error::Format(format!("steering: set {set} has no directions")))?;
        for (name, entry) in entries {
            let file = directory.join(text(&entry["file"], name)?);
            let Values::F32(values) = read_npy(&file)?.values else {
                return Err(Error::Format(format!("{}: not f32", file.display())));
            };
            let tensor_name = format!("{STEERING}.{}", directions.len());
            let tensor = Tensor::encode(DType::F32, vec![values.len()], &values)
                .map_err(|error| Error::Format(format!("{tensor_name}: {error}")))?;
            writer.add_tensor(&tensor_name, &tensor)?;
            directions.push(json!({"id": format!("{set}.{name}"), "source": source}));
        }
    }
    let part = json!({
        "directions": directions,
        "release": bundle["steer_release"],
        "ui": bundle["ui"],
    });
    let bytes = serde_json::to_vec(&part).map_err(|error| Error::Format(error.to_string()))?;
    writer.add_blob(STEERING_PART, &bytes)
}

/// The Full AttnRes source a set's directions add to, none for a raw set (`zonos3.tts.directions`:
/// a manifest without a space is raw). Only a mixer's output (`2 · layer + 1`) takes deltas.
fn source(manifest: &Value, set: &str) -> Result<Option<u64>, Error> {
    match manifest["space"].as_str() {
        None | Some("raw") => Ok(None),
        Some("attnres_source") => match manifest["source_index"].as_u64() {
            Some(source) if source % 2 == 1 => Ok(Some(source)),
            _ => Err(Error::Format(format!(
                "steering: set {set} steers a source that is not a mixer's output"
            ))),
        },
        Some(space) => Err(Error::Format(format!(
            "steering: set {set} has the unknown space {space}"
        ))),
    }
}

/// `value` as a string, or an error naming `what`.
fn text<'value>(value: &'value Value, what: &str) -> Result<&'value str, Error> {
    value
        .as_str()
        .ok_or_else(|| Error::Format(format!("steering: {what} is not named by a string")))
}
