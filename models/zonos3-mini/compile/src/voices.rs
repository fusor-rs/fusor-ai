//! The default voices (`zonos3_mini::voices`): each voice of `gguf/voices` with both its codes and
//! its embedding, in the order of their ids.

use std::path::Path;

use compile::{BundleWriter, Error, Values, read_npy};
use kernels::{DType, Tensor};
use zonos3_mini::voices::{VOICES, VOICES_PART};

const VOICES_DIR: &str = "gguf/voices";
const CODES: &str = ".codes.npy";
const EMBEDDING: &str = ".embedding.npy";

pub(crate) fn write(checkpoint_dir: &Path, writer: &mut BundleWriter) -> Result<(), Error> {
    let ids = ids(&checkpoint_dir.join(VOICES_DIR))?;
    for (index, id) in ids.iter().enumerate() {
        let voice = checkpoint_dir.join(VOICES_DIR).join(id);
        let codes = read_npy(&voice.with_file_name(format!("{}{CODES}", file_name(&voice))))?;
        let Values::I32(values) = codes.values else {
            return Err(Error::Format(format!("{id}: codes are not int32")));
        };
        let values: Vec<f32> = values.iter().map(|&code| code as f32).collect();
        add(
            writer,
            &format!("{VOICES}.{index}.codes"),
            codes.shape,
            &values,
        )?;
        let embedding =
            read_npy(&voice.with_file_name(format!("{}{EMBEDDING}", file_name(&voice))))?;
        let Values::F32(values) = embedding.values else {
            return Err(Error::Format(format!("{id}: the embedding is not f32")));
        };
        add(
            writer,
            &format!("{VOICES}.{index}.embedding"),
            embedding.shape,
            &values,
        )?;
    }
    let list = serde_json::to_vec(&ids).map_err(|error| Error::Format(error.to_string()))?;
    writer.add_blob(VOICES_PART, &list)
}

/// Every voice with codes, as `<language>/<name>`, sorted.
fn ids(dir: &Path) -> Result<Vec<String>, Error> {
    let mut ids = Vec::new();
    for language in std::fs::read_dir(dir).map_err(|source| io(dir, source))? {
        let language = language.map_err(|source| io(dir, source))?.path();
        if !language.is_dir() {
            continue;
        }
        for file in std::fs::read_dir(&language).map_err(|source| io(&language, source))? {
            let path = file.map_err(|source| io(&language, source))?.path();
            if let Some(name) = file_name(&path).strip_suffix(CODES) {
                ids.push(format!("{}/{name}", file_name(&language)));
            }
        }
    }
    ids.sort();
    Ok(ids)
}

fn file_name(path: &Path) -> String {
    path.file_name()
        .map_or_else(String::new, |name| name.to_string_lossy().into_owned())
}

pub(crate) fn io(path: &Path, source: std::io::Error) -> Error {
    Error::Io {
        path: path.to_path_buf(),
        source,
    }
}

fn add(
    writer: &mut BundleWriter,
    name: &str,
    shape: Vec<usize>,
    values: &[f32],
) -> Result<(), Error> {
    let tensor = Tensor::encode(DType::F32, shape, values)
        .map_err(|error| Error::Format(format!("{name}: {error}")))?;
    writer.add_tensor(name, &tensor)
}
