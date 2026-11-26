use runtime::{error, json};
use wasm_bindgen::prelude::*;
use zonos3_mini::model::{CODEBOOKS, CONDITIONS, Frame, SAMPLE_RATE};
use zonos3_mini::output;
use zonos3_mini::sampling::Settings;
use zonos3_mini::session::{DecoderEngine, EncoderEngine, Request, SpeechEngine};

/// The rate of the samples the decoder returns, in Hz.
#[wasm_bindgen]
pub fn sample_rate() -> u32 {
    SAMPLE_RATE
}

/// `samples` as a 16-bit PCM WAV file at `sample_rate()`.
#[wasm_bindgen]
pub fn wav(samples: &[f32]) -> Vec<u8> {
    zonos3_mini::wav::encode(samples, SAMPLE_RATE)
}

/// What a request may ask for, as JSON: `{"sample_rate", "codebooks", "conditions": [{"name",
/// "unit", "edges"}], "sampling", "max_clip_seconds"}`.
#[wasm_bindgen]
pub fn limits() -> String {
    let conditions: Vec<_> = CONDITIONS
        .iter()
        .map(|condition| {
            serde_json::json!({
                "name": condition.name,
                "unit": condition.unit,
                "edges": condition.edges,
            })
        })
        .collect();
    serde_json::json!({
        "sample_rate": SAMPLE_RATE,
        "codebooks": CODEBOOKS,
        "conditions": conditions,
        "sampling": Settings::default(),
        "max_clip_seconds": zonos3_mini::speaker::MAX_SECONDS,
    })
    .to_string()
}

runtime::runtime!(SpeechRuntime, SpeechEngine);
runtime::runtime!(DecoderRuntime, DecoderEngine);
runtime::runtime!(EncoderRuntime, EncoderEngine);

#[wasm_bindgen]
impl SpeechRuntime {
    /// The default voices' ids, as JSON.
    pub fn voices(&mut self) -> Result<String, JsError> {
        let engine = self.shell.engine()?;
        Ok(json(&engine.voices().collect::<Vec<_>>()))
    }

    /// The languages LACI guards, as JSON.
    pub fn laci_languages(&mut self) -> Result<String, JsError> {
        let engine = self.shell.engine()?;
        Ok(json(&engine.laci_languages().collect::<Vec<_>>()))
    }

    /// The voice designer, as JSON `{"ui", "raw"}`: the steering bundle's `ui` (its controls,
    /// accents, moods and presets, whose doses `Request::controls` takes) and the controls that
    /// move the speaker embedding, which a voice by its recording lacks.
    pub fn steering(&mut self) -> Result<String, JsError> {
        let steering = self.shell.engine()?.steering();
        let raw: Vec<&str> = steering.raw().collect();
        Ok(json(
            &serde_json::json!({ "ui": steering.ui(), "raw": raw }),
        ))
    }

    /// Starts a take (`session::Request` as JSON); `clip` (mono samples at `clip_rate` Hz) when
    /// its speaker kind is "clip", else empty. Returns the plan (`{"prompt_rows", "max_frames",
    /// "leading_frames", "guided"}`).
    pub fn start(
        &mut self,
        request_json: &str,
        clip: &[f32],
        clip_rate: u32,
    ) -> Result<String, JsError> {
        let request: Request = serde_json::from_str(request_json)
            .map_err(|invalid| error(zonos3_mini::Error::Request(invalid.to_string())))?;
        let clip = (!clip.is_empty()).then_some((clip, clip_rate));
        let engine = self.shell.engine()?;
        Ok(json(&engine.start(&request, clip).map_err(error)?))
    }

    /// Runs the next stage; returns `{"stage", "rows", "frames", "done"}`.
    pub fn step(&mut self) -> Result<String, JsError> {
        Ok(json(&self.shell.engine()?.step().map_err(error)?))
    }

    /// The frames completed since the last call, their codes frame after frame, for the
    /// decoder's `decode`.
    pub fn frames(&mut self) -> Result<Vec<u32>, JsError> {
        Ok(self.shell.engine()?.frames().concat())
    }
}

#[wasm_bindgen]
impl DecoderRuntime {
    /// The decoder the bundle holds (`keep2_plain` or `full_mr`).
    pub fn decoder(&mut self) -> Result<String, JsError> {
        Ok(self.shell.engine()?.decoder().name().into())
    }

    /// Starts a take: `settings_json` (`{"headroom_db", "fade_out_ms"}`, each optional), and the
    /// plan's `leading_frames`, decoded and dropped.
    pub fn start(&mut self, settings_json: &str, leading_frames: usize) -> Result<(), JsError> {
        let settings: output::Settings = serde_json::from_str(settings_json)
            .map_err(|invalid| error(zonos3_mini::Error::Request(invalid.to_string())))?;
        self.shell.engine()?.start(&settings, leading_frames);
        Ok(())
    }

    /// The 44.1 kHz samples the frames (`SpeechRuntime::frames`) make final.
    pub fn decode(&mut self, codes: &[u32]) -> Result<Vec<f32>, JsError> {
        let frames: Vec<Frame> = codes.as_chunks::<CODEBOOKS>().0.to_vec();
        self.shell.engine()?.decode(&frames).map_err(error)
    }

    /// The take's last samples.
    pub fn finish(&mut self) -> Result<Vec<f32>, JsError> {
        self.shell.engine()?.finish().map_err(error)
    }
}

#[wasm_bindgen]
impl EncoderRuntime {
    /// Starts encoding a clip (mono samples at `rate` Hz); returns its frames.
    pub fn start(&mut self, clip: &[f32], rate: u32) -> Result<usize, JsError> {
        self.shell.engine()?.start(clip, rate).map_err(error)
    }

    /// Runs the next step; returns `{"steps", "total", "done"}`.
    pub fn step(&mut self) -> Result<String, JsError> {
        let (_, progress) = self.shell.engine()?.step().map_err(error)?;
        Ok(json(&progress))
    }

    /// The clip's codes, frame after frame, once the steps are done: a request's speaker kind
    /// "codes" reads them.
    pub fn codes(&mut self) -> Result<Vec<u32>, JsError> {
        Ok(self.shell.engine()?.codes().map_err(error)?.concat())
    }
}
