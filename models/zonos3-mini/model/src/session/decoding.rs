//! A take's decoding: `start` with the output settings and the frames to drop, then `decode` each
//! chunk of frames the speech engine hands out, and `finish` at the end; each returns the samples
//! served since.

use bundle::{Error, Store};
use team::Team;

use crate::codec::{Codec, Decoder, MAX_CHUNK, Stream, Trace};
use crate::model::Frame;
use crate::output::{self, Output};

pub struct DecoderEngine {
    codec: Codec,
    team: Team,
    take: Option<(Stream, Output)>,
}

impl bundle::Engine for DecoderEngine {
    fn new(store: &mut Store) -> Result<Self, Error> {
        Ok(Self {
            codec: Codec::take(store)?,
            team: Team::global(),
            take: None,
        })
    }

    fn threads(&self) -> usize {
        self.team.threads()
    }

    fn cancel(&mut self) {
        self.take = None;
    }
}

impl DecoderEngine {
    pub fn decoder(&self) -> Decoder {
        self.codec.decoder()
    }

    /// Starts a take whose first `leading` frames are decoded and dropped.
    pub fn start(&mut self, settings: &output::Settings, leading: usize) {
        let stream = self.codec.stream(self.team.threads());
        self.take = Some((stream, Output::new(settings, leading)));
    }

    /// The samples `frames` make final, served.
    ///
    /// # Errors
    /// When no take is in progress.
    pub fn decode(&mut self, frames: &[Frame]) -> Result<Vec<f32>, Error> {
        let (stream, output) = self.take.as_mut().ok_or_else(no_take)?;
        let (mut decoded, mut out) = (Vec::new(), Vec::new());
        for chunk in frames.chunks(MAX_CHUNK) {
            self.codec.decode(&self.team, stream, chunk, &mut decoded);
        }
        output.push(&decoded, &mut out);
        Ok(out)
    }

    /// The take's last samples, served; the take ends.
    ///
    /// # Errors
    /// When no take is in progress.
    pub fn finish(&mut self) -> Result<Vec<f32>, Error> {
        let (mut stream, mut output) = self.take.take().ok_or_else(no_take)?;
        let (mut decoded, mut out) = (Vec::new(), Vec::new());
        self.codec.finish(&mut stream, &mut decoded);
        output.push(&decoded, &mut out);
        output.finish(&mut out);
        Ok(out)
    }

    /// The decoder's raw samples of `chunks` of frames decoded in turn, then flushed: no frames
    /// dropped, no gain.
    pub fn decode_raw(&self, chunks: &[&[Frame]]) -> Vec<f32> {
        let mut stream = self.codec.stream(self.team.threads());
        let mut samples = Vec::new();
        for chunk in chunks.iter().flat_map(|chunk| chunk.chunks(MAX_CHUNK)) {
            self.codec
                .decode(&self.team, &mut stream, chunk, &mut samples);
        }
        self.codec.finish(&mut stream, &mut samples);
        samples
    }

    /// Every stage of `frames` decoded whole, in calls of `MAX_CHUNK` frames.
    pub fn trace(&self, frames: &[Frame]) -> Trace {
        let mut stream = self.codec.stream(self.team.threads());
        let (mut trace, mut samples) = (Trace::default(), Vec::new());
        for chunk in frames.chunks(MAX_CHUNK) {
            self.codec
                .decode(&self.team, &mut stream, chunk, &mut samples);
            stream.trace(chunk.len(), &mut trace);
        }
        trace
    }
}

fn no_take() -> Error {
    Error::Request("no take in progress".into())
}
