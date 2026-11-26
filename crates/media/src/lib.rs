//! The inputs and outputs of models around the kernels: WAV files, mel spectrograms and Kaldi
//! filterbanks as audio models' reference preprocessing computes them, audio resampled as
//! torchaudio resamples it, and images resampled the way vision models' reference preprocessing
//! resamples them (Pillow, PyTorch, OpenCV).

pub mod fbank;
pub mod image;
pub mod mel;
pub mod opencv;
pub mod resample;
pub mod wav;
