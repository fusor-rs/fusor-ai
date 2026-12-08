//! Generic Apple Metal 3.1 compute bridge for native macOS GPU inference.
//!
//! Compiles on all targets; non-macOS targets (including `wasm32-unknown-unknown`)
//! return [`Error::UnsupportedTarget`].

#[cfg(target_os = "macos")]
mod ffi;
#[cfg(target_os = "macos")]
mod macos;
#[cfg(not(target_os = "macos"))]
mod stub;

#[cfg(target_os = "macos")]
pub use macos::{CommandBatch, MetalBuffer, MetalContext, Pipeline};
#[cfg(not(target_os = "macos"))]
pub use stub::{CommandBatch, MetalBuffer, MetalContext, Pipeline};

use thiserror::Error;

#[derive(Clone, Debug)]
pub struct DeviceInfo {
    pub name: String,
    pub recommended_working_set: u64,
    pub max_buffer_length: u64,
    pub has_unified_memory: bool,
}

#[derive(Debug, Error)]
pub enum Error {
    #[error("Metal GPU backend is only supported on macOS")]
    UnsupportedTarget,
    #[error("Metal error: {0}")]
    Metal(String),
    #[error("failed to allocate {0} bytes on Metal device")]
    Allocation(usize),
    #[error("Metal command buffer failed with status {0}")]
    GpuExecution(i32),
}
