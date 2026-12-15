//! Compile-time stubs for non-macOS targets (Linux, `wasm32-unknown-unknown`)
//! so the workspace builds and checks cleanly everywhere while Metal execution
//! remains macOS-only.

use crate::{DeviceInfo, Error};
use std::marker::PhantomData;

pub struct MetalContext {
    info: DeviceInfo,
}

pub struct Pipeline {
    pub max_threads: u32,
    pub simd_width: u32,
}

pub struct MetalBuffer {
    bytes: Vec<u8>,
}

pub struct CommandBatch<'ctx> {
    _owner: PhantomData<&'ctx MetalContext>,
}

impl MetalContext {
    pub fn with_source(_source: &str) -> Result<Self, Error> {
        Err(Error::UnsupportedTarget)
    }

    pub fn info(&self) -> &DeviceInfo {
        &self.info
    }

    pub fn load_pipeline(&self, _name: &str) -> Result<Pipeline, Error> {
        Err(Error::UnsupportedTarget)
    }

    pub fn alloc_buffer(&self, _bytes: usize) -> Result<MetalBuffer, Error> {
        Err(Error::UnsupportedTarget)
    }

    pub fn alloc_typed<T: Copy>(&self, _count: usize) -> Result<MetalBuffer, Error> {
        Err(Error::UnsupportedTarget)
    }

    pub fn upload_slice<T: Copy>(&self, _items: &[T]) -> Result<MetalBuffer, Error> {
        Err(Error::UnsupportedTarget)
    }

    pub fn begin_batch(&self) -> Result<CommandBatch<'_>, Error> {
        Err(Error::UnsupportedTarget)
    }
}

impl MetalBuffer {
    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        &mut self.bytes
    }

    pub fn as_slice<T: Copy>(&self) -> &[T] {
        &[]
    }

    pub fn as_slice_mut<T: Copy>(&mut self) -> &mut [T] {
        &mut []
    }
}

impl CommandBatch<'_> {
    pub fn set_pipeline(&mut self, _pipeline: &Pipeline) {}

    pub fn set_buffer(&mut self, _index: u32, _buffer: &MetalBuffer, _offset: usize) {}

    pub fn set_bytes<T: Copy>(&mut self, _index: u32, _value: &T) {}

    pub fn memory_barrier(&mut self) {}

    pub fn dispatch(&mut self, _grid: [u32; 3], _threadgroup: [u32; 3]) {}

    pub fn dispatch_indirect(
        &mut self,
        _indirect_buffer: &MetalBuffer,
        _offset: usize,
        _threadgroup: [u32; 3],
    ) {
    }

    pub fn commit_and_wait(self) -> Result<f64, Error> {
        Err(Error::UnsupportedTarget)
    }
}
