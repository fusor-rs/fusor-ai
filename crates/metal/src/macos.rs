#![expect(
    unsafe_code,
    reason = "Safe Rust wrappers over Apple Metal ARC handles and shared unified-memory buffers"
)]

use crate::ffi::{RawBatch, RawContext, RawDeviceInfo};
use crate::{DeviceInfo, Error};
use std::ffi::{CStr, CString, c_char, c_void};
use std::marker::PhantomData;
use std::mem::{align_of, size_of};
use std::ptr::{self, NonNull};
use std::slice;

const ERR_CAP: usize = 2048;

pub struct MetalContext {
    raw: RawContext,
    info: DeviceInfo,
}

// SAFETY: Metal device, command queue, and compiled MTLLibrary are thread-safe
// per Apple's Metal framework specification.
unsafe impl Send for MetalContext {}
// SAFETY: Shared references only allocate buffers, compile immutable pipelines,
// or open independent command buffers on the thread-safe command queue.
unsafe impl Sync for MetalContext {}

pub struct Pipeline {
    handle: NonNull<c_void>,
    pub max_threads: u32,
    pub simd_width: u32,
}

// SAFETY: Compiled MTLComputePipelineState objects are immutable and thread-safe.
unsafe impl Send for Pipeline {}
// SAFETY: Compiled MTLComputePipelineState objects are immutable and thread-safe.
unsafe impl Sync for Pipeline {}

impl Drop for Pipeline {
    fn drop(&mut self) {
        // SAFETY: `self.handle` is a retained Objective-C object from `fusor_metal_pipeline`.
        unsafe { crate::ffi::fusor_metal_release(self.handle.as_ptr()) };
    }
}

impl MetalContext {
    pub fn with_source(source: &str) -> Result<Self, Error> {
        let mut raw = RawContext {
            device: ptr::null_mut(),
            queue: ptr::null_mut(),
            library: ptr::null_mut(),
        };
        let mut raw_info = RawDeviceInfo {
            recommended_working_set: 0,
            max_buffer_length: 0,
            has_unified_memory: 0,
            name: [0; 128],
        };
        let mut err_buf = [0 as c_char; ERR_CAP];
        // SAFETY: `source` is valid UTF-8 for `source.len()` bytes and all out-pointers are valid.
        let status = unsafe {
            crate::ffi::fusor_metal_init(
                source.as_ptr().cast::<c_char>(),
                source.len(),
                &mut raw,
                &mut raw_info,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if status != 0 {
            return Err(Error::Metal(read_c_string(&err_buf)));
        }
        let info = DeviceInfo {
            name: read_c_string(&raw_info.name),
            recommended_working_set: raw_info.recommended_working_set,
            max_buffer_length: raw_info.max_buffer_length,
            has_unified_memory: raw_info.has_unified_memory != 0,
        };
        Ok(Self { raw, info })
    }

    pub fn info(&self) -> &DeviceInfo {
        &self.info
    }

    pub fn load_pipeline(&self, name: &str) -> Result<Pipeline, Error> {
        let c_name = CString::new(name).map_err(|error| Error::Metal(error.to_string()))?;
        let mut max_threads = 0u32;
        let mut simd_width = 0u32;
        let mut err_buf = [0 as c_char; ERR_CAP];
        // SAFETY: `self.raw` is a live Metal context and all pointers are valid.
        let handle = unsafe {
            crate::ffi::fusor_metal_pipeline(
                &self.raw,
                c_name.as_ptr(),
                &mut max_threads,
                &mut simd_width,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        let Some(handle) = NonNull::new(handle) else {
            return Err(Error::Metal(read_c_string(&err_buf)));
        };
        Ok(Pipeline {
            handle,
            max_threads,
            simd_width,
        })
    }

    pub fn alloc_buffer(&self, bytes: usize) -> Result<MetalBuffer, Error> {
        let mut contents = ptr::null_mut();
        // SAFETY: `self.raw` is a live Metal context and `contents` is a valid out-pointer.
        let handle =
            unsafe { crate::ffi::fusor_metal_buffer_alloc(&self.raw, bytes, &mut contents) };
        let Some(handle) = NonNull::new(handle) else {
            return Err(Error::Allocation(bytes));
        };
        let Some(ptr) = NonNull::new(contents.cast::<u8>()) else {
            // SAFETY: `handle` was just returned retained by `fusor_metal_buffer_alloc`.
            unsafe { crate::ffi::fusor_metal_release(handle.as_ptr()) };
            return Err(Error::Allocation(bytes));
        };
        Ok(MetalBuffer {
            handle,
            ptr,
            len: bytes,
        })
    }

    pub fn alloc_typed<T: Copy>(&self, count: usize) -> Result<MetalBuffer, Error> {
        let bytes = count
            .checked_mul(size_of::<T>())
            .ok_or(Error::Allocation(usize::MAX))?;
        let mut buffer = self.alloc_buffer(bytes)?;
        buffer.as_bytes_mut().fill(0);
        Ok(buffer)
    }

    pub fn upload_slice<T: Copy>(&self, items: &[T]) -> Result<MetalBuffer, Error> {
        let bytes = std::mem::size_of_val(items);
        let mut buffer = self.alloc_buffer(bytes)?;
        if bytes > 0 {
            // SAFETY: `items` is contiguous POD data of `bytes` bytes; `buffer` has `bytes` capacity.
            let src = unsafe { slice::from_raw_parts(items.as_ptr().cast::<u8>(), bytes) };
            buffer.as_bytes_mut().copy_from_slice(src);
        }
        Ok(buffer)
    }

    pub fn begin_batch(&self) -> Result<CommandBatch<'_>, Error> {
        let mut raw = RawBatch {
            cmd_buf: ptr::null_mut(),
            encoder: ptr::null_mut(),
        };
        // SAFETY: `self.raw` is a valid live Metal context.
        let status = unsafe { crate::ffi::fusor_metal_batch_begin(&self.raw, &mut raw) };
        if status != 0 {
            return Err(Error::Metal(format!(
                "command batch creation failed ({status})"
            )));
        }
        Ok(CommandBatch {
            raw,
            committed: false,
            _owner: PhantomData,
        })
    }
}

impl Drop for MetalContext {
    fn drop(&mut self) {
        // SAFETY: `self.raw` was initialized by `fusor_metal_init` and is destroyed once.
        unsafe { crate::ffi::fusor_metal_destroy(&mut self.raw) };
    }
}

pub struct MetalBuffer {
    handle: NonNull<c_void>,
    ptr: NonNull<u8>,
    len: usize,
}

// SAFETY: Shared-mode Metal buffers expose host-coherent unified memory;
// synchronization with GPU work happens at command batch boundaries.
unsafe impl Send for MetalBuffer {}
// SAFETY: Shared-mode Metal buffers are safe to read across threads when no GPU writer runs.
unsafe impl Sync for MetalBuffer {}

impl MetalBuffer {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn as_bytes(&self) -> &[u8] {
        if self.len == 0 {
            return &[];
        }
        // SAFETY: `self.ptr` points to `self.len` valid bytes owned by the Metal buffer.
        unsafe { slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        if self.len == 0 {
            return &mut [];
        }
        // SAFETY: Exclusive `&mut self` guarantees no concurrent access to the shared buffer.
        unsafe { slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }

    pub fn as_slice<T: Copy>(&self) -> &[T] {
        assert_eq!(
            self.ptr.as_ptr() as usize % align_of::<T>(),
            0,
            "Metal buffer alignment must satisfy T"
        );
        let count = self.len / size_of::<T>();
        if count == 0 {
            return &[];
        }
        // SAFETY: Alignment is verified above, `count * size_of::<T>() <= self.len`, and `T: Copy`.
        unsafe { slice::from_raw_parts(self.ptr.as_ptr().cast::<T>(), count) }
    }

    pub fn as_slice_mut<T: Copy>(&mut self) -> &mut [T] {
        assert_eq!(
            self.ptr.as_ptr() as usize % align_of::<T>(),
            0,
            "Metal buffer alignment must satisfy T"
        );
        let count = self.len / size_of::<T>();
        if count == 0 {
            return &mut [];
        }
        // SAFETY: Alignment verified and `&mut self` ensures exclusive access.
        unsafe { slice::from_raw_parts_mut(self.ptr.as_ptr().cast::<T>(), count) }
    }
}

impl Drop for MetalBuffer {
    fn drop(&mut self) {
        // SAFETY: `self.handle` is a retained `MTLBuffer` from `fusor_metal_buffer_alloc`.
        unsafe { crate::ffi::fusor_metal_release(self.handle.as_ptr()) };
    }
}

pub struct CommandBatch<'ctx> {
    raw: RawBatch,
    committed: bool,
    _owner: PhantomData<&'ctx MetalContext>,
}

impl CommandBatch<'_> {
    pub fn set_pipeline(&mut self, pipeline: &Pipeline) {
        // SAFETY: `self.raw` is an active compute encoder and `pipeline.handle` is valid.
        unsafe { crate::ffi::fusor_metal_batch_set_pipeline(&self.raw, pipeline.handle.as_ptr()) };
    }

    pub fn set_buffer(&mut self, index: u32, buffer: &MetalBuffer, offset: usize) {
        // SAFETY: `self.raw` is active and `buffer.handle` stays alive until commit_wait finishes.
        unsafe {
            crate::ffi::fusor_metal_batch_set_buffer(
                &self.raw,
                buffer.handle.as_ptr(),
                offset,
                index,
            );
        }
    }

    pub fn set_bytes<T: Copy>(&mut self, index: u32, value: &T) {
        // SAFETY: Metal copies `size_of::<T>()` inline bytes into the command buffer immediately.
        unsafe {
            crate::ffi::fusor_metal_batch_set_bytes(
                &self.raw,
                ptr::from_ref(value).cast::<c_void>(),
                size_of::<T>(),
                index,
            );
        }
    }

    pub fn memory_barrier(&mut self) {
        // SAFETY: `self.raw` is an active compute command encoder.
        unsafe { crate::ffi::fusor_metal_batch_memory_barrier(&self.raw) };
    }

    pub fn dispatch(&mut self, grid: [u32; 3], threadgroup: [u32; 3]) {
        // SAFETY: `self.raw` is active with pipeline and buffers bound by caller.
        unsafe {
            crate::ffi::fusor_metal_batch_dispatch(
                &self.raw,
                grid[0],
                grid[1],
                grid[2],
                threadgroup[0],
                threadgroup[1],
                threadgroup[2],
            );
        }
    }

    pub fn dispatch_indirect(
        &mut self,
        indirect_buffer: &MetalBuffer,
        offset: usize,
        threadgroup: [u32; 3],
    ) {
        assert_eq!(
            offset % 4,
            0,
            "Metal indirect dispatch offset must be 4-byte aligned"
        );
        assert!(
            offset + 12 <= indirect_buffer.len,
            "Metal indirect buffer too small for 3x u32 grid arguments"
        );
        // SAFETY: `self.raw` is active and `indirect_buffer` has >= 12 bytes at 4-byte align.
        unsafe {
            crate::ffi::fusor_metal_batch_dispatch_indirect(
                &self.raw,
                indirect_buffer.handle.as_ptr(),
                offset,
                threadgroup[0],
                threadgroup[1],
                threadgroup[2],
            );
        }
    }

    /// Commits the encoded command buffer, waits for GPU completion, and
    /// returns hardware GPU execution time in seconds.
    pub fn commit_and_wait(mut self) -> Result<f64, Error> {
        self.committed = true;
        // SAFETY: Consumes `self.raw` once; encoder/command buffer are released inside C bridge.
        let timing = unsafe { crate::ffi::fusor_metal_batch_commit_wait(&mut self.raw) };
        if timing.status != 0 {
            return Err(Error::GpuExecution(timing.status));
        }
        Ok(timing.gpu_seconds)
    }
}

impl Drop for CommandBatch<'_> {
    fn drop(&mut self) {
        if !self.committed {
            // SAFETY: Ends and releases any uncommitted encoder/command buffer cleanly.
            let _timing = unsafe { crate::ffi::fusor_metal_batch_commit_wait(&mut self.raw) };
        }
    }
}

fn read_c_string(buffer: &[c_char]) -> String {
    // SAFETY: `bridge.m` always NUL-terminates via `snprintf`.
    let cstr = unsafe { CStr::from_ptr(buffer.as_ptr()) };
    cstr.to_string_lossy().into_owned()
}
