#![expect(
    unsafe_code,
    reason = "C FFI declarations for Apple Metal Objective-C bridge"
)]

use std::ffi::{c_char, c_void};

#[repr(C)]
pub(crate) struct RawContext {
    pub device: *mut c_void,
    pub queue: *mut c_void,
    pub library: *mut c_void,
}

#[repr(C)]
pub(crate) struct RawDeviceInfo {
    pub recommended_working_set: u64,
    pub max_buffer_length: u64,
    pub has_unified_memory: u32,
    pub name: [c_char; 128],
}

#[repr(C)]
pub(crate) struct RawBatch {
    pub cmd_buf: *mut c_void,
    pub encoder: *mut c_void,
}

#[repr(C)]
pub(crate) struct RawTiming {
    pub gpu_seconds: f64,
    pub status: i32,
}

unsafe extern "C" {
    pub(crate) fn fusor_metal_init(
        metal_source: *const c_char,
        source_len: usize,
        out_ctx: *mut RawContext,
        out_info: *mut RawDeviceInfo,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> i32;
    pub(crate) fn fusor_metal_destroy(ctx: *mut RawContext);
    pub(crate) fn fusor_metal_pipeline(
        ctx: *const RawContext,
        fn_name: *const c_char,
        out_max_threads: *mut u32,
        out_simd_width: *mut u32,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> *mut c_void;
    pub(crate) fn fusor_metal_release(handle: *mut c_void);
    pub(crate) fn fusor_metal_buffer_alloc(
        ctx: *const RawContext,
        len: usize,
        out_ptr: *mut *mut c_void,
    ) -> *mut c_void;
    pub(crate) fn fusor_metal_batch_begin(ctx: *const RawContext, out_batch: *mut RawBatch) -> i32;
    pub(crate) fn fusor_metal_batch_set_pipeline(batch: *const RawBatch, pso_handle: *mut c_void);
    pub(crate) fn fusor_metal_batch_set_buffer(
        batch: *const RawBatch,
        buf_handle: *mut c_void,
        offset: usize,
        index: u32,
    );
    pub(crate) fn fusor_metal_batch_set_bytes(
        batch: *const RawBatch,
        data: *const c_void,
        len: usize,
        index: u32,
    );
    pub(crate) fn fusor_metal_batch_memory_barrier(batch: *const RawBatch);
    pub(crate) fn fusor_metal_batch_dispatch(
        batch: *const RawBatch,
        grid_x: u32,
        grid_y: u32,
        grid_z: u32,
        tg_x: u32,
        tg_y: u32,
        tg_z: u32,
    );
    pub(crate) fn fusor_metal_batch_dispatch_indirect(
        batch: *const RawBatch,
        indirect_buf_handle: *mut c_void,
        indirect_offset: usize,
        tg_x: u32,
        tg_y: u32,
        tg_z: u32,
    );
    pub(crate) fn fusor_metal_batch_commit_wait(batch: *mut RawBatch) -> RawTiming;
}
