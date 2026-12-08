//! Read-only memory-mapped file backing `.safetensors` checkpoints.
//! Uses `libc::mmap` on Unix targets and returns `UnsupportedTarget` elsewhere.

#![cfg_attr(
    unix,
    expect(
        unsafe_code,
        reason = "Zero-copy read-only mmap for multi-GB safetensors checkpoints"
    )
)]

use crate::Error;
use std::path::Path;

#[cfg(unix)]
pub struct MappedFile {
    ptr: std::ptr::NonNull<u8>,
    len: usize,
}

#[cfg(unix)]
// SAFETY: Read-only mmap backed by an immutable file mapping is safe to transfer.
unsafe impl Send for MappedFile {}
#[cfg(unix)]
// SAFETY: Read-only mmap backed by an immutable file mapping is safe to read concurrently.
unsafe impl Sync for MappedFile {}

#[cfg(unix)]
impl Drop for MappedFile {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` and `self.len` came from `libc::mmap` in `MappedFile::open`.
        unsafe {
            libc::munmap(self.ptr.as_ptr().cast::<libc::c_void>(), self.len);
        }
    }
}

#[cfg(unix)]
impl MappedFile {
    pub fn open(path: &Path) -> Result<Self, Error> {
        use std::fs::File;
        use std::os::fd::AsRawFd;

        let file = File::open(path).map_err(|source| Error::io(path, source))?;
        let meta = file.metadata().map_err(|source| Error::io(path, source))?;
        let len = usize::try_from(meta.len())
            .map_err(|_| Error::Safetensors("file too large for address space".to_owned()))?;
        if len == 0 {
            return Err(Error::Safetensors(format!("{} is empty", path.display())));
        }
        // SAFETY: Valid open file descriptor and non-zero file length.
        let mapped = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if mapped == libc::MAP_FAILED {
            return Err(Error::io(path, std::io::Error::last_os_error()));
        }
        let ptr = std::ptr::NonNull::new(mapped.cast::<u8>())
            .ok_or_else(|| Error::Safetensors("mmap returned null".to_owned()))?;
        Ok(Self { ptr, len })
    }

    pub fn as_bytes(&self) -> &[u8] {
        // SAFETY: `self.ptr` points to `self.len` valid read-only bytes for `self`'s lifetime.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
}

#[cfg(not(unix))]
pub struct MappedFile {
    bytes: Vec<u8>,
}

#[cfg(not(unix))]
impl MappedFile {
    pub fn open(_path: &Path) -> Result<Self, Error> {
        Err(Error::Metal(metal::Error::UnsupportedTarget))
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }
}
