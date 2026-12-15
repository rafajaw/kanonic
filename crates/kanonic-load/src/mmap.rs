//! One read-only mapping of a whole file, through our own declaration of
//! `mmap` and `munmap` (unix), the way the CUDA driver is reached. The routed experts' packed bytes are read through it
//! straight from the page cache: no copy and no fresh allocation per tensor.
//!
//! The one hazard a mapping adds: if the file is truncated while mapped, touching the lost pages kills the process
//! (SIGBUS). Bytes changed under the mapping read as changed, as a read at the moment of use already would.

/// A read-only, private mapping of a whole file, unmapped on drop.
pub struct Mmap {
    ptr: *const u8,
    len: usize,
}

// SAFETY: the mapping is read-only (`PROT_READ`) and nothing writes through it, so shared `&[u8]` views of it may be
// read from any thread, and the owner may move between threads.
unsafe impl Send for Mmap {}
unsafe impl Sync for Mmap {}

#[cfg(unix)]
mod sys {
    use std::os::raw::{c_int, c_void};
    extern "C" {
        pub fn mmap(addr: *mut c_void, len: usize, prot: c_int, flags: c_int, fd: c_int, offset: i64) -> *mut c_void;
        pub fn munmap(addr: *mut c_void, len: usize) -> c_int;
    }
    pub const PROT_READ: c_int = 1;
    pub const MAP_PRIVATE: c_int = 2;
}

impl Mmap {
    /// Map all of `file`, read-only.
    #[cfg(unix)]
    pub fn map(file: &std::fs::File) -> crate::Result<Mmap> {
        use std::os::unix::io::AsRawFd;
        let len = file.metadata().map_err(|e| format!("mmap: {e}"))?.len() as usize;
        if len == 0 {
            return Err("mmap: an empty file cannot be mapped".to_string());
        }
        // SAFETY: a new read-only private mapping of `len` bytes of an open file at offset 0; the result is checked
        // against MAP_FAILED (-1) before use.
        let p = unsafe { sys::mmap(std::ptr::null_mut(), len, sys::PROT_READ, sys::MAP_PRIVATE, file.as_raw_fd(), 0) };
        if p as isize == -1 {
            return Err(format!("mmap: {}", std::io::Error::last_os_error()));
        }
        Ok(Mmap { ptr: p as *const u8, len })
    }

    /// Not available off unix: the caller reads instead.
    #[cfg(not(unix))]
    pub fn map(_file: &std::fs::File) -> crate::Result<Mmap> {
        Err("mmap: not available on this platform".to_string())
    }

    /// The mapped bytes.
    pub fn bytes(&self) -> &[u8] {
        // SAFETY: `ptr .. ptr + len` is a live mapping owned by `self`, read-only for its whole life.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Drop for Mmap {
    fn drop(&mut self) {
        unmap(self.ptr, self.len);
    }
}

#[cfg(unix)]
fn unmap(ptr: *const u8, len: usize) {
    // SAFETY: unmaps exactly the mapping `Mmap::map` created, once, from `Drop`.
    unsafe {
        sys::munmap(ptr as *mut std::os::raw::c_void, len);
    }
}

#[cfg(not(unix))]
fn unmap(_ptr: *const u8, _len: usize) {}

impl std::fmt::Debug for Mmap {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Mmap({} bytes)", self.len)
    }
}

#[cfg(test)]
mod tests {
    use super::Mmap;

    /// The mapping reads back exactly the file's bytes.
    #[test]
    fn a_mapping_reads_the_files_bytes() {
        let path = std::env::temp_dir().join(format!("kanonic-mmap-test-{}.bin", std::process::id()));
        let data: Vec<u8> = (0..100_003u32).map(|i| (i.wrapping_mul(2654435761) >> 24) as u8).collect();
        std::fs::write(&path, &data).expect("write the test file");
        let m = Mmap::map(&std::fs::File::open(&path).expect("open")).expect("map");
        assert_eq!(m.len(), data.len());
        assert_eq!(m.bytes(), &data[..]);
        drop(m);
        std::fs::remove_file(&path).expect("remove the test file");
    }
}
