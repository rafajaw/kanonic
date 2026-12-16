//! **A checkpoint's files, read by byte range.** The loader reaches a checkpoint's bytes only through
//! [`CheckpointFiles`]:
//! - [`Dir`] is a local directory, trusted as it is (the claim path, and a referee that keeps the checkpoint);
//! - a referee that keeps no weights reads through `kanonic_commit::VerifiedFiles`, which fetches each range from
//!   untrusted sources and checks every byte against the committed hashes before the loader sees it.
//!
//! A file with a local path ([`CheckpointFiles::local_path`]) is opened and mapped exactly as before.

use std::io::{Read, Seek, SeekFrom};
use std::path::PathBuf;

/// The loader's only way to a checkpoint's bytes.
pub trait CheckpointFiles: Send + Sync {
    /// Whether the checkpoint has this file.
    fn has(&self, file: &str) -> bool;
    /// The file's length in bytes.
    fn len(&self, file: &str) -> crate::Result<u64>;
    /// Bytes `[start, start + len)` of the file, exactly.
    fn read(&self, file: &str, start: u64, len: u64) -> crate::Result<Vec<u8>>;
    /// The file's path when its bytes ARE a local file the reader trusts, so it may be opened and mapped in place.
    /// `None` for fetched bytes.
    fn local_path(&self, _file: &str) -> Option<PathBuf> {
        None
    }
}

/// A local checkpoint directory, trusted as it is.
pub struct Dir(pub PathBuf);

/// A path's metadata when it is a REGULAR file (a named pipe would block `File::open` until a writer appears).
fn check_regular_file(path: &std::path::Path) -> crate::Result<std::fs::Metadata> {
    let m = std::fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if !m.is_file() {
        return Err(format!("{}: not a regular file (a pipe, a device or a directory is never read)", path.display()));
    }
    Ok(m)
}

impl CheckpointFiles for Dir {
    fn has(&self, file: &str) -> bool {
        self.0.join(file).exists()
    }

    fn len(&self, file: &str) -> crate::Result<u64> {
        let path = self.0.join(file);
        check_regular_file(&path).map(|m| m.len())
    }

    fn read(&self, file: &str, start: u64, len: u64) -> crate::Result<Vec<u8>> {
        let path = self.0.join(file);
        check_regular_file(&path)?;
        let mut f = std::fs::File::open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        f.seek(SeekFrom::Start(start)).map_err(|e| format!("{}: seek to {start}: {e}", path.display()))?;
        let mut buf = vec![0u8; usize::try_from(len).map_err(|_| format!("{}: a {len}-byte read", path.display()))?];
        f.read_exact(&mut buf).map_err(|e| format!("{}: {len} bytes at {start}: {e}", path.display()))?;
        Ok(buf)
    }

    fn local_path(&self, file: &str) -> Option<PathBuf> {
        Some(self.0.join(file))
    }
}

/// **The referee could not rule**: no source served a byte range of the committed weights so that it
/// checked against the committed hashes. It is a failure of the referee's own sources, never of the evidence: the
/// reader unwinds with this payload (`std::panic::panic_any`), the referee returns it typed by this payload's type
/// (`RefereeFailure::Unavailable` in `kanonic-dispute`), and the game is unchanged. The string names the file, the
/// range and what each source did.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Unavailable(pub String);

#[cfg(test)]
mod tests {
    use super::*;

    /// **A named pipe in a checkpoint directory is refused, never opened** (`File::open` on one blocks until a
    /// writer appears). The read runs on a thread with a deadline, so a hang fails the test instead of hanging it.
    #[test]
    fn a_pipe_in_a_checkpoint_directory_is_refused_never_opened() {
        let dir = std::env::temp_dir().join(format!("kanonic-load-pipes-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let pipe = dir.join("config.json");
        let _ = std::fs::remove_file(&pipe);
        assert!(std::process::Command::new("mkfifo").arg(&pipe).status().expect("mkfifo runs").success(), "the premise: a pipe");
        let (tx, rx) = std::sync::mpsc::channel();
        let d = dir.clone();
        std::thread::spawn(move || {
            let files = Dir(d);
            let _ = tx.send((files.len("config.json"), files.read("config.json", 0, 0)));
        });
        let (len, read) = rx.recv_timeout(std::time::Duration::from_secs(30)).expect("HUNG: a read waited on the pipe");
        assert!(len.as_ref().is_err_and(|e| e.contains("not a regular file")), "the length of a pipe: {len:?}");
        assert!(read.as_ref().is_err_and(|e| e.contains("not a regular file")), "a read of a pipe: {read:?}");
        std::fs::remove_dir_all(&dir).expect("remove");
    }
}
