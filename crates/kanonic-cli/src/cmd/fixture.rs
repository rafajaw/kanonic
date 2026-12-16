//! Writes the synthetic K3.1-architecture test checkpoint.
//!
//! ```text
//! kanonic-tools fixture <seed> <out-dir>
//!   exit 0  the fixture is written
//!   exit 2  anything but TWO arguments, an argument that starts with `--` (this tool takes no flag), or a seed that
//!           is not an unsigned integer: nothing is written
//!   An output that cannot be written stops it with a panic (exit 101): it runs on its operator's own files.
//! ```
pub fn main() {
    let a: Vec<String> = crate::args().skip(1).collect();
    let (seed, out) = match a.as_slice() {
        [s, o] if !s.starts_with("--") && !o.starts_with("--") => (s, std::path::PathBuf::from(o)),
        _ => {
            eprintln!("usage: kanonic-tools fixture <seed> <out-dir> (TWO arguments and no flag; got {} argument(s))", a.len());
            std::process::exit(2);
        }
    };
    let Ok(seed) = seed.parse::<u64>() else {
        eprintln!("kanonic-tools fixture: the seed `{seed}` is not an unsigned integer");
        std::process::exit(2);
    };
    kanonic_fixture::write_fixture(seed, &out).expect("write the fixture");
    println!("fixture seed {seed} written to {}", out.display());
}
