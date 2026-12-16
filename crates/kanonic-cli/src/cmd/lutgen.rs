//! Writes the eight spec tables, computed exactly (`kanonic_lutgen`), as little-endian blobs into a directory.
//!
//! ```text
//! kanonic-tools lutgen <out-dir>
//!   exit 0  the tables are written
//!   exit 2  anything but ONE argument, or an argument that starts with `--` (this tool takes no flag): nothing is
//!           written
//!   An output that cannot be written stops it with a panic (exit 101): it runs on its operator's own files.
//! ```
pub fn main() {
    let a: Vec<String> = crate::args().skip(1).collect();
    let out = match a.as_slice() {
        [out] if !out.starts_with("--") => out,
        _ => {
            eprintln!("usage: kanonic-tools lutgen <out-dir> (ONE argument, the directory the eight tables are written into, and no flag; got {} argument(s))", a.len());
            std::process::exit(2);
        }
    };
    std::fs::create_dir_all(out).expect("create the output directory");
    for (name, bytes) in kanonic_lutgen::all_tables() {
        std::fs::write(format!("{out}/{name}"), &bytes).expect("write a table");
        println!("{name}: {} bytes", bytes.len());
    }
}
