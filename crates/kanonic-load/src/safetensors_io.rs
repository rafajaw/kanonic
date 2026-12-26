//! Dependency-free safetensors reader.
//!
//! Format: 8-byte little-endian header length `n`, then `n` bytes of JSON
//! mapping tensor name -> {dtype, shape, data_offsets: [begin, end]} (offsets
//! relative to the byte after the header), plus optional `__metadata__`.
//!
//! Only the dtypes K3-Q can encounter are supported: F32, BF16, F16, and U8
//! (the packed MXFP4 codes and E8M0 scales of the routed experts, spec §3.3). Tensor data is read on demand
//! (seek + read), so a large shard is read one tensor at a time and is never fully resident. A file is opened from a
//! local path ([`SafeTensorsFile::open`]) or by name through a checkpoint's files ([`SafeTensorsFile::open_in`]): a
//! file with no local path (fetched, checked bytes) is read by byte range, and is never mapped.

use serde_json::Value;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::Arc;

use crate::bf16::{f16_to_f32_bits, f32_to_bf16};
use crate::files::CheckpointFiles;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dtype {
    F32,
    BF16,
    F16,
    /// Packed bytes: the K3 experts' `weight_packed` (two E2M1 nibbles per
    /// byte) and `weight_scale` (one E8M0 byte per 32-block).
    U8,
}

impl Dtype {
    pub fn byte_width(self) -> usize {
        match self {
            Dtype::F32 => 4,
            Dtype::BF16 | Dtype::F16 => 2,
            Dtype::U8 => 1,
        }
    }
}

#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    /// Byte range relative to the start of the data section.
    pub begin: u64,
    pub end: u64,
}

impl TensorInfo {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}

pub struct SafeTensorsFile {
    backing: Backing,
    data_start: u64,
    tensors: BTreeMap<String, TensorInfo>,
}

/// Where a file's bytes come from: a local file (read in place, mappable), or a checkpoint's files by range.
enum Backing {
    Local(File),
    Ranged { files: Arc<dyn CheckpointFiles>, name: String },
}

impl Backing {
    /// Bytes `[offset, offset + len)`; `what` names the read in an error.
    fn read_at(&mut self, offset: u64, len: u64, what: &str) -> crate::Result<Vec<u8>> {
        match self {
            Backing::Local(file) => {
                let mut buf = vec![0u8; len as usize];
                file.seek(SeekFrom::Start(offset)).map_err(|e| format!("safetensors: seek failed for {what}: {e}"))?;
                file.read_exact(&mut buf).map_err(|e| format!("safetensors: read failed for {what}: {e}"))?;
                Ok(buf)
            }
            Backing::Ranged { files, name } => files.read(name, offset, len).map_err(|e| format!("safetensors: read failed for {what}: {e}")),
        }
    }
}

impl SafeTensorsFile {
    pub fn open(path: &Path) -> crate::Result<SafeTensorsFile> {
        let file =
            File::open(path).map_err(|e| format!("safetensors: cannot open {}: {e}", path.display()))?;
        Self::from_backing(Backing::Local(file))
    }

    /// The file `name` of a checkpoint's files: opened in place when it has a local path, else read by range.
    pub fn open_in(files: &Arc<dyn CheckpointFiles>, name: &str) -> crate::Result<SafeTensorsFile> {
        match files.local_path(name) {
            Some(path) => Self::open(&path),
            None => Self::from_backing(Backing::Ranged { files: Arc::clone(files), name: name.to_string() }),
        }
    }

    fn from_backing(mut backing: Backing) -> crate::Result<SafeTensorsFile> {
        let len8 = backing.read_at(0, 8, "the header length").map_err(|e| format!("safetensors: short read of header length: {e}"))?;
        let hlen = u64::from_le_bytes(len8.try_into().expect("8 bytes"));
        if hlen > 100 * 1024 * 1024 {
            return Err(format!("safetensors: implausible header length {hlen}"));
        }
        let hjson = backing.read_at(8, hlen, "the header").map_err(|e| format!("safetensors: short read of header: {e}"))?;
        let header: Value = serde_json::from_slice(&hjson)
            .map_err(|e| format!("safetensors: header is not valid JSON: {e}"))?;
        let obj = header
            .as_object()
            .ok_or_else(|| "safetensors: header is not a JSON object".to_string())?;

        let mut tensors = BTreeMap::new();
        for (name, v) in obj {
            if name == "__metadata__" {
                continue;
            }
            let dtype = match v.get("dtype").and_then(Value::as_str) {
                Some("F32") => Dtype::F32,
                Some("BF16") => Dtype::BF16,
                Some("F16") => Dtype::F16,
                Some("U8") => Dtype::U8,
                Some(other) => {
                    return Err(format!("safetensors: tensor `{name}` has unsupported dtype {other}"))
                }
                None => return Err(format!("safetensors: tensor `{name}` missing dtype")),
            };
            let shape: Vec<usize> = v
                .get("shape")
                .and_then(Value::as_array)
                .ok_or_else(|| format!("safetensors: tensor `{name}` missing shape"))?
                .iter()
                .map(|e| e.as_u64().map(|x| x as usize))
                .collect::<Option<_>>()
                .ok_or_else(|| format!("safetensors: tensor `{name}` has non-integer shape"))?;
            let offs = v
                .get("data_offsets")
                .and_then(Value::as_array)
                .ok_or_else(|| format!("safetensors: tensor `{name}` missing data_offsets"))?;
            let begin = offs.first().and_then(Value::as_u64).ok_or("bad data_offsets")?;
            let end = offs.get(1).and_then(Value::as_u64).ok_or("bad data_offsets")?;
            let numel: usize = shape.iter().product();
            if (end - begin) as usize != numel * dtype.byte_width() {
                return Err(format!(
                    "safetensors: tensor `{name}` byte span {} does not match shape {:?} x dtype",
                    end - begin,
                    shape
                ));
            }
            tensors.insert(name.clone(), TensorInfo { dtype, shape, begin, end });
        }

        Ok(SafeTensorsFile { backing, data_start: 8 + hlen, tensors })
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    pub fn info(&self, name: &str) -> crate::Result<&TensorInfo> {
        self.tensors
            .get(name)
            .ok_or_else(|| format!("safetensors: no tensor named `{name}`"))
    }

    /// The tensor's bytes exactly as stored (any dtype).
    /// The absolute byte range of `name`'s data in the file, beside its info: where a mapping of the whole file holds it.
    pub fn byte_range(&self, name: &str) -> crate::Result<(TensorInfo, std::ops::Range<usize>)> {
        let info = self.info(name)?.clone();
        let range = (self.data_start + info.begin) as usize..(self.data_start + info.end) as usize;
        Ok((info, range))
    }

    /// A read-only mapping of the whole file (`crate::mmap`). A file read by range has none.
    pub fn map(&self) -> crate::Result<crate::mmap::Mmap> {
        match &self.backing {
            Backing::Local(file) => crate::mmap::Mmap::map(file),
            Backing::Ranged { name, .. } => Err(format!("safetensors: `{name}` is read by range, not mapped")),
        }
    }

    pub fn read_raw(&mut self, name: &str) -> crate::Result<(TensorInfo, Vec<u8>)> {
        let info = self.info(name)?.clone();
        let buf = self.backing.read_at(self.data_start + info.begin, info.end - info.begin, &format!("`{name}`"))?;
        Ok((info, buf))
    }

    /// Tensor as bf16 words on the §3.3 rule: BF16 passes through untouched;
    /// F32 converts by RNE; F16 widens exactly to f32 then converts by RNE
    /// (binary16 -> binary32 is exact, so this is a single rounding).
    pub fn read_as_bf16(&mut self, name: &str) -> crate::Result<(TensorInfo, Vec<u16>)> {
        let (info, raw) = self.read_raw(name)?;
        let words = bf16_words(info.dtype, &raw, name)?;
        Ok((info, words))
    }

    /// The rows of the 2-D tensor `name` as bf16 words, by [`Self::read_as_bf16`]'s rule, in row order: `each` is given
    /// one or more whole rows at a time, so no caller needs the whole tensor's words in memory. The file is read in
    /// pieces that end at multiples of `piece` bytes of the FILE: where the provider reads in groups whose size divides
    /// `piece`, no group is read twice. The pieces are read to the end whatever `each` does with them, so a file that
    /// cannot be read is this function's error, as it is [`Self::read_as_bf16`]'s.
    pub fn read_rows_as_bf16(&mut self, name: &str, piece: u64, mut each: impl FnMut(&[u16])) -> crate::Result<TensorInfo> {
        let info = self.info(name)?.clone();
        let [_, cols] = info.shape[..] else {
            return Err(format!("safetensors: `{name}` is not 2-D: {:?}", info.shape));
        };
        let row = cols * info.dtype.byte_width();
        if row == 0 || piece == 0 {
            return Err(format!("safetensors: `{name}` has no bytes to read by rows, or a piece of 0 bytes"));
        }
        let (mut at, end) = (self.data_start + info.begin, self.data_start + info.end);
        // The row a piece ends inside: its bytes so far, less than one row.
        let mut held: Vec<u8> = Vec::with_capacity(row);
        while at < end {
            let to = ((at / piece + 1) * piece).min(end);
            let read = self.backing.read_at(at, to - at, &format!("`{name}`"))?;
            at = to;
            let mut rest = &read[..];
            if !held.is_empty() {
                let (a, b) = rest.split_at(rest.len().min(row - held.len()));
                held.extend_from_slice(a);
                rest = b;
                if held.len() == row {
                    each(&bf16_words(info.dtype, &held, name)?);
                    held.clear();
                }
            }
            let (whole, part) = rest.split_at(rest.len() / row * row);
            if !whole.is_empty() {
                each(&bf16_words(info.dtype, whole, name)?);
            }
            held.extend_from_slice(part);
        }
        Ok(info)
    }

    /// Row `row` of the 2-D tensor `name` as bf16 words, by [`Self::read_as_bf16`]'s rule, reading that row's bytes
    /// alone (a referee that reads one embedding row).
    pub fn read_row_as_bf16(&mut self, name: &str, row: usize) -> crate::Result<(TensorInfo, Vec<u16>)> {
        let info = self.info(name)?.clone();
        let [rows, cols] = info.shape[..] else {
            return Err(format!("safetensors: `{name}` is not 2-D: {:?}", info.shape));
        };
        if row >= rows {
            return Err(format!("safetensors: `{name}` has {rows} rows, not a row {row}"));
        }
        let w = info.dtype.byte_width() as u64;
        let raw = self.backing.read_at(self.data_start + info.begin + row as u64 * cols as u64 * w, cols as u64 * w, &format!("`{name}` row {row}"))?;
        let words = bf16_words(info.dtype, &raw, name)?;
        Ok((info, words))
    }
}

/// Stored bytes of dtype `dtype` as bf16 words, by the §3.3 rule ([`SafeTensorsFile::read_as_bf16`]).
fn bf16_words(dtype: Dtype, raw: &[u8], name: &str) -> crate::Result<Vec<u16>> {
    Ok(match dtype {
        Dtype::U8 => {
            return Err(format!(
                "safetensors: `{name}` is U8 (packed MXFP4), which has no bf16 reading — \
                 the loader must route it through `mxfp4_unpack`"
            ))
        }
        Dtype::BF16 => raw.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect(),
        Dtype::F32 => raw.chunks_exact(4).map(|c| f32_to_bf16(u32::from_le_bytes([c[0], c[1], c[2], c[3]]))).collect(),
        Dtype::F16 => raw.chunks_exact(2).map(|c| f32_to_bf16(f16_to_f32_bits(u16::from_le_bytes([c[0], c[1]])))).collect(),
    })
}

/// Write a NEW safetensors file holding `names` from `src`, data bytes copied
/// verbatim and a fresh header. The splitter behind the loader's index test:
/// the fixture's single file cut into shards
/// plus an index must load to the same operands as the single file.
pub fn write_subset(src: &mut SafeTensorsFile, names: &[&str], out: &Path) -> crate::Result<()> {
    use std::io::Write;
    let mut header = serde_json::Map::new();
    let mut offset: u64 = 0;
    let mut blobs: Vec<Vec<u8>> = Vec::with_capacity(names.len());
    for &n in names {
        let (info, raw) = src.read_raw(n)?;
        let dtype = match info.dtype {
            Dtype::F32 => "F32",
            Dtype::BF16 => "BF16",
            Dtype::F16 => "F16",
            Dtype::U8 => "U8",
        };
        let len = raw.len() as u64;
        header.insert(
            n.to_string(),
            serde_json::json!({ "dtype": dtype, "shape": info.shape, "data_offsets": [offset, offset + len] }),
        );
        offset += len;
        blobs.push(raw);
    }
    let hjson = serde_json::to_vec(&Value::Object(header)).map_err(|e| format!("write_subset: header json: {e}"))?;
    let mut f = std::fs::File::create(out).map_err(|e| format!("write_subset: create {}: {e}", out.display()))?;
    f.write_all(&(hjson.len() as u64).to_le_bytes()).map_err(|e| e.to_string())?;
    f.write_all(&hjson).map_err(|e| e.to_string())?;
    for b in &blobs {
        f.write_all(b).map_err(|e| e.to_string())?;
    }
    Ok(())
}
