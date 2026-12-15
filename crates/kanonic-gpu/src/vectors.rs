//! The exact-arithmetic vector file (`tests/exact.rs` writes it; `c/check_exact.c` documents the format), read for the GPU check.

pub struct K1 {
    pub rows: usize,
    pub cols: usize,
    pub x_e: i32,
    pub x: Vec<i32>,
    pub e_rows: Vec<i32>,
    pub q: Vec<i16>,
    pub dots: Vec<i64>,
    pub grids: Vec<i32>,
}

pub struct K2 {
    pub dots: Vec<i64>,
    pub grids: Vec<i32>,
    pub vals: Vec<i32>,
    pub base: i32,
    pub sat: u64,
}

pub struct K3 {
    pub rows: usize,
    pub cols: usize,
    pub ahat: Vec<i32>,
    pub x_se: Vec<i16>,
    pub codes: Vec<i8>,
    pub w_se: Vec<i16>,
    pub dots: Vec<i64>,
    pub e_acc: Vec<i32>,
}

pub enum Record {
    K1(K1),
    K2(K2),
    K3(K3),
}

/// A vector file's bytes and the read position: every read is bounds-checked and says where the file ended.
pub(crate) struct In<'a> {
    pub(crate) b: &'a [u8],
    pub(crate) at: usize,
}

impl In<'_> {
    pub(crate) fn take(&mut self, n: usize) -> Result<&[u8], String> {
        let end = self.at.checked_add(n).ok_or(format!("truncated at byte {}", self.at))?;
        let s = self.b.get(self.at..end).ok_or(format!("truncated at byte {}", self.at))?;
        self.at = end;
        Ok(s)
    }
    pub(crate) fn u8(&mut self) -> Result<u8, String> { Ok(self.take(1)?[0]) }
    pub(crate) fn u32(&mut self) -> Result<u32, String> { Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap())) }
    pub(crate) fn i32(&mut self) -> Result<i32, String> { Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap())) }
    pub(crate) fn i64(&mut self) -> Result<i64, String> { Ok(i64::from_le_bytes(self.take(8)?.try_into().unwrap())) }
    pub(crate) fn u64(&mut self) -> Result<u64, String> { Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap())) }
    /// `n` values of `size` bytes each: the byte count checked before anything is taken.
    fn many(&mut self, n: usize, size: usize) -> Result<&[u8], String> {
        self.take(n.checked_mul(size).ok_or(format!("truncated at byte {}", self.at))?)
    }
    pub(crate) fn i16s(&mut self, n: usize) -> Result<Vec<i16>, String> {
        Ok(self.many(n, 2)?.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect())
    }
    pub(crate) fn u16s(&mut self, n: usize) -> Result<Vec<u16>, String> {
        Ok(self.many(n, 2)?.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect())
    }
    pub(crate) fn i32s(&mut self, n: usize) -> Result<Vec<i32>, String> {
        Ok(self.many(n, 4)?.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect())
    }
    pub(crate) fn i64s(&mut self, n: usize) -> Result<Vec<i64>, String> {
        Ok(self.many(n, 8)?.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect())
    }
    /// The file ends here: a trailing byte is a refusal.
    pub(crate) fn end(&self) -> Result<(), String> {
        if self.at != self.b.len() {
            return Err(format!("{} trailing bytes", self.b.len() - self.at));
        }
        Ok(())
    }
}

pub fn read(bytes: &[u8]) -> Result<Vec<Record>, String> {
    let mut r = In { b: bytes, at: 0 };
    if r.take(8)? != b"K3QXV1\0\0" {
        return Err("not a vector file".into());
    }
    let mut out = Vec::new();
    loop {
        match r.u8()? {
            0 => break,
            1 => {
                let (rows, cols) = (r.u32()? as usize, r.u32()? as usize);
                let x_e = r.i32()?;
                let x = r.i32s(cols)?;
                let (mut e_rows, mut q, mut dots, mut grids) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
                for _ in 0..rows {
                    e_rows.push(r.i32()?);
                    q.extend(r.i16s(cols)?);
                    dots.push(r.i64()?);
                    grids.push(r.i32()?);
                }
                out.push(Record::K1(K1 { rows, cols, x_e, x, e_rows, q, dots, grids }));
            }
            2 => {
                let n = r.u32()? as usize;
                let dots = (0..n).map(|_| r.i64()).collect::<Result<Vec<_>, _>>()?;
                let grids = r.i32s(n)?;
                let vals = r.i32s(n)?;
                let base = r.i32()?;
                let sat = r.u64()?;
                out.push(Record::K2(K2 { dots, grids, vals, base, sat }));
            }
            3 => {
                let (rows, cols) = (r.u32()? as usize, r.u32()? as usize);
                let nb = cols / 32;
                let ahat = r.i32s(cols)?;
                let x_se = r.i16s(nb)?;
                let (mut codes, mut w_se, mut dots, mut e_acc) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
                for _ in 0..rows {
                    codes.extend(r.take(cols)?.iter().map(|&b| b as i8));
                    w_se.extend(r.i16s(nb)?);
                    dots.push(r.i64()?);
                    e_acc.push(r.i32()?);
                }
                out.push(Record::K3(K3 { rows, cols, ahat, x_se, codes, w_se, dots, e_acc }));
            }
            t => return Err(format!("unknown tag {t}")),
        }
    }
    if r.at != bytes.len() {
        return Err("trailing bytes".into());
    }
    Ok(out)
}

/// One batch of the AF1-store vectors (`af1b_vectors.bin`: `tests/exact.rs` writes it from the machine's
/// `RawRows::to_af1`, `c/check_af1b.c` documents the format): `vecs` vectors of `n` rows each.
pub struct Af1Batch {
    pub vecs: usize,
    pub n: usize,
    /// `vecs * n` raw dots and their grids, vector after vector.
    pub dots: Vec<i64>,
    pub grids: Vec<i32>,
    /// The machine's stored values, `vecs * n`.
    pub want: Vec<i32>,
    /// A vector's observation as the machine made it: the base, the saturations, the amax's two words, the least grid.
    pub obs: Vec<(i32, u64, u64, u64, i32)>,
}

/// The AF1-store vectors, whole. The file carries no magic, so what can be refused is refused here, before any
/// device work: another family's file (every other vector file opens with `K3Q`), a file with no batch, a batch with
/// no vector or no row, a size the file cannot hold (checked before anything is reserved), a truncation and a
/// trailing byte. A file of the right framing and other content is not told apart by this reader.
pub fn read_af1b(bytes: &[u8]) -> Result<Vec<Af1Batch>, String> {
    if bytes.starts_with(b"K3Q") {
        return Err("another family's vector file (it opens with a K3Q magic); the AF1 store takes af1b_vectors.bin".into());
    }
    let mut r = In { b: bytes, at: 0 };
    let batches = r.u32()?;
    if batches == 0 {
        return Err("no batch".into());
    }
    let mut out = Vec::new();
    for b in 0..batches {
        let (vecs, n) = (r.u32()? as usize, r.u32()? as usize);
        if vecs == 0 || n == 0 {
            return Err(format!("batch {b} has {vecs} vectors of {n} rows"));
        }
        // 8 + 4 + 4 bytes a row and 32 a vector's observation: the batch must fit in what is left of the file.
        let rows = vecs.checked_mul(n).ok_or(format!("batch {b}: {vecs} x {n} rows overflow"))?;
        let need = rows.checked_mul(16).and_then(|x| x.checked_add(vecs.checked_mul(32)?));
        if need.is_none_or(|need| need > bytes.len() - r.at) {
            return Err(format!("batch {b} ({vecs} vectors of {n} rows) is truncated at byte {}", r.at));
        }
        let dots = (0..rows).map(|_| r.i64()).collect::<Result<Vec<_>, _>>()?;
        let grids = r.i32s(rows)?;
        let want = r.i32s(rows)?;
        let mut obs = Vec::with_capacity(vecs);
        for _ in 0..vecs {
            let base = r.i32()?;
            let (sat, lo, hi) = (r.u64()?, r.u64()?, r.u64()?);
            obs.push((base, sat, lo, hi, r.i32()?));
        }
        out.push(Af1Batch { vecs, n, dots, grids, want, obs });
    }
    if r.at != bytes.len() {
        return Err(format!("{} trailing bytes", bytes.len() - r.at));
    }
    Ok(out)
}

#[cfg(test)]
mod af1b_tests {
    use super::*;

    /// A file of the given batches, each `(vecs, n)`, its values a counter so that every field is distinct.
    fn file(shapes: &[(u32, u32)]) -> Vec<u8> {
        let mut o = (shapes.len() as u32).to_le_bytes().to_vec();
        let mut c = 1i64;
        let mut next = || { c += 1; c };
        for &(vecs, n) in shapes {
            o.extend(vecs.to_le_bytes());
            o.extend(n.to_le_bytes());
            let rows = (vecs * n) as usize;
            for _ in 0..rows { o.extend(next().to_le_bytes()); }
            for _ in 0..2 * rows { o.extend((next() as i32).to_le_bytes()); }
            for _ in 0..vecs {
                o.extend((next() as i32).to_le_bytes());
                for _ in 0..3 { o.extend((next() as u64).to_le_bytes()); }
                o.extend((next() as i32).to_le_bytes());
            }
        }
        o
    }

    #[test]
    fn the_af1_vectors_round_trip_at_the_first_and_the_last_field() {
        let bytes = file(&[(1, 3), (4, 2)]);
        let got = read_af1b(&bytes).expect("a well-formed file");
        assert_eq!(got.iter().map(|b| (b.vecs, b.n)).collect::<Vec<_>>(), [(1, 3), (4, 2)], "the batches and their order");
        // The counter starts at 2: the first batch's first dot, and the last batch's last observation field.
        assert_eq!(got[0].dots, [2, 3, 4]);
        assert_eq!((got[0].grids[0], got[0].want[2]), (5, 10));
        assert_eq!(got[0].obs, [(11, 12, 13, 14, 15)]);
        let last = &got[1];
        assert_eq!((last.dots.len(), last.grids.len(), last.want.len(), last.obs.len()), (8, 8, 8, 4));
        assert_eq!(last.dots[0], 16, "the second batch starts where the first ended");
        // 24 values after the 8 dots' first (16..=23 dots, 24..=31 grids, 32..=39 want), then four observations of five.
        assert_eq!(last.obs[0], (40, 41, 42, 43, 44));
        assert_eq!(last.obs[3], (55, 56, 57, 58, 59), "the LAST vector's observation, to its last field");
    }

    #[test]
    fn the_af1_reader_refuses_what_is_not_its_file() {
        let good = file(&[(2, 3), (1, 1)]);
        let err = |b: &[u8]| read_af1b(b).err().unwrap_or_else(|| panic!("accepted {} bytes", b.len()));
        for magic in [&b"K3QXV1\0\0"[..], b"K3QMV1\0\0", b"K3QDV1\0\0"] {
            let mut other = magic.to_vec();
            other.extend(&good);
            assert!(err(&other).contains("af1b_vectors.bin"), "another family's file is named as one");
        }
        assert_eq!(err(&0u32.to_le_bytes()), "no batch");
        // A wrong file that reads as zero batches followed by anything is still no batch, not a pass.
        assert_eq!(err(&[0u8; 64]), "no batch");
        assert!(err(&file(&[(0, 3)])).contains("0 vectors"));
        assert!(err(&file(&[(3, 0)])).contains("0 rows"));
        let mut trailing = good.clone();
        trailing.push(0);
        assert_eq!(err(&trailing), "1 trailing bytes");
        assert!(err(&good[..good.len() - 1]).contains("truncated"), "the last byte missing");
        assert!(err(&good[..3]).contains("truncated"), "the count itself cut");
        // A count one too many: the reader runs off the end and says so.
        let mut more = good.clone();
        more[..4].copy_from_slice(&3u32.to_le_bytes());
        assert!(err(&more).contains("truncated"));
        // Sizes the file cannot hold are refused from the header, whatever they multiply to.
        // The last pair's byte count is exactly 2^64: a wrapping sum would read it as 0 and let the batch in.
        for (vecs, n) in [(u32::MAX, u32::MAX), (u32::MAX, 1), (1, u32::MAX), (1 << 31, 1 << 31), (1 << 31, (1 << 29) - 2)] {
            let mut huge = 1u32.to_le_bytes().to_vec();
            huge.extend(vecs.to_le_bytes());
            huge.extend(n.to_le_bytes());
            huge.extend([0u8; 64]);
            let e = err(&huge);
            assert!(e.starts_with("batch 0") && (e.contains("truncated") || e.contains("overflow")), "{vecs} x {n}: {e}");
        }
    }
}
