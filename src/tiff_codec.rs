//! Decoding of compressed and tiled TIFF data (LZW, Deflate, horizontal and float predictor), std only.
//! VC3D and villa's Python writer save tifxyz as LZW, VC3D with 1024 x 1024 tiles and predictor 2.

/// Where the pixels of a TIFF lie and how they are packed.
pub struct Layout<'a> {
    pub bytes: &'a [u8],
    pub little_endian: bool,
    pub width: usize,
    pub height: usize,
    /// Bytes per sample (1 or 4); one sample per pixel.
    pub elem: usize,
    pub compression: u16,
    pub predictor: u16,
    /// Size of one block: a tile, or a strip as wide as the image.
    pub block_w: usize,
    pub block_h: usize,
    /// Tiles are always stored whole; the last strip is short.
    pub tiled: bool,
    pub offsets: &'a [usize],
    pub counts: &'a [usize],
}

/// No tifxyz comes near this; a damaged header must not ask for the machine's memory.
const MAX_PIXELS: usize = 1 << 29;

/// All pixels, row by row, in little-endian byte order.
pub fn decode(l: &Layout) -> Result<Vec<u8>, String> {
    let n = l.width.checked_mul(l.height).filter(|&n| n <= MAX_PIXELS).ok_or("TIFF is too large")?;
    if l.block_w == 0 || l.block_h == 0 || l.block_w > 1 << 24 || l.block_h > 1 << 24 {
        return Err(format!("Invalid TIFF block size {}x{}", l.block_w, l.block_h));
    }
    let across = l.width.div_ceil(l.block_w);
    let down = l.height.div_ceil(l.block_h);
    if l.offsets.len() != l.counts.len() || l.offsets.len() < across * down {
        return Err(format!("TIFF names {} blocks, {} are needed", l.offsets.len().min(l.counts.len()), across * down));
    }
    let row_bytes = l.block_w.checked_mul(l.elem).ok_or("TIFF block overflow")?;
    let mut out = vec![0u8; n * l.elem];
    for b in 0..across * down {
        let (bx, by) = (b % across * l.block_w, b / across * l.block_h);
        let rows = if l.tiled { l.block_h } else { l.block_h.min(l.height - by) };
        let want = row_bytes.checked_mul(rows).filter(|&w| w <= MAX_PIXELS * 4).ok_or("TIFF block overflow")?;
        let end = l.offsets[b].checked_add(l.counts[b]).ok_or("TIFF block out of bounds")?;
        let raw = l.bytes.get(l.offsets[b]..end).ok_or("TIFF block out of bounds")?;
        let mut data = match l.compression {
            1 => raw.get(..want).ok_or("Truncated TIFF block")?.to_vec(),
            5 => lzw(raw, want)?,
            8 | 32946 => zlib(raw, want)?,
            c => return Err(format!("TIFF compression {} is not supported (none, LZW and Deflate are)", c)),
        };
        if data.len() != want {
            return Err(format!("TIFF block {} holds {} bytes, {} expected", b, data.len(), want));
        }
        for row in data.chunks_exact_mut(row_bytes) {
            unpack_row(row, l)?;
        }
        let copy_w = l.block_w.min(l.width - bx) * l.elem;
        for r in 0..rows.min(l.height - by) {
            let to = ((by + r) * l.width + bx) * l.elem;
            out[to..to + copy_w].copy_from_slice(&data[r * row_bytes..r * row_bytes + copy_w]);
        }
    }
    Ok(out)
}

/// Undo the predictor and leave the row in little-endian order.
fn unpack_row(row: &mut [u8], l: &Layout) -> Result<(), String> {
    match (l.predictor, l.elem) {
        (1, 1) => {}
        (1, _) => {
            if !l.little_endian {
                row.chunks_exact_mut(4).for_each(|p| p.reverse());
            }
        }
        (2, 1) => {
            let mut a = 0u8;
            for v in row {
                a = a.wrapping_add(*v);
                *v = a;
            }
        }
        (2, _) => {
            let mut a = 0u32;
            for p in row.chunks_exact_mut(4) {
                let q = [p[0], p[1], p[2], p[3]];
                a = a.wrapping_add(if l.little_endian { u32::from_le_bytes(q) } else { u32::from_be_bytes(q) });
                p.copy_from_slice(&a.to_le_bytes());
            }
        }
        (3, 4) => {
            // Bytes of the row were split into four planes, highest byte first, then differenced.
            let mut a = 0u8;
            for v in row.iter_mut() {
                a = a.wrapping_add(*v);
                *v = a;
            }
            let (planes, n) = (row.to_vec(), row.len() / 4);
            for i in 0..n {
                for k in 0..4 {
                    row[4 * i + k] = planes[(3 - k) * n + i];
                }
            }
        }
        (p, e) => return Err(format!("TIFF predictor {} with {}-byte samples is not supported", p, e)),
    }
    Ok(())
}

/// TIFF LZW: codes of 9 to 12 bits, highest bit first, the width grows one code early.
pub fn lzw(src: &[u8], want: usize) -> Result<Vec<u8>, String> {
    const CLEAR: usize = 256;
    const END: usize = 257;
    if src.len() >= 2 && src[0] == 0 && src[1] & 1 == 1 {
        return Err("Old-style LZW TIFF is not supported".into());
    }
    let mut out: Vec<u8> = Vec::with_capacity(want.min(1 << 26));
    // Entry 258 + i is the text out[start..start + len].
    let mut table: Vec<(usize, usize)> = Vec::with_capacity(4096);
    let (mut acc, mut bits, mut width) = (0u32, 0u32, 9u32);
    let mut prev: Option<(usize, usize)> = None;
    let mut bytes = src.iter();
    while out.len() < want {
        while bits < width {
            match bytes.next() {
                Some(&b) => { acc = acc << 8 | b as u32; bits += 8; }
                None => return Err("LZW data ends early".into()),
            }
        }
        bits -= width;
        let code = (acc >> bits) as usize & ((1 << width) - 1);
        acc &= (1 << bits) - 1;
        if code == END { break; }
        if code == CLEAR {
            table.clear();
            width = 9;
            prev = None;
            continue;
        }
        let start = out.len();
        match prev {
            None => {
                if code > 255 { return Err("Invalid first LZW code".into()); }
                out.push(code as u8);
            }
            Some((ps, pl)) => {
                if code < 256 {
                    out.push(code as u8);
                } else if let Some(&(s, n)) = table.get(code - 258) {
                    for k in 0..n { let v = out[s + k]; out.push(v); }
                } else if code - 258 == table.len() {
                    for k in 0..pl { let v = out[ps + k]; out.push(v); }
                    let v = out[ps];
                    out.push(v);
                } else {
                    return Err("Invalid LZW code".into());
                }
                // The new entry is the previous text and the byte after it, which is now in place.
                if table.len() < 4096 - 258 { table.push((ps, pl + 1)); }
            }
        }
        prev = Some((start, out.len() - start));
        width = match table.len() + 258 + 1 { 0..=511 => 9, 512..=1023 => 10, 1024..=2047 => 11, _ => 12 };
    }
    out.truncate(want);
    Ok(out)
}

struct Bits<'a> { src: &'a [u8], pos: usize, acc: u64, n: u32 }

impl Bits<'_> {
    fn need(&mut self, n: u32) -> Result<(), String> {
        while self.n < n {
            let b = *self.src.get(self.pos).ok_or("Deflate data ends early")?;
            self.acc |= (b as u64) << self.n;
            self.pos += 1;
            self.n += 8;
        }
        Ok(())
    }
    fn take(&mut self, n: u32) -> Result<u32, String> {
        self.need(n)?;
        let v = (self.acc & ((1u64 << n) - 1)) as u32;
        self.acc >>= n;
        self.n -= n;
        Ok(v)
    }
}

/// Canonical Huffman code: how many codes of each length, and the symbols in code order.
struct Huffman { count: [u16; 16], symbol: Vec<u16> }

impl Huffman {
    fn new(lengths: &[u8]) -> Result<Self, String> {
        let mut count = [0u16; 16];
        for &l in lengths { count[l as usize] += 1; }
        count[0] = 0;
        let mut left = 1i32;
        for &c in &count[1..] {
            left = (left << 1) - c as i32;
            if left < 0 { return Err("Invalid Deflate code lengths".into()); }
        }
        let mut offs = [0usize; 16];
        for i in 1..15 { offs[i + 1] = offs[i] + count[i] as usize; }
        let mut symbol = vec![0u16; lengths.len()];
        for (s, &l) in lengths.iter().enumerate() {
            if l != 0 { symbol[offs[l as usize]] = s as u16; offs[l as usize] += 1; }
        }
        Ok(Self { count, symbol })
    }
    fn read(&self, b: &mut Bits) -> Result<usize, String> {
        let (mut code, mut first, mut index) = (0i32, 0i32, 0i32);
        for len in 1..16 {
            code |= b.take(1)? as i32;
            let c = self.count[len] as i32;
            if code - c < first { return Ok(self.symbol[(index + code - first) as usize] as usize); }
            index += c;
            first = (first + c) << 1;
            code <<= 1;
        }
        Err("Invalid Deflate code".into())
    }
}

/// zlib (RFC 1950 and 1951) with its checksum.
pub fn zlib(src: &[u8], want: usize) -> Result<Vec<u8>, String> {
    const LEN_BASE: [u16; 29] = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
    const LEN_BITS: [u32; 29] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
    const DIST_BASE: [u16; 30] = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
    const ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
    if src.len() < 6 || src[0] & 15 != 8 || (src[0] as u32 * 256 + src[1] as u32) % 31 != 0 || src[1] & 32 != 0 {
        return Err("Invalid zlib header".into());
    }
    let mut b = Bits { src, pos: 2, acc: 0, n: 0 };
    let mut out: Vec<u8> = Vec::with_capacity(want.min(1 << 26));
    loop {
        let last = b.take(1)? == 1;
        let (lit, dist) = match b.take(2)? {
            0 => {
                let skip = b.n % 8;
                b.take(skip)?;
                let (len, inv) = (b.take(16)?, b.take(16)?);
                if len ^ 0xffff != inv { return Err("Invalid stored Deflate block".into()); }
                if out.len() + len as usize > want { return Err("Deflate data is longer than the block".into()); }
                for _ in 0..len { let v = b.take(8)? as u8; out.push(v); }
                if last { break; }
                continue;
            }
            1 => {
                let mut l = [8u8; 288];
                l[144..256].fill(9);
                l[256..280].fill(7);
                (Huffman::new(&l)?, Huffman::new(&[5u8; 30])?)
            }
            2 => {
                let (nl, nd, nc) = (b.take(5)? as usize + 257, b.take(5)? as usize + 1, b.take(4)? as usize + 4);
                if nl > 286 || nd > 30 { return Err("Invalid Deflate table".into()); }
                let mut cl = [0u8; 19];
                for &o in &ORDER[..nc] { cl[o] = b.take(3)? as u8; }
                let h = Huffman::new(&cl)?;
                let mut l = Vec::with_capacity(nl + nd);
                while l.len() < nl + nd {
                    let (v, times) = match h.read(&mut b)? {
                        s @ 0..=15 => (s as u8, 1),
                        16 => (*l.last().ok_or("Invalid Deflate table")?, 3 + b.take(2)? as usize),
                        17 => (0, 3 + b.take(3)? as usize),
                        _ => (0, 11 + b.take(7)? as usize),
                    };
                    l.resize(l.len() + times, v);
                }
                if l.len() != nl + nd { return Err("Invalid Deflate table".into()); }
                (Huffman::new(&l[..nl])?, Huffman::new(&l[nl..])?)
            }
            _ => return Err("Invalid Deflate block".into()),
        };
        loop {
            let s = lit.read(&mut b)?;
            if s == 256 { break; }
            if s < 256 {
                out.push(s as u8);
            } else {
                let i = s - 257;
                if i > 28 { return Err("Invalid Deflate length".into()); }
                let len = LEN_BASE[i] as usize + b.take(LEN_BITS[i])? as usize;
                let d = dist.read(&mut b)?;
                if d > 29 { return Err("Invalid Deflate distance".into()); }
                let back = DIST_BASE[d] as usize + b.take(if d < 4 { 0 } else { d as u32 / 2 - 1 })? as usize;
                let from = out.len().checked_sub(back).ok_or("Invalid Deflate distance")?;
                for k in 0..len { let v = out[from + k]; out.push(v); }
            }
            if out.len() > want { return Err("Deflate data is longer than the block".into()); }
        }
        if last { break; }
    }
    let skip = b.n % 8;
    b.take(skip)?;
    let mut sum = 0u32;
    for _ in 0..4 { sum = sum << 8 | b.take(8)?; }
    let (mut s1, mut s2) = (1u32, 0u32);
    for chunk in out.chunks(5000) {
        for &v in chunk { s1 += v as u32; s2 += s1; }
        s1 %= 65521;
        s2 %= 65521;
    }
    if s2 << 16 | s1 != sum { return Err("zlib checksum does not match".into()); }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lzw_and_zlib_known_answers() {
        // The example of the TIFF 6.0 specification, page 60: codes 256 7 258 8 8 258 6 6 257, 9 bits each.
        let codes = [256u32, 7, 258, 8, 8, 258, 6, 6, 257];
        let (mut acc, mut n, mut src) = (0u32, 0, Vec::new());
        for c in codes { acc = acc << 9 | c; n += 9; while n >= 8 { n -= 8; src.push((acc >> n) as u8); acc &= (1 << n) - 1; } }
        src.push((acc << (8 - n)) as u8);
        assert_eq!(lzw(&src, 10).unwrap(), [7, 7, 7, 8, 8, 7, 7, 6, 6][..].to_vec());
        assert!(lzw(&src[..4], 9).is_err());
        // zlib.compress(b"flatflatflatflat!")
        let z = [120u8, 156, 75, 203, 73, 44, 73, 67, 194, 138, 0, 62, 190, 6, 190];
        assert_eq!(zlib(&z, 17).unwrap(), b"flatflatflatflat!");
        let mut broken = z;
        broken[14] ^= 1;
        assert!(zlib(&broken, 17).is_err());
        assert!(zlib(&z, 5).is_err());
    }
}
