//! Minimal zero-dependency float32/uint8 TIFF, .fxyz, UV/correspondence export, and strict JSON I/O.

use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::tiff_codec::{decode, Layout};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Debug)]
pub struct TifxyzGrid {
    pub height: usize,
    pub width: usize,
    pub x: Vec<f32>,
    pub y: Vec<f32>,
    pub z: Vec<f32>,
    pub valid: Vec<bool>,
}

impl TifxyzGrid {
    pub fn from_xyz(height: usize, width: usize, x: Vec<f32>, y: Vec<f32>, z: Vec<f32>) -> Self {
        let n = height.checked_mul(width).expect("grid dimensions overflow");
        assert_eq!(x.len(), n);
        assert_eq!(y.len(), n);
        assert_eq!(z.len(), n);
        let mut valid = vec![false; n];
        for i in 0..n {
            let (xi, yi, zi) = (x[i], y[i], z[i]);
            let is_sentinel = xi == -1.0 && yi == -1.0 && zi == -1.0;
            valid[i] = xi.is_finite()
                && yi.is_finite()
                && zi.is_finite()
                && !is_sentinel
                && xi >= 0.0
                && yi >= 0.0
                && zi >= 0.0;
        }
        Self { height, width, x, y, z, valid }
    }

    pub fn apply_mask(&mut self, mask_u8: &[u8]) -> Result<(), String> {
        if mask_u8.len() != self.valid.len() {
            return Err(format!(
                "Mask length {} does not match grid length {}",
                mask_u8.len(),
                self.valid.len()
            ));
        }
        for i in 0..self.valid.len() {
            if mask_u8[i] == 0 {
                self.valid[i] = false;
                self.x[i] = -1.0;
                self.y[i] = -1.0;
                self.z[i] = -1.0;
            }
        }
        Ok(())
    }

    pub fn bbox(&self) -> ([f64; 3], [f64; 3]) {
        let mut bmin = [f64::INFINITY; 3];
        let mut bmax = [f64::NEG_INFINITY; 3];
        let mut any = false;
        for i in 0..self.valid.len() {
            if !self.valid[i] {
                continue;
            }
            any = true;
            let p = [self.x[i] as f64, self.y[i] as f64, self.z[i] as f64];
            for k in 0..3 {
                if p[k] < bmin[k] { bmin[k] = p[k]; }
                if p[k] > bmax[k] { bmax[k] = p[k]; }
            }
        }
        if !any {
            return ([0.0; 3], [0.0; 3]);
        }
        (bmin, bmax)
    }
}

pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

/// Strict RFC-8259 ASCII JSON whitespace trimmer (ONLY space, tab, CR, LF — never Unicode U+00A0).
fn trim_json_ws(s: &str) -> &str {
    s.trim_matches(|c| matches!(c, ' ' | '\t' | '\r' | '\n'))
}

/// Max JSON container nesting depth accepted for input `meta.json` objects (matches Python wrapper).
pub const MAX_INPUT_JSON_DEPTH: usize = 128;
/// Max JSON container nesting depth allowed for generated output `meta.json` (leaves room for output envelope).
pub const MAX_OUTPUT_JSON_DEPTH: usize = 136;

/// Strict RFC-8259 recursive-descent JSON validator (zero external crates) with configurable max depth.
/// Guarantees malformed input metadata like `{bad}` can NEVER produce invalid output JSON.
pub fn is_valid_json_object_max_depth(s: &str, max_depth: usize) -> bool {
    struct Parser<'a> {
        b: &'a [u8],
        pos: usize,
        depth: usize,
        max_depth: usize,
    }
    impl<'a> Parser<'a> {
        fn skip_ws(&mut self) {
            while self.pos < self.b.len() && matches!(self.b[self.pos], b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            }
        }
        fn parse_string(&mut self) -> bool {
            if self.pos >= self.b.len() || self.b[self.pos] != b'"' { return false; }
            self.pos += 1;
            while self.pos < self.b.len() {
                let c = self.b[self.pos];
                self.pos += 1;
                if c == b'"' { return true; }
                if c < 0x20 { return false; }
                if c == b'\\' {
                    if self.pos >= self.b.len() { return false; }
                    let esc = self.b[self.pos];
                    self.pos += 1;
                    match esc {
                        b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {}
                        b'u' => {
                            if self.pos + 4 > self.b.len() { return false; }
                            for k in 0..4 {
                                if !self.b[self.pos + k].is_ascii_hexdigit() { return false; }
                            }
                            self.pos += 4;
                        }
                        _ => return false,
                    }
                }
            }
            false
        }
        fn parse_number(&mut self) -> bool {
            if self.pos < self.b.len() && self.b[self.pos] == b'-' { self.pos += 1; }
            if self.pos >= self.b.len() { return false; }
            if self.b[self.pos] == b'0' {
                self.pos += 1;
            } else if self.b[self.pos].is_ascii_digit() {
                while self.pos < self.b.len() && self.b[self.pos].is_ascii_digit() { self.pos += 1; }
            } else {
                return false;
            }
            if self.pos < self.b.len() && self.b[self.pos] == b'.' {
                self.pos += 1;
                let start = self.pos;
                while self.pos < self.b.len() && self.b[self.pos].is_ascii_digit() { self.pos += 1; }
                if self.pos == start { return false; }
            }
            if self.pos < self.b.len() && matches!(self.b[self.pos], b'e' | b'E') {
                self.pos += 1;
                if self.pos < self.b.len() && matches!(self.b[self.pos], b'+' | b'-') { self.pos += 1; }
                let start = self.pos;
                while self.pos < self.b.len() && self.b[self.pos].is_ascii_digit() { self.pos += 1; }
                if self.pos == start { return false; }
            }
            true
        }
        fn parse_value(&mut self) -> bool {
            self.skip_ws();
            if self.pos >= self.b.len() { return false; }
            match self.b[self.pos] {
                b'{' => self.parse_object(),
                b'[' => self.parse_array(),
                b'"' => self.parse_string(),
                b'-' | b'0'..=b'9' => self.parse_number(),
                b't' => self.eat(b"true"),
                b'f' => self.eat(b"false"),
                b'n' => self.eat(b"null"),
                _ => false,
            }
        }
        fn eat(&mut self, lit: &[u8]) -> bool {
            if self.b[self.pos..].starts_with(lit) {
                self.pos += lit.len();
                true
            } else {
                false
            }
        }
        fn parse_array(&mut self) -> bool {
            if self.depth >= self.max_depth { return false; }
            self.depth += 1;
            self.pos += 1; // '['
            self.skip_ws();
            if self.pos < self.b.len() && self.b[self.pos] == b']' {
                self.pos += 1;
                self.depth -= 1;
                return true;
            }
            loop {
                if !self.parse_value() { return false; }
                self.skip_ws();
                if self.pos >= self.b.len() { return false; }
                if self.b[self.pos] == b']' {
                    self.pos += 1;
                    self.depth -= 1;
                    return true;
                }
                if self.b[self.pos] != b',' { return false; }
                self.pos += 1;
            }
        }
        fn parse_object(&mut self) -> bool {
            if self.depth >= self.max_depth { return false; }
            self.depth += 1;
            if self.pos >= self.b.len() || self.b[self.pos] != b'{' { return false; }
            self.pos += 1;
            self.skip_ws();
            if self.pos < self.b.len() && self.b[self.pos] == b'}' {
                self.pos += 1;
                self.depth -= 1;
                return true;
            }
            loop {
                self.skip_ws();
                if !self.parse_string() { return false; }
                self.skip_ws();
                if self.pos >= self.b.len() || self.b[self.pos] != b':' { return false; }
                self.pos += 1;
                if !self.parse_value() { return false; }
                self.skip_ws();
                if self.pos >= self.b.len() { return false; }
                if self.b[self.pos] == b'}' {
                    self.pos += 1;
                    self.depth -= 1;
                    return true;
                }
                if self.b[self.pos] != b',' { return false; }
                self.pos += 1;
            }
        }
    }
    let trimmed = trim_json_ws(s);
    if !trimmed.starts_with('{') { return false; }
    let mut p = Parser { b: trimmed.as_bytes(), pos: 0, depth: 0, max_depth };
    if !p.parse_object() { return false; }
    p.skip_ws();
    p.pos == p.b.len()
}

pub fn is_valid_json_object(s: &str) -> bool {
    is_valid_json_object_max_depth(s, MAX_INPUT_JSON_DEPTH)
}

/// Decode a valid RFC-8259 JSON string literal (including quotes) into its unescaped Rust String.
/// Supports standard escapes (`\"`, `\\`, `\/`, `\b`, `\f`, `\n`, `\r`, `\t`) and `\uXXXX`
/// including UTF-16 surrogate pairs. Returns `None` on invalid syntax or unpaired surrogates.
pub fn decode_json_string(raw_quoted: &str) -> Option<String> {
    if raw_quoted.len() < 2 || !raw_quoted.starts_with('"') || !raw_quoted.ends_with('"') {
        return None;
    }
    let read_hex4 = |chars: &mut std::str::Chars<'_>| -> Option<u16> {
        let mut val: u16 = 0;
        for _ in 0..4 {
            let c = chars.next()?;
            let d = c.to_digit(16)? as u16;
            val = (val << 4) | d;
        }
        Some(val)
    };
    let inner = &raw_quoted[1..raw_quoted.len() - 1];
    let mut out = String::with_capacity(inner.len());
    let mut chars = inner.chars();
    while let Some(c) = chars.next() {
        if (c as u32) < 0x20 || c == '"' {
            return None;
        }
        if c != '\\' {
            out.push(c);
            continue;
        }
        match chars.next()? {
            '"' => out.push('"'),
            '\\' => out.push('\\'),
            '/' => out.push('/'),
            'b' => out.push('\u{0008}'),
            'f' => out.push('\u{000C}'),
            'n' => out.push('\n'),
            'r' => out.push('\r'),
            't' => out.push('\t'),
            'u' => {
                let u1 = read_hex4(&mut chars)?;
                if (0xD800..=0xDBFF).contains(&u1) {
                    if chars.next()? != '\\' || chars.next()? != 'u' {
                        return None;
                    }
                    let u2 = read_hex4(&mut chars)?;
                    if !(0xDC00..=0xDFFF).contains(&u2) {
                        return None;
                    }
                    let cp = 0x10000 + ((((u1 as u32) - 0xD800) << 10) | ((u2 as u32) - 0xDC00));
                    out.push(char::from_u32(cp)?);
                } else if (0xDC00..=0xDFFF).contains(&u1) {
                    return None;
                } else {
                    out.push(char::from_u32(u1 as u32)?);
                }
            }
            _ => return None,
        }
    }
    Some(out)
}

/// Extract declared top-level `"scale": [sx, sy]` (positive finite numbers) from a valid
/// input meta.json object. Strictly walks ONLY depth-1 members of the root object (decoding
/// RFC-8259 escapes in root member names before comparing to `"scale"`), so nested
/// `"source_meta": {"scale": ...}` members are NEVER matched regardless of key ordering.
pub fn extract_meta_scale(raw_meta: Option<&str>) -> Option<[f64; 2]> {
    let txt = trim_json_ws(raw_meta?);
    if !is_valid_json_object(txt) { return None; }
    let b = txt.as_bytes();
    let n = b.len();
    let mut pos = 0usize;

    let skip_ws = |p: &mut usize| {
        while *p < n && matches!(b[*p], b' ' | b'\t' | b'\r' | b'\n') {
            *p += 1;
        }
    };
    let skip_string = |p: &mut usize| -> Option<(usize, usize)> {
        if *p >= n || b[*p] != b'"' { return None; }
        let st = *p;
        *p += 1;
        while *p < n {
            match b[*p] {
                b'"' => { *p += 1; return Some((st, *p)); }
                b'\\' => { *p += 2; }
                _ => { *p += 1; }
            }
        }
        None
    };
    fn skip_value(b: &[u8], p: &mut usize) -> bool {
        let n = b.len();
        while *p < n && matches!(b[*p], b' ' | b'\t' | b'\r' | b'\n') { *p += 1; }
        if *p >= n { return false; }
        match b[*p] {
            b'"' => {
                *p += 1;
                while *p < n {
                    if b[*p] == b'"' { *p += 1; return true; }
                    if b[*p] == b'\\' { *p += 2; } else { *p += 1; }
                }
                false
            }
            b'{' => {
                *p += 1;
                let mut depth = 1usize;
                let mut in_str = false;
                while *p < n && depth > 0 {
                    let ch = b[*p];
                    if in_str {
                        if ch == b'\\' { *p += 2; continue; }
                        if ch == b'"' { in_str = false; }
                    } else {
                        match ch {
                            b'"' => in_str = true,
                            b'{' => depth += 1,
                            b'}' => depth -= 1,
                            _ => {}
                        }
                    }
                    *p += 1;
                }
                depth == 0
            }
            b'[' => {
                *p += 1;
                let mut depth = 1usize;
                let mut in_str = false;
                while *p < n && depth > 0 {
                    let ch = b[*p];
                    if in_str {
                        if ch == b'\\' { *p += 2; continue; }
                        if ch == b'"' { in_str = false; }
                    } else {
                        match ch {
                            b'"' => in_str = true,
                            b'[' => depth += 1,
                            b']' => depth -= 1,
                            _ => {}
                        }
                    }
                    *p += 1;
                }
                depth == 0
            }
            _ => {
                while *p < n && !matches!(b[*p], b',' | b'}' | b']' | b' ' | b'\t' | b'\r' | b'\n') {
                    *p += 1;
                }
                true
            }
        }
    }

    skip_ws(&mut pos);
    if pos >= n || b[pos] != b'{' { return None; }
    pos += 1;
    skip_ws(&mut pos);
    if pos < n && b[pos] == b'}' { return None; }

    let mut found_scale: Option<[f64; 2]> = None;
    loop {
        skip_ws(&mut pos);
        let (ks, ke) = skip_string(&mut pos)?;
        skip_ws(&mut pos);
        if pos >= n || b[pos] != b':' { return None; }
        pos += 1;
        skip_ws(&mut pos);
        let vs = pos;
        if !skip_value(b, &mut pos) { return None; }
        let ve = pos;

        if decode_json_string(&txt[ks..ke]).as_deref() == Some("scale") {
            let mut parsed: Option<[f64; 2]> = None;
            let val = trim_json_ws(&txt[vs..ve]);
            if val.starts_with('[') && val.ends_with(']') {
                let inner = &val[1..val.len() - 1];
                let parts: Vec<&str> = inner.split(',').collect();
                if parts.len() == 2 {
                    if let (Ok(sx), Ok(sy)) = (
                        trim_json_ws(parts[0]).parse::<f64>(),
                        trim_json_ws(parts[1]).parse::<f64>(),
                    ) {
                        if sx.is_finite() && sy.is_finite() && sx > 0.0 && sy > 0.0 {
                            parsed = Some([sx, sy]);
                        }
                    }
                }
            }
            found_scale = parsed;
        }

        skip_ws(&mut pos);
        if pos >= n { return None; }
        if b[pos] == b'}' { return found_scale; }
        if b[pos] != b',' { return None; }
        pos += 1;
    }
}

/// Write a 2D float32 array as a standard little-endian uncompressed Classic TIFF.
pub fn write_f32_tiff(path: &Path, height: usize, width: usize, data: &[f32]) -> std::io::Result<()> {
    let n = height.checked_mul(width).ok_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::InvalidInput, "TIFF dimensions overflow")
    })?;
    if data.len() != n {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "TIFF data length mismatch",
        ));
    }
    let num_entries: u16 = 11;
    let ifd_offset: u32 = 8;
    let pixel_offset: u32 = ifd_offset + 2 + (num_entries as u32) * 12 + 4;
    let data_bytes_u64 = (n as u64) * 4;
    if data_bytes_u64 + (pixel_offset as u64) > (u32::MAX as u64) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "Output exceeds Classic 32-bit TIFF 4 GiB limit",
        ));
    }
    let data_bytes = data_bytes_u64 as u32;

    let mut f = BufWriter::new(File::create(path)?);
    f.write_all(b"II")?;
    f.write_all(&42u16.to_le_bytes())?;
    f.write_all(&ifd_offset.to_le_bytes())?;
    f.write_all(&num_entries.to_le_bytes())?;

    let write_entry = |f: &mut BufWriter<File>, tag: u16, typ: u16, count: u32, val: u32| -> std::io::Result<()> {
        f.write_all(&tag.to_le_bytes())?;
        f.write_all(&typ.to_le_bytes())?;
        f.write_all(&count.to_le_bytes())?;
        f.write_all(&val.to_le_bytes())?;
        Ok(())
    };

    write_entry(&mut f, 256, 4, 1, width as u32)?;
    write_entry(&mut f, 257, 4, 1, height as u32)?;
    write_entry(&mut f, 258, 3, 1, 32)?;
    write_entry(&mut f, 259, 3, 1, 1)?;
    write_entry(&mut f, 262, 3, 1, 1)?;
    write_entry(&mut f, 273, 4, 1, pixel_offset)?;
    write_entry(&mut f, 277, 3, 1, 1)?;
    write_entry(&mut f, 278, 4, 1, height as u32)?;
    write_entry(&mut f, 279, 4, 1, data_bytes)?;
    write_entry(&mut f, 284, 3, 1, 1)?;
    write_entry(&mut f, 339, 3, 1, 3)?;
    f.write_all(&0u32.to_le_bytes())?;

    for &v in data {
        f.write_all(&v.to_le_bytes())?;
    }
    f.flush()?;
    Ok(())
}

/// Write an 8-bit grayscale mask TIFF (0 = invalid, 255 = valid).
pub fn write_u8_tiff(path: &Path, height: usize, width: usize, mask: &[bool]) -> std::io::Result<()> {
    let n = height.checked_mul(width).ok_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::InvalidInput, "Mask dimensions overflow")
    })?;
    if mask.len() != n {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "Mask data length mismatch",
        ));
    }
    let num_entries: u16 = 10;
    let ifd_offset: u32 = 8;
    let pixel_offset: u32 = ifd_offset + 2 + (num_entries as u32) * 12 + 4;
    if (n as u64) + (pixel_offset as u64) > (u32::MAX as u64) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "Mask exceeds Classic 32-bit TIFF limit",
        ));
    }
    let data_bytes = n as u32;

    let mut f = BufWriter::new(File::create(path)?);
    f.write_all(b"II")?;
    f.write_all(&42u16.to_le_bytes())?;
    f.write_all(&ifd_offset.to_le_bytes())?;
    f.write_all(&num_entries.to_le_bytes())?;

    let write_entry = |f: &mut BufWriter<File>, tag: u16, typ: u16, count: u32, val: u32| -> std::io::Result<()> {
        f.write_all(&tag.to_le_bytes())?;
        f.write_all(&typ.to_le_bytes())?;
        f.write_all(&count.to_le_bytes())?;
        f.write_all(&val.to_le_bytes())?;
        Ok(())
    };

    write_entry(&mut f, 256, 4, 1, width as u32)?;
    write_entry(&mut f, 257, 4, 1, height as u32)?;
    write_entry(&mut f, 258, 3, 1, 8)?;
    write_entry(&mut f, 259, 3, 1, 1)?;
    write_entry(&mut f, 262, 3, 1, 1)?;
    write_entry(&mut f, 273, 4, 1, pixel_offset)?;
    write_entry(&mut f, 277, 3, 1, 1)?;
    write_entry(&mut f, 278, 4, 1, height as u32)?;
    write_entry(&mut f, 279, 4, 1, data_bytes)?;
    write_entry(&mut f, 284, 3, 1, 1)?;
    f.write_all(&0u32.to_le_bytes())?;

    let mut buf = Vec::with_capacity(n);
    for &b in mask {
        buf.push(if b { 255u8 } else { 0u8 });
    }
    f.write_all(&buf)?;
    f.flush()?;
    Ok(())
}

struct ParsedTiff {
    le: bool,
    height: usize,
    width: usize,
    bits: u16,
    sample_format: u16,
    strip_offsets: Vec<usize>,
    strip_counts: Vec<usize>,
    compression: u16,
    predictor: u16,
    rows_per_strip: usize,
    /// Tile width and height; strip_offsets and strip_counts then name the tiles.
    tile: Option<(usize, usize)>,
    bytes: Vec<u8>,
}

impl ParsedTiff {
    /// Plain strips are read as they lie in the file; everything else goes through the decoder.
    fn is_plain(&self) -> bool {
        self.compression == 1 && self.tile.is_none()
    }

    /// Decoded pixels in little-endian order, `elem` bytes each.
    fn decoded(&self, elem: usize) -> Result<Vec<u8>, String> {
        let (block_w, block_h) = self.tile.unwrap_or((self.width, self.rows_per_strip.min(self.height)));
        decode(&Layout {
            bytes: &self.bytes, little_endian: self.le, width: self.width, height: self.height, elem,
            compression: self.compression,
            predictor: if self.compression == 1 { 1 } else { self.predictor },
            block_w, block_h, tiled: self.tile.is_some(),
            offsets: &self.strip_offsets, counts: &self.strip_counts,
        })
    }
}

fn parse_tiff(path: &Path) -> Result<ParsedTiff, String> {
    let meta = fs::metadata(path).map_err(|e| format!("Stat {:?}: {}", path, e))?;
    if meta.len() < 8 {
        return Err("TIFF too short".into());
    }
    if meta.len() > 2u64 * 1024 * 1024 * 1024 {
        return Err(format!("TIFF file {:?} exceeds 2 GiB safety cap", path));
    }
    let bytes = fs::read(path).map_err(|e| format!("Failed to read {:?}: {}", path, e))?;
    let le = match &bytes[0..2] {
        b"II" => true,
        b"MM" => false,
        _ => return Err("Not a TIFF file".into()),
    };
    let r_u16 = |off: usize| -> Result<u16, String> {
        if off + 2 > bytes.len() { return Err("Truncated TIFF u16".into()); }
        let s = [bytes[off], bytes[off + 1]];
        Ok(if le { u16::from_le_bytes(s) } else { u16::from_be_bytes(s) })
    };
    let r_u32 = |off: usize| -> Result<u32, String> {
        if off + 4 > bytes.len() { return Err("Truncated TIFF u32".into()); }
        let s = [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]];
        Ok(if le { u32::from_le_bytes(s) } else { u32::from_be_bytes(s) })
    };
    let r_u64 = |off: usize| -> Result<usize, String> {
        let (a, b) = (r_u32(off)? as u64, r_u32(off.checked_add(4).ok_or("TIFF offset overflow")?)? as u64);
        usize::try_from(if le { b << 32 | a } else { a << 32 | b }).map_err(|_| "TIFF offset overflow".to_string())
    };
    // BigTIFF (VC3D writes it) has 8-byte offsets and counts; everything else is the same.
    let big = match r_u16(2)? {
        42 => false,
        43 if r_u16(4)? == 8 => true,
        magic => return Err(format!("Unsupported TIFF magic {}", magic)),
    };
    let ifd = if big { r_u64(8)? } else { r_u32(4)? as usize };
    let count = if big { r_u64(ifd)? } else { r_u16(ifd)? as usize };
    let (head, entry, inline) = if big { (8, 20, 8) } else { (2, 12, 4) };
    if count > 4096 { return Err(format!("Invalid TIFF directory with {} entries", count)); }

    let mut width: usize = 0;
    let mut height: usize = 0;
    let mut bits: u16 = 0;
    let mut compression: u16 = 1;
    let mut samples_per_pixel: u16 = 1;
    let mut planar: u16 = 1;
    let mut sample_format: u16 = 1;
    let mut predictor: u16 = 1;
    let mut rows_per_strip = usize::MAX;
    let mut tile_w: Option<usize> = None;
    let mut tile_h: Option<usize> = None;
    let mut strip_offsets: Vec<usize> = Vec::new();
    let mut strip_counts: Vec<usize> = Vec::new();

    for e in 0..count {
        let base = ifd.checked_add(head).and_then(|v| v.checked_add(e * entry)).ok_or("IFD overflow")?;
        if base.checked_add(entry).map_or(true, |end| end > bytes.len()) { return Err("Truncated IFD".into()); }
        let field = base + entry - inline;
        let tag = r_u16(base)?;
        let typ = r_u16(base + 2)?;
        let cnt = if big { r_u64(base + 4)? } else { r_u32(base + 4)? as usize };

        let read_scalar = || -> Result<usize, String> {
            if cnt != 1 { return Err(format!("Expected count=1 for tag {}, got {}", tag, cnt)); }
            match typ {
                1 => Ok(bytes[field] as usize),
                3 => Ok(r_u16(field)? as usize),
                4 => Ok(r_u32(field)? as usize),
                16 if big => r_u64(field),
                _ => Err(format!("Unexpected scalar type {} for tag {}", typ, tag)),
            }
        };

        let read_u32_list = || -> Result<Vec<usize>, String> {
            let elem_sz = match typ {
                3 => 2usize,
                4 => 4usize,
                16 if big => 8usize,
                _ => return Err(format!("Unexpected array type {} for tag {}", typ, tag)),
            };
            let total_bytes = cnt.checked_mul(elem_sz).ok_or("TIFF array overflow")?;
            let off = if total_bytes <= inline { field } else if big { r_u64(field)? } else { r_u32(field)? as usize };
            let end = off.checked_add(total_bytes).ok_or("TIFF offset overflow")?;
            if end > bytes.len() { return Err(format!("Out-of-bounds TIFF array tag {}", tag)); }
            (0..cnt)
                .map(|k| match elem_sz {
                    2 => r_u16(off + 2 * k).map(usize::from),
                    4 => r_u32(off + 4 * k).map(|v| v as usize),
                    _ => r_u64(off + 8 * k),
                })
                .collect()
        };

        match tag {
            256 => width = read_scalar()?,
            257 => height = read_scalar()?,
            258 => bits = read_scalar()? as u16,
            259 => compression = read_scalar()? as u16,
            273 => strip_offsets = read_u32_list()?,
            277 => samples_per_pixel = read_scalar()? as u16,
            279 => strip_counts = read_u32_list()?,
            284 => planar = read_scalar()? as u16,
            278 => rows_per_strip = read_scalar()?,
            317 => predictor = read_scalar()? as u16,
            322 => tile_w = Some(read_scalar()?),
            323 => tile_h = Some(read_scalar()?),
            324 => strip_offsets = read_u32_list()?,
            325 => strip_counts = read_u32_list()?,
            339 => sample_format = read_scalar()? as u16,
            _ => {}
        }
    }

    let tile = match (tile_w, tile_h) {
        (Some(w), Some(h)) => Some((w, h)),
        (None, None) => None,
        _ => return Err("TIFF names only one tile dimension".into()),
    };
    if samples_per_pixel != 1 || planar != 1 {
        return Err(format!("Unsupported multi-channel/planar TIFF: spp={} planar={}", samples_per_pixel, planar));
    }
    if width == 0 || height == 0 {
        return Err(format!("Invalid TIFF dimensions: {}x{}", width, height));
    }
    if strip_offsets.is_empty() || strip_offsets.len() != strip_counts.len() {
        return Err("Invalid TIFF strip tables".into());
    }

    Ok(ParsedTiff {
        le, height, width, bits, sample_format, strip_offsets, strip_counts,
        compression, predictor, rows_per_strip, tile, bytes,
    })
}

pub fn read_f32_tiff(path: &Path) -> Result<(usize, usize, Vec<f32>), String> {
    let t = parse_tiff(path)?;
    if t.bits != 32 || t.sample_format != 3 {
        return Err(format!(
            "Expected 32-bit IEEE float TIFF (bits=32, SampleFormat=3), got bits={} SampleFormat={}",
            t.bits, t.sample_format
        ));
    }
    if !t.is_plain() {
        let raw = t.decoded(4)?;
        let out = raw.chunks_exact(4).map(|p| f32::from_le_bytes([p[0], p[1], p[2], p[3]])).collect();
        return Ok((t.height, t.width, out));
    }
    let n = t.width.checked_mul(t.height).ok_or("TIFF pixel count overflow")?;
    let expected_bytes = n.checked_mul(4).ok_or("TIFF byte count overflow")?;
    let mut total_strip_bytes = 0usize;
    for (&off, &cnt) in t.strip_offsets.iter().zip(t.strip_counts.iter()) {
        if cnt % 4 != 0 { return Err("Unaligned float32 TIFF strip byte count".into()); }
        let end = off.checked_add(cnt).ok_or("Strip overflow")?;
        if end > t.bytes.len() { return Err("Strip out of bounds".into()); }
        total_strip_bytes = total_strip_bytes.checked_add(cnt).ok_or("Total strip bytes overflow")?;
    }
    if total_strip_bytes < expected_bytes {
        return Err(format!("Truncated TIFF pixel data: {} < {} bytes", total_strip_bytes, expected_bytes));
    }
    let mut out = Vec::with_capacity(n);
    for (&off, &cnt) in t.strip_offsets.iter().zip(t.strip_counts.iter()) {
        let mut p = off;
        let end = off + cnt;
        while p + 4 <= end && out.len() < n {
            let s = [t.bytes[p], t.bytes[p + 1], t.bytes[p + 2], t.bytes[p + 3]];
            out.push(if t.le { f32::from_le_bytes(s) } else { f32::from_be_bytes(s) });
            p += 4;
        }
    }
    if out.len() != n {
        return Err(format!("Decoded {} floats, expected {}", out.len(), n));
    }
    Ok((t.height, t.width, out))
}

pub fn read_u8_tiff(path: &Path) -> Result<(usize, usize, Vec<u8>), String> {
    let t = parse_tiff(path)?;
    if t.bits != 8 || t.sample_format != 1 {
        return Err(format!(
            "Expected 8-bit unsigned mask TIFF (bits=8, SampleFormat=1), got bits={} SampleFormat={}",
            t.bits, t.sample_format
        ));
    }
    if !t.is_plain() {
        let raw = t.decoded(1)?;
        return Ok((t.height, t.width, raw));
    }
    let n = t.width.checked_mul(t.height).ok_or("Mask pixel count overflow")?;
    let mut total_strip_bytes = 0usize;
    for (&off, &cnt) in t.strip_offsets.iter().zip(t.strip_counts.iter()) {
        let end = off.checked_add(cnt).ok_or("Mask strip overflow")?;
        if end > t.bytes.len() { return Err("Mask strip out of bounds".into()); }
        total_strip_bytes = total_strip_bytes.checked_add(cnt).ok_or("Mask byte count overflow")?;
    }
    if total_strip_bytes < n {
        return Err(format!("Truncated mask TIFF: {} < {} bytes", total_strip_bytes, n));
    }
    let mut out = Vec::with_capacity(n);
    for (&off, &cnt) in t.strip_offsets.iter().zip(t.strip_counts.iter()) {
        let take = (n - out.len()).min(cnt);
        out.extend_from_slice(&t.bytes[off..off + take]);
    }
    Ok((t.height, t.width, out))
}

/// Fast binary grid format `.fxyz` with strict pre-allocation file-size validation!
pub fn read_fxyz_bin(path: &Path) -> Result<TifxyzGrid, String> {
    let file_len = fs::metadata(path)
        .map_err(|e| format!("Stat {:?}: {}", path, e))?
        .len();
    if file_len < 12 {
        return Err(format!("Truncated FXYZ file {:?}: size {} < 12 bytes", path, file_len));
    }
    let mut f = BufReader::new(File::open(path).map_err(|e| format!("Open {:?}: {}", path, e))?);
    let mut hdr = [0u8; 12];
    f.read_exact(&mut hdr).map_err(|e| format!("Read header: {}", e))?;
    if &hdr[0..4] != b"FXYZ" {
        return Err("Invalid FXYZ magic".into());
    }
    let height = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
    let width = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]) as usize;
    let n_u64 = (height as u64)
        .checked_mul(width as u64)
        .ok_or_else(|| "FXYZ dimensions overflow".to_string())?;
    let payload_u64 = n_u64
        .checked_mul(12)
        .ok_or_else(|| "FXYZ payload size overflow".to_string())?;
    let expected_len = payload_u64
        .checked_add(12)
        .ok_or_else(|| "FXYZ file size overflow".to_string())?;
    if file_len != expected_len {
        return Err(format!(
            "Truncated or corrupt FXYZ file {:?}: actual file size {} bytes != expected {} bytes for {}x{}",
            path, file_len, expected_len, height, width
        ));
    }
    let n = n_u64 as usize;
    let mut raw = vec![0u8; payload_u64 as usize];
    f.read_exact(&mut raw).map_err(|e| format!("Read payload: {}", e))?;
    let mut x = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    let mut z = Vec::with_capacity(n);
    for i in 0..n {
        let o = i * 4;
        x.push(f32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]));
    }
    let off_y = n * 4;
    for i in 0..n {
        let o = off_y + i * 4;
        y.push(f32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]));
    }
    let off_z = n * 8;
    for i in 0..n {
        let o = off_z + i * 4;
        z.push(f32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]));
    }
    Ok(TifxyzGrid::from_xyz(height, width, x, y, z))
}

/// Read custom initial UV binary file "UV64" with strict pre-allocation size check.
pub fn read_init_uv_bin(path: &Path, expected_nv: usize) -> Result<(Vec<f64>, Vec<f64>), String> {
    let file_len = fs::metadata(path)
        .map_err(|e| format!("Stat init UV {:?}: {}", path, e))?
        .len();
    if file_len < 8 {
        return Err(format!("Truncated UV64 file {:?}: size {} < 8", path, file_len));
    }
    let mut f = BufReader::new(File::open(path).map_err(|e| format!("Open init UV {:?}: {}", path, e))?);
    let mut hdr = [0u8; 8];
    f.read_exact(&mut hdr).map_err(|e| format!("Read UV64 header: {}", e))?;
    if &hdr[0..4] != b"UV64" {
        return Err("Invalid UV64 magic".into());
    }
    let nv = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
    if nv != expected_nv {
        return Err(format!(
            "Init UV vertex count {} does not match mesh active vertex count {}",
            nv, expected_nv
        ));
    }
    let expected_len = 8u64 + (nv as u64) * 16;
    if file_len != expected_len {
        return Err(format!(
            "Truncated UV64 file {:?}: actual {} != expected {} bytes",
            path, file_len, expected_len
        ));
    }
    let mut raw = vec![0u8; nv * 16];
    f.read_exact(&mut raw).map_err(|e| format!("Read UV64 payload: {}", e))?;
    let mut ux = Vec::with_capacity(nv);
    let mut uy = Vec::with_capacity(nv);
    for i in 0..nv {
        let o = i * 8;
        ux.push(f64::from_le_bytes(raw[o..o + 8].try_into().unwrap()));
    }
    let off_y = nv * 8;
    for i in 0..nv {
        let o = off_y + i * 8;
        uy.push(f64::from_le_bytes(raw[o..o + 8].try_into().unwrap()));
    }
    Ok((ux, uy))
}

fn check_file_overwrite(path: &Path, overwrite: bool, label: &str) -> Result<(), String> {
    if path.exists() && !overwrite {
        return Err(format!(
            "Refusing to overwrite existing {} {:?} (pass --overwrite to replace)",
            label, path
        ));
    }
    Ok(())
}

/// Export exact active triangle mesh and pre/post-alignment UV in binary format "FUV1".
pub fn write_uv_export_bin(
    path: &Path,
    pos3d: &[[f64; 3]],
    tris: &[[u32; 3]],
    ux_pre: &[f64],
    uy_pre: &[f64],
    ux_post: &[f64],
    uy_post: &[f64],
    overwrite: bool,
) -> Result<(), String> {
    check_file_overwrite(path, overwrite, "--export-uv file")?;
    let nv = pos3d.len();
    let nt = tris.len();
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("mkdir {:?}: {}", parent, e))?;
        }
    }
    let mut f = BufWriter::new(File::create(path).map_err(|e| format!("create {:?}: {}", path, e))?);
    let mut w = |bytes: &[u8]| f.write_all(bytes).map_err(|e| format!("write {:?}: {}", path, e));
    w(b"FUV1")?;
    w(&(nv as u32).to_le_bytes())?;
    w(&(nt as u32).to_le_bytes())?;
    for p in pos3d {
        w(&p[0].to_le_bytes())?;
        w(&p[1].to_le_bytes())?;
        w(&p[2].to_le_bytes())?;
    }
    for t in tris {
        w(&t[0].to_le_bytes())?;
        w(&t[1].to_le_bytes())?;
        w(&t[2].to_le_bytes())?;
    }
    for &v in ux_pre { w(&v.to_le_bytes())?; }
    for &v in uy_pre { w(&v.to_le_bytes())?; }
    for &v in ux_post { w(&v.to_le_bytes())?; }
    for &v in uy_post { w(&v.to_le_bytes())?; }
    f.flush().map_err(|e| format!("flush {:?}: {}", path, e))?;
    Ok(())
}

/// Export exact per-cell source-triangle correspondence ("FCR1") for independent verification
/// of source-chart orientation, local source continuity, and exact union surface coverage.
/// Layout: "FCR1", u32 H, u32 W, then H*W records of (u32 src_tri_or_u32max, f64 w0, f64 w1, f64 src_col, f64 src_row).
pub fn write_corresp_bin(
    path: &Path,
    out_h: usize,
    out_w: usize,
    winner_tri: &[u32],
    w0: &[f64],
    w1: &[f64],
    src_col: &[f64],
    src_row: &[f64],
    overwrite: bool,
) -> Result<(), String> {
    check_file_overwrite(path, overwrite, "--export-corresp file")?;
    let n = out_h * out_w;
    assert_eq!(winner_tri.len(), n);
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("mkdir {:?}: {}", parent, e))?;
        }
    }
    let mut f = BufWriter::new(File::create(path).map_err(|e| format!("create {:?}: {}", path, e))?);
    let mut w = |bytes: &[u8]| f.write_all(bytes).map_err(|e| format!("write {:?}: {}", path, e));
    w(b"FCR1")?;
    w(&(out_h as u32).to_le_bytes())?;
    w(&(out_w as u32).to_le_bytes())?;
    for i in 0..n {
        w(&winner_tri[i].to_le_bytes())?;
        w(&w0[i].to_le_bytes())?;
        w(&w1[i].to_le_bytes())?;
        w(&src_col[i].to_le_bytes())?;
        w(&src_row[i].to_le_bytes())?;
    }
    f.flush().map_err(|e| format!("flush {:?}: {}", path, e))?;
    Ok(())
}

/// Export per-pyramid-level actual initial UV ("FLI1") so tests can verify multi-level --init-uv honesty.
/// Layout: "FLI1", u32 num_levels, then per level: u32 lvl_idx, u32 nv, nv f64 ux, nv f64 uy.
pub fn write_level_init_bin(
    path: &Path,
    records: &[(usize, Vec<f64>, Vec<f64>)],
    overwrite: bool,
) -> Result<(), String> {
    check_file_overwrite(path, overwrite, "--export-level-init file")?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("mkdir {:?}: {}", parent, e))?;
        }
    }
    let mut f = BufWriter::new(File::create(path).map_err(|e| format!("create {:?}: {}", path, e))?);
    let mut w = |bytes: &[u8]| f.write_all(bytes).map_err(|e| format!("write {:?}: {}", path, e));
    w(b"FLI1")?;
    w(&(records.len() as u32).to_le_bytes())?;
    for (lvl, ux, uy) in records {
        w(&(*lvl as u32).to_le_bytes())?;
        w(&(ux.len() as u32).to_le_bytes())?;
        for &v in ux { w(&v.to_le_bytes())?; }
        for &v in uy { w(&v.to_le_bytes())?; }
    }
    f.flush().map_err(|e| format!("flush {:?}: {}", path, e))?;
    Ok(())
}

pub fn write_trace_json(
    path: &Path,
    trace: &[(f64, f64)],
    overwrite: bool,
) -> Result<(), String> {
    check_file_overwrite(path, overwrite, "--trace-json file")?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("mkdir {:?}: {}", parent, e))?;
        }
    }
    let mut s = String::from("[\n");
    for (idx, (t_s, e_sd)) in trace.iter().enumerate() {
        let comma = if idx + 1 < trace.len() { "," } else { "" };
        s.push_str(&format!("  {{\"elapsed_s\": {:.6}, \"esd_area_mean\": {:.12}}}{}\n", t_s, e_sd, comma));
    }
    s.push_str("]\n");
    fs::write(path, s).map_err(|e| format!("write {:?}: {}", path, e))?;
    Ok(())
}

pub fn load_tifxyz_input(path: &Path) -> Result<(TifxyzGrid, Option<String>), String> {
    if path.is_file() {
        let g = read_fxyz_bin(path)?;
        return Ok((g, None));
    }
    let (h, w, x) = read_f32_tiff(&path.join("x.tif"))?;
    let (hy, wy, y) = read_f32_tiff(&path.join("y.tif"))?;
    let (hz, wz, z) = read_f32_tiff(&path.join("z.tif"))?;
    if h != hy || w != wy || h != hz || w != wz {
        return Err("Mismatched x/y/z TIFF shapes".into());
    }
    let mut grid = TifxyzGrid::from_xyz(h, w, x, y, z);
    let mask_path = path.join("mask.tif");
    if mask_path.exists() {
        let (hm, wm, m) = read_u8_tiff(&mask_path)?;
        if hm != h || wm != w {
            return Err(format!(
                "mask.tif shape ({}, {}) does not match x/y/z shape ({}, {})",
                hm, wm, h, w
            ));
        }
        grid.apply_mask(&m)?;
    }
    let meta_path = path.join("meta.json");
    let raw_meta = if meta_path.exists() {
        Some(fs::read_to_string(&meta_path).map_err(|e| format!("Read meta.json: {}", e))?)
    } else {
        None
    };
    Ok((grid, raw_meta))
}

fn format_source_meta_field(raw_meta: Option<&str>) -> String {
    match raw_meta {
        Some(txt) => {
            let trimmed = trim_json_ws(txt);
            if is_valid_json_object(trimmed) {
                format!(",\n  \"source_meta\": {}", trimmed)
            } else {
                format!(",\n  \"source_meta_invalid_raw\": \"{}\"", json_escape(txt))
            }
        }
        None => String::new(),
    }
}

/// Atomically write a VC3D-compatible tifxyz directory with strict overwrite protection.
pub fn save_tifxyz_dir(
    out_dir: &Path,
    grid: &TifxyzGrid,
    step_vx: f64,
    uuid: &str,
    area_vx2: f64,
    isometry_2279_json: &str,
    flatxyz_iso_json: &str,
    source_meta_raw: Option<&str>,
    overwrite: bool,
) -> Result<(), String> {
    if out_dir.exists() && !overwrite {
        return Err(format!(
            "Refusing to overwrite existing output directory {:?} (pass --overwrite to replace)",
            out_dir
        ));
    }

    let parent = out_dir.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent).map_err(|e| format!("mkdir {:?}: {}", parent, e))?;
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_dir = parent.join(format!(".flatxyz_tmp_{}_{}_{}", std::process::id(), stamp, seq));
    fs::create_dir_all(&tmp_dir).map_err(|e| format!("mkdir staging {:?}: {}", tmp_dir, e))?;

    let write_res = (|| -> Result<(), String> {
        let n = grid.height * grid.width;
        let mut xo = vec![-1.0f32; n];
        let mut yo = vec![-1.0f32; n];
        let mut zo = vec![-1.0f32; n];
        for i in 0..n {
            if grid.valid[i] {
                xo[i] = grid.x[i];
                yo[i] = grid.y[i];
                zo[i] = grid.z[i];
            }
        }
        write_f32_tiff(&tmp_dir.join("x.tif"), grid.height, grid.width, &xo).map_err(|e| format!("x.tif: {}", e))?;
        write_f32_tiff(&tmp_dir.join("y.tif"), grid.height, grid.width, &yo).map_err(|e| format!("y.tif: {}", e))?;
        write_f32_tiff(&tmp_dir.join("z.tif"), grid.height, grid.width, &zo).map_err(|e| format!("z.tif: {}", e))?;
        write_u8_tiff(&tmp_dir.join("mask.tif"), grid.height, grid.width, &grid.valid).map_err(|e| format!("mask.tif: {}", e))?;

        let (bmin, bmax) = grid.bbox();
        let scale = 1.0 / step_vx;
        let fmt_scale = |v: f64| -> String {
            if v == 0.0 || (v.abs() >= 1e-6 && v.abs() < 1e15) {
                format!("{}", v)
            } else {
                format!("{:e}", v)
            }
        };
        let scale_s = fmt_scale(scale);
        let src_field = format_source_meta_field(source_meta_raw);
        let meta = format!(
            "{{\n  \"format\": \"tifxyz\",\n  \"type\": \"seg\",\n  \"uuid\": \"{}\",\n  \"scale\": [{}, {}],\n  \"bbox\": [[{:.4}, {:.4}, {:.4}], [{:.4}, {:.4}, {:.4}]],\n  \"area\": {:.6},\n  \"area_vx2\": {:.6},\n  \"isometry\": {},\n  \"flatxyz_isometry\": {}{}\n}}\n",
            json_escape(uuid),
            scale_s, scale_s,
            bmin[0], bmin[1], bmin[2], bmax[0], bmax[1], bmax[2],
            area_vx2, area_vx2,
            isometry_2279_json,
            flatxyz_iso_json,
            src_field
        );
        if !is_valid_json_object_max_depth(&meta, MAX_OUTPUT_JSON_DEPTH) {
            return Err("Internal error: generated meta.json failed RFC-8259 validation".into());
        }
        fs::write(tmp_dir.join("meta.json"), meta).map_err(|e| format!("meta.json: {}", e))?;
        Ok(())
    })();

    if let Err(e) = write_res {
        let _ = fs::remove_dir_all(&tmp_dir);
        return Err(e);
    }

    if out_dir.exists() {
        fs::remove_dir_all(out_dir).map_err(|e| format!("remove existing {:?}: {}", out_dir, e))?;
    }
    if let Err(e) = fs::rename(&tmp_dir, out_dir) {
        let _ = fs::remove_dir_all(&tmp_dir);
        return Err(format!("publish {:?}: {}", out_dir, e));
    }
    Ok(())
}
