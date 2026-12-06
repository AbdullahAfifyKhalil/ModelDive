//! A small animated-GIF encoder (GIF89a, global 256-colour palette, LZW, looping) for the Math
//! view's recorded frames. Frames are palette indices, one byte per pixel.

/// Encode `frames` (each `w*h` palette indices) with `palette` (≤256 RGB triples) and a delay in
/// hundredths of a second per frame.
pub fn encode(w: u16, h: u16, palette: &[[u8; 3]], frames: &[Vec<u8>], delay_cs: u16) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"GIF89a");
    out.extend_from_slice(&w.to_le_bytes());
    out.extend_from_slice(&h.to_le_bytes());
    out.push(0xF7); // global table, 8 bits colour resolution, 256 entries
    out.extend_from_slice(&[0, 0]);
    for i in 0..256 {
        out.extend_from_slice(&palette.get(i).copied().unwrap_or([0, 0, 0]));
    }
    // Netscape loop extension: loop forever.
    out.extend_from_slice(&[0x21, 0xFF, 11]);
    out.extend_from_slice(b"NETSCAPE2.0");
    out.extend_from_slice(&[3, 1, 0, 0, 0]);
    for f in frames {
        out.extend_from_slice(&[0x21, 0xF9, 4, 0x04]);
        out.extend_from_slice(&delay_cs.to_le_bytes());
        out.extend_from_slice(&[0, 0]);
        out.push(0x2C);
        out.extend_from_slice(&[0, 0, 0, 0]);
        out.extend_from_slice(&w.to_le_bytes());
        out.extend_from_slice(&h.to_le_bytes());
        out.push(0);
        out.push(8);
        let data = lzw(f, 8);
        for c in data.chunks(255) {
            out.push(c.len() as u8);
            out.extend_from_slice(c);
        }
        out.push(0);
    }
    out.push(0x3B);
    out
}

/// GIF-flavoured LZW (variable code width up to 12 bits, clear on a full table).
pub fn lzw(data: &[u8], min: u8) -> Vec<u8> {
    let clear = 1u32 << min;
    let eoi = clear + 1;
    let mut table: std::collections::HashMap<(u32, u8), u32> = std::collections::HashMap::new();
    let mut next = eoi + 1;
    let mut width = min as u32 + 1;
    let (mut bits, mut nbits, mut out) = (0u64, 0u32, Vec::new());
    let emit = |code: u32, width: u32, bits: &mut u64, nbits: &mut u32, out: &mut Vec<u8>| {
        *bits |= (code as u64) << *nbits;
        *nbits += width;
        while *nbits >= 8 {
            out.push(*bits as u8);
            *bits >>= 8;
            *nbits -= 8;
        }
    };
    emit(clear, width, &mut bits, &mut nbits, &mut out);
    let mut cur: Option<u32> = None;
    for &b in data {
        let Some(c) = cur else {
            cur = Some(b as u32);
            continue;
        };
        if let Some(&n) = table.get(&(c, b)) {
            cur = Some(n);
            continue;
        }
        emit(c, width, &mut bits, &mut nbits, &mut out);
        if next < 4096 {
            table.insert((c, b), next);
            next += 1;
            if next > (1 << width) && width < 12 {
                width += 1;
            }
        } else {
            emit(clear, width, &mut bits, &mut nbits, &mut out);
            table.clear();
            next = eoi + 1;
            width = min as u32 + 1;
        }
        cur = Some(b as u32);
    }
    if let Some(c) = cur {
        emit(c, width, &mut bits, &mut nbits, &mut out);
    }
    emit(eoi, width, &mut bits, &mut nbits, &mut out);
    if nbits > 0 {
        out.push(bits as u8);
    }
    out
}

/// A decoder for the same stream (used by the tests to round-trip).
pub fn unlzw(data: &[u8], min: u8) -> Vec<u8> {
    let clear = 1u32 << min;
    let eoi = clear + 1;
    let fresh = || -> Vec<Vec<u8>> { (0..clear).map(|i| vec![i as u8]).chain([vec![], vec![]]).collect() };
    let mut dict = fresh();
    let mut width = min as u32 + 1;
    let (mut bits, mut nbits, mut pos) = (0u64, 0u32, 0usize);
    let mut prev: Option<Vec<u8>> = None;
    let mut out = Vec::new();
    loop {
        while nbits < width {
            if pos >= data.len() {
                return out;
            }
            bits |= (data[pos] as u64) << nbits;
            pos += 1;
            nbits += 8;
        }
        let code = (bits & ((1 << width) - 1)) as u32;
        bits >>= width;
        nbits -= width;
        if code == clear {
            dict = fresh();
            width = min as u32 + 1;
            prev = None;
            continue;
        }
        if code == eoi {
            return out;
        }
        let entry = if (code as usize) < dict.len() {
            dict[code as usize].clone()
        } else {
            let p = prev.clone().unwrap_or_default();
            let mut e = p.clone();
            e.push(p[0]);
            e
        };
        out.extend_from_slice(&entry);
        if let Some(p) = prev {
            if dict.len() < 4096 {
                let mut n = p;
                n.push(entry[0]);
                dict.push(n);
                if dict.len() == (1 << width) && width < 12 {
                    width += 1;
                }
            }
        }
        prev = Some(entry);
    }
}

/// A 256-step diverging ramp (blue → white → red) for heatmap frames.
pub fn diverging() -> Vec<[u8; 3]> {
    (0..256)
        .map(|i| {
            let x = i as f32 / 255.0 * 2.0 - 1.0;
            let (a, b) = if x < 0.0 { ([49.0, 104.0, 196.0], -x) } else { ([214.0, 69.0, 65.0], x) };
            let m = |c: f32| (255.0 + (c - 255.0) * b).round() as u8;
            [m(a[0]), m(a[1]), m(a[2])]
        })
        .collect()
}

/// Recorded frames of one value as an animated GIF heatmap (`cols` wide, cells scaled up).
pub fn from_recording(rec: &super::live::Recording, name: &str, cols: usize, cell: usize) -> Option<Vec<u8>> {
    let vals: Vec<&Vec<f32>> = rec.frames.iter().filter_map(|f| f.values.iter().find(|(n, _)| n == name).map(|(_, v)| v)).collect();
    let n = vals.first()?.len();
    let cols = cols.max(1);
    let rows = n.div_ceil(cols);
    let amax = vals.iter().flat_map(|v| v.iter()).fold(1e-12f32, |a, x| a.max(x.abs()));
    let (w, h) = (cols * cell, rows * cell);
    let frames: Vec<Vec<u8>> = vals
        .iter()
        .map(|v| {
            let mut px = vec![127u8; w * h];
            for (i, x) in v.iter().enumerate() {
                let c = ((x / amax * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
                let (r0, c0) = (i / cols * cell, i % cols * cell);
                for y in r0..r0 + cell {
                    px[y * w + c0..y * w + c0 + cell].fill(c);
                }
            }
            px
        })
        .collect();
    Some(encode(w as u16, h as u16, &diverging(), &frames, 20))
}
