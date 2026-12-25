//! Build script for `modeldive-studio`: deduplicates the 11,280 English i18n keys across all 24
//! `.tsv` tables and compresses the shared key table + each per-language value table with a
//! clean-room, zero-dependency LZ4 block compressor. Cuts ~20 MB from every release binary while
//! keeping all 25 languages embedded and lazily decompressed in ~1 ms on first use.

use std::collections::{BTreeMap, HashMap};
use std::env;
use std::fs;
use std::path::Path;

const CODES: [&str; 24] = [
    "zh", "hi", "es", "ar", "fr", "bn", "pt", "ru", "ur", "id", "de", "ja",
    "tr", "ko", "vi", "it", "fa", "pl", "uk", "nl", "th", "he", "sv", "ms",
];

fn unescape(s: &str) -> String {
    if !s.contains('\\') {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('n') => out.push('\n'),
            Some('t') => out.push('\t'),
            Some(other) => out.push(other),
            None => out.push('\\'),
        }
    }
    out
}

fn parse_tsv(text: &str) -> HashMap<String, String> {
    text.lines()
        .filter(|l| !l.starts_with("# ") && (!l.starts_with('#') || l.contains('\t')))
        .filter_map(|l| {
            let (k, v) = l.split_once('\t')?;
            let v = v.trim_end_matches('\r');
            (!v.trim().is_empty()).then(|| (unescape(k), unescape(v)))
        })
        .collect()
}

/// Clean-room LZ4 block compressor with 4-byte little-endian uncompressed length header.
fn lz4_compress(src: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + src.len() / 2);
    out.extend_from_slice(&(src.len() as u32).to_le_bytes());
    if src.is_empty() {
        return out;
    }
    const HASH_BITS: usize = 16;
    const HASH_SIZE: usize = 1 << HASH_BITS;
    let mut table = vec![0u32; HASH_SIZE];
    let mut ip = 0usize;
    let mut anchor = 0usize;
    let limit = src.len().saturating_sub(12);
    let match_limit = src.len().saturating_sub(5);

    let hash4 = |p: usize| -> usize {
        let v = u32::from_le_bytes([src[p], src[p + 1], src[p + 2], src[p + 3]]);
        ((v.wrapping_mul(2654435761)) >> (32 - HASH_BITS)) as usize
    };

    while ip < limit {
        let h = hash4(ip);
        let cand = table[h] as usize;
        table[h] = ip as u32;

        if cand < ip
            && ip - cand <= 65535
            && src[cand..cand + 4] == src[ip..ip + 4]
        {
            // Found a >=4-byte match; extend it.
            let mut mlen = 4usize;
            while ip + mlen < match_limit && src[cand + mlen] == src[ip + mlen] {
                mlen += 1;
            }
            let lit_len = ip - anchor;
            let token_pos = out.len();
            let lit_tok = lit_len.min(15) as u8;
            let mat_tok = (mlen - 4).min(15) as u8;
            out.push((lit_tok << 4) | mat_tok);
            if lit_len >= 15 {
                let mut rem = lit_len - 15;
                while rem >= 255 {
                    out.push(255);
                    rem -= 255;
                }
                out.push(rem as u8);
            }
            out.extend_from_slice(&src[anchor..ip]);
            let offset = (ip - cand) as u16;
            out.extend_from_slice(&offset.to_le_bytes());
            if mlen - 4 >= 15 {
                let mut rem = mlen - 4 - 15;
                while rem >= 255 {
                    out.push(255);
                    rem -= 255;
                }
                out.push(rem as u8);
            }
            let _ = token_pos;
            ip += mlen;
            anchor = ip;
        } else {
            ip += 1;
        }
    }

    // Final literals sequence.
    let lit_len = src.len() - anchor;
    let lit_tok = lit_len.min(15) as u8;
    out.push(lit_tok << 4);
    if lit_len >= 15 {
        let mut rem = lit_len - 15;
        while rem >= 255 {
            out.push(255);
            rem -= 255;
        }
        out.push(rem as u8);
    }
    out.extend_from_slice(&src[anchor..]);
    out
}

/// The recorded narration of the intro film, if there is any: `assets/film/voice/<lang>/NN.adpcm`.
fn film_voice(manifest_dir: &str, out_dir: &str) {
    let root = Path::new(manifest_dir).join("assets").join("film").join("voice");
    println!("cargo:rerun-if-changed={}", root.display());
    let mut list = Vec::new();
    for lang in fs::read_dir(&root).into_iter().flatten().flatten() {
        let code = lang.file_name().to_string_lossy().into_owned();
        println!("cargo:rerun-if-changed={}", lang.path().display());
        for clip in fs::read_dir(lang.path()).into_iter().flatten().flatten() {
            let path = clip.path();
            let number = path.file_stem().and_then(|s| s.to_str()).and_then(|s| s.parse::<usize>().ok());
            if let (Some(n), Some("adpcm")) = (number, path.extension().and_then(|e| e.to_str())) {
                println!("cargo:rerun-if-changed={}", path.display());
                list.push((code.clone(), n, path));
            }
        }
    }
    list.sort();
    let rows: String = list.iter().map(|(code, n, path)| format!("    ({code:?}, {n}, include_bytes!({:?})),\n", path.display().to_string())).collect();
    fs::write(Path::new(out_dir).join("film_voice.rs"), format!("/// (language, number of the line, file)\npub static CLIPS: &[(&str, usize, &[u8])] = &[\n{rows}];\n")).unwrap();
}

fn main() {
    let manifest_dir = env::var("CARGO_MANIFEST_DIR").unwrap();
    let out_dir = env::var("OUT_DIR").unwrap();
    film_voice(&manifest_dir, &out_dir);
    let lang_dir = Path::new(&manifest_dir).join("assets").join("lang");

    let mut per_lang: Vec<(&str, HashMap<String, String>)> = Vec::with_capacity(CODES.len());
    let mut key_set: BTreeMap<String, usize> = BTreeMap::new();

    for code in CODES {
        let path = lang_dir.join(format!("{code}.tsv"));
        println!("cargo:rerun-if-changed={}", path.display());
        let text = fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        let map = parse_tsv(&text);
        for k in map.keys() {
            key_set.entry(k.clone()).or_insert(0);
        }
        per_lang.push((code, map));
    }

    let keys: Vec<String> = key_set.into_keys().collect();
    let mut raw_keys = Vec::with_capacity(keys.len() * 24);
    for k in &keys {
        raw_keys.extend_from_slice(k.as_bytes());
        raw_keys.push(0);
    }
    let comp_keys = lz4_compress(&raw_keys);
    fs::write(Path::new(&out_dir).join("lang_keys.lz4"), &comp_keys).unwrap();

    for (code, map) in &per_lang {
        let mut raw_vals = Vec::with_capacity(keys.len() * 28);
        for k in &keys {
            if let Some(v) = map.get(k) {
                raw_vals.extend_from_slice(v.as_bytes());
            }
            raw_vals.push(0);
        }
        let comp_vals = lz4_compress(&raw_vals);
        fs::write(Path::new(&out_dir).join(format!("lang_{code}.lz4")), &comp_vals).unwrap();
    }
}
