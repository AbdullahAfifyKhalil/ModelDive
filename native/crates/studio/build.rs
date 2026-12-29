//! Build script for `modeldive-studio`: finds the languages in `assets/lang` (every `<code>.tsv`
//! there is one; nothing else lists them), checks the lines that describe them, deduplicates the
//! English keys and compresses the shared key table + each language's values with a clean-room,
//! zero-dependency LZ4 block compressor. The tables are decompressed in ~1 ms on first use.

use std::collections::{BTreeSet, HashMap};
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

#[allow(dead_code)]
#[path = "src/lang/file.rs"]
mod file;
#[path = "src/lang/scan.rs"]
mod scan;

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

/// Stop the build and say what to repair.
fn refuse(path: &Path, line: usize, what: &str) -> ! {
    eprintln!("\n{}:{line}: {what}\n(how a language file is written: docs/translating.md)\n", path.display());
    std::process::exit(1);
}

struct Lang {
    code: String,
    header: file::Header,
    strings: HashMap<String, String>,
}

/// Every language of the folder, in the order of the menus.
fn languages(dir: &Path) -> Vec<Lang> {
    println!("cargo:rerun-if-changed={}", dir.display());
    let mut out = Vec::new();
    for entry in fs::read_dir(dir).unwrap_or_else(|e| panic!("read {}: {e}", dir.display())).flatten() {
        let path = entry.path();
        if path.extension().is_none_or(|e| e != "tsv") {
            continue;
        }
        println!("cargo:rerun-if-changed={}", path.display());
        let code = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        if !file::valid_code(&code) || code == "en" {
            refuse(&path, 1, "the file's name is the language's code, such as sw.tsv or pt-PT.tsv (English is in the code)");
        }
        let text = fs::read_to_string(&path).unwrap_or_else(|e| refuse(&path, 1, &e.to_string()));
        if let Some(at) = text.find('\0') {
            refuse(&path, text[..at].matches('\n').count() + 1, "this is not text (a zero byte)");
        }
        let header = file::header(&text).unwrap_or_else(|p| refuse(&path, p.line, &p.text));
        if header.name.is_none() {
            refuse(&path, 1, "the language's name is missing; the first line should look like: #! name = Kiswahili");
        }
        let strings = file::strings(&text).map(|(_, k, v)| (k, v)).collect();
        out.push(Lang { code, header, strings });
    }
    out.sort_by(|a, b| (a.header.order.unwrap_or(u32::MAX), &a.code).cmp(&(b.header.order.unwrap_or(u32::MAX), &b.code)));
    out
}

/// How soon a person meets the strings of a source file (1 first; see `lang::GROUPS`).
fn group(path: &Path) -> u8 {
    let p = path.to_string_lossy().replace('\\', "/");
    let under = |list: &[&str]| list.iter().any(|d| p.starts_with(d));
    if under(&["views/course", "views/tutorial", "shell/guide", "shell/film", "glossary"]) {
        4
    } else if under(&["shell", "components", "views/app.rs", "app.rs", "lib.rs", "settings.rs"]) {
        1
    } else {
        2
    }
}

/// One text for each key, in the order of the keys, compressed.
fn pack<'a>(keys: &[&'a String], text: impl Fn(&'a String) -> Option<&'a String>) -> Vec<u8> {
    let mut raw = Vec::with_capacity(keys.len() * 28);
    for k in keys {
        raw.extend_from_slice(text(k).map_or(&[][..], |t| t.as_bytes()));
        raw.push(0);
    }
    lz4_compress(&raw)
}

/// The headset page's script: every file of `client/js` in the order of their numbers, as one text.
fn headset_script(manifest_dir: &str, out: &Path) {
    let dir = Path::new(manifest_dir).join("src/xr/client/js");
    println!("cargo:rerun-if-changed={}", dir.display());
    let mut files: Vec<_> = fs::read_dir(&dir).unwrap().flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "js")).collect();
    files.sort();
    assert!(!files.is_empty(), "no script in {}", dir.display());
    let text: String = files.iter().map(|p| fs::read_to_string(p).unwrap()).collect();
    fs::write(out.join("xr.js"), text).unwrap();
}

fn main() {
    let manifest_dir = env::var("CARGO_MANIFEST_DIR").unwrap();
    let out_dir = env::var("OUT_DIR").unwrap();
    film_voice(&manifest_dir, &out_dir);
    let out = Path::new(&out_dir);
    headset_script(&manifest_dir, out);
    let langs = languages(&Path::new(&manifest_dir).join("assets").join("lang"));

    // The English texts, from the complete languages: a mistyped one in a new file is not one.
    let keys: Vec<&String> = langs.iter().filter(|l| l.header.complete == Some(true)).flat_map(|l| l.strings.keys()).collect::<BTreeSet<_>>().into_iter().collect();
    fs::write(out.join("lang_keys.lz4"), pack(&keys, Some)).unwrap();

    // Where each is seen first. A new string always comes with a change in the language files, so
    // this is up to date without watching the whole source folder.
    let mut seen: HashMap<String, u8> = HashMap::new();
    for (path, s) in scan::strings(&Path::new(&manifest_dir).join("src")) {
        let g = seen.entry(s).or_insert(u8::MAX);
        *g = (*g).min(group(&path));
    }
    let groups: Vec<u8> = keys.iter().map(|k| seen.get(*k).copied().unwrap_or(3)).collect();
    fs::write(out.join("lang_groups.lz4"), lz4_compress(&groups)).unwrap();

    let mut list = String::from("/// The languages of `assets/lang`, in the order of the menus.\nstatic BUILT_IN: &[BuiltIn] = &[\n");
    for l in &langs {
        let packed = out.join(format!("lang_{}.lz4", l.code));
        fs::write(&packed, pack(&keys, |k| l.strings.get(k))).unwrap();
        let h = &l.header;
        let _ = writeln!(
            list,
            "    BuiltIn {{ code: {:?}, name: {:?}, rtl: {}, speech: {:?}, zero: {}, decimal: {:?}, thousands: {:?}, complete: {}, values: include_bytes!({:?}) }},",
            l.code,
            h.name.as_deref().unwrap_or(&l.code),
            h.rtl.unwrap_or(false),
            h.speech.as_deref().unwrap_or(&l.code),
            h.zero.unwrap_or(0),
            h.decimal.unwrap_or('.'),
            h.thousands.unwrap_or(','),
            h.complete.unwrap_or(false),
            packed.display().to_string(),
        );
    }
    list.push_str("];\n");
    fs::write(out.join("languages.rs"), list).unwrap();
}
