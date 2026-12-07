//! mzML reader (HUPO-PSI mzML 1.1): spectra with MS level, retention time, precursor m/z and
//! their m/z + intensity arrays (base64; 32- or 64-bit floats; zlib or no compression). A
//! small streaming tag scanner rather than a full XML parser; indexedmzML wrappers are fine
//! (the index is ignored). Numpress compression is reported as unsupported.

use std::collections::HashMap;

use crate::readers::inflate::inflate_max;
use crate::{obj, Json};

const MAX_MZML_ARRAY_BYTES: usize = 256 << 20;

fn adler32(data: &[u8]) -> u32 {
    const MOD: u32 = 65_521;
    let (mut s1, mut s2) = (1u32, 0u32);
    for chunk in data.chunks(5552) {
        for &b in chunk {
            s1 += b as u32;
            s2 += s1;
        }
        s1 %= MOD;
        s2 %= MOD;
    }
    (s2 << 16) | s1
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Spectrum {
    pub id: String,
    pub ms_level: u8,
    /// Retention time in seconds.
    pub rt: f64,
    pub precursor_mz: Option<f64>,
    pub mz: Vec<f64>,
    pub intensity: Vec<f64>,
}

impl Spectrum {
    pub fn tic(&self) -> f64 {
        self.intensity.iter().sum()
    }
    pub fn base_peak(&self) -> Option<(f64, f64)> {
        self.mz.iter().copied().zip(self.intensity.iter().copied()).max_by(|a, b| a.1.total_cmp(&b.1))
    }
}

pub fn base64(s: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(s.len() * 3 / 4);
    let (mut acc, mut bits) = (0u32, 0);
    for c in s.bytes() {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' | b'\n' | b'\r' | b' ' | b'\t' => continue,
            _ => return Err(format!("bad base64 character {:?}", c as char)),
        } as u32;
        acc = acc << 6 | v;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
        }
    }
    Ok(out)
}

fn attr<'a>(tag: &'a str, k: &str) -> Option<&'a str> {
    for quote in ['"', '\''] {
        let needle = format!("{k}={quote}");
        let mut from = 0;
        while let Some(rel) = tag[from..].find(&needle) {
            let start = from + rel;
            let boundary_ok = start == 0 || tag.as_bytes()[start - 1].is_ascii_whitespace();
            let val_start = start + needle.len();
            if boundary_ok {
                let end = tag.get(val_start..)?.find(quote)?;
                return Some(&tag[val_start..val_start + end]);
            }
            from = val_start;
        }
    }
    None
}

#[derive(Clone, Copy)]
struct CvParam<'a> {
    accession: &'a str,
    value: &'a str,
    unit_accession: Option<&'a str>,
}

fn parse_inline_cv_params<'a>(frag: &'a str, out: &mut Vec<CvParam<'a>>) {
    for p in frag.split("<cvParam").skip(1) {
        let tag = &p[..p.find('>').unwrap_or(p.len())];
        out.push(CvParam {
            accession: attr(tag, "accession").unwrap_or(""),
            value: attr(tag, "value").unwrap_or(""),
            unit_accession: attr(tag, "unitAccession"),
        });
    }
}

fn parse_param_groups<'a>(t: &'a str) -> HashMap<&'a str, Vec<CvParam<'a>>> {
    let mut groups = HashMap::new();
    let mut pos = 0;
    while let Some(rel) = t[pos..].find("<referenceableParamGroup") {
        let s = pos + rel;
        let after = s + "<referenceableParamGroup".len();
        let next = t.as_bytes().get(after).copied();
        if !matches!(next, Some(b' ' | b'\t' | b'\r' | b'\n' | b'>')) {
            pos = after;
            continue;
        }
        let Some(end_rel) = t[s..].find("</referenceableParamGroup>") else {
            break;
        };
        let body = &t[s..s + end_rel];
        pos = s + end_rel + "</referenceableParamGroup>".len();
        let head = &body[..body.find('>').unwrap_or(body.len())];
        if let Some(id) = attr(head, "id") {
            let mut params = Vec::new();
            parse_inline_cv_params(body, &mut params);
            groups.insert(id, params);
        }
    }
    groups
}

fn collect_cv_params<'a>(frag: &'a str, groups: &HashMap<&'a str, Vec<CvParam<'a>>>) -> Vec<CvParam<'a>> {
    let mut out = Vec::new();
    for r in frag.split("<referenceableParamGroupRef").skip(1) {
        let tag = &r[..r.find('>').unwrap_or(r.len())];
        if let Some(id) = attr(tag, "ref") {
            if let Some(list) = groups.get(id) {
                out.extend_from_slice(list);
            }
        }
    }
    parse_inline_cv_params(frag, &mut out);
    out
}

fn find_open_tag(haystack: &str, name: &str) -> Option<usize> {
    let mut from = 0;
    while let Some(rel) = haystack[from..].find(name) {
        let idx = from + rel;
        let after = idx + name.len();
        if matches!(haystack.as_bytes().get(after), Some(b' ' | b'\t' | b'\r' | b'\n' | b'>')) {
            return Some(idx);
        }
        from = after;
    }
    None
}

/// Parse an mzML document.
pub fn read_mzml(data: &[u8]) -> Result<Vec<Spectrum>, String> {
    let t = std::str::from_utf8(data).map_err(|_| "mzML is not UTF-8".to_string())?;
    if !t.contains("<mzML") {
        return Err("not an mzML file".into());
    }
    let groups = parse_param_groups(t);
    let mut out = Vec::new();
    let mut pos = 0;
    while let Some(rel) = find_open_tag(&t[pos..], "<spectrum") {
        let s = pos + rel;
        let e = t[s..].find("</spectrum>").map(|e| s + e).ok_or("unterminated <spectrum>")?;
        let body = &t[s..e];
        pos = e + 11;
        let head = &body[..body.find('>').unwrap_or(body.len())];
        let mut sp = Spectrum { id: attr(head, "id").unwrap_or("").to_string(), ms_level: 1, ..Default::default() };
        let n: usize = attr(head, "defaultArrayLength").and_then(|x| x.parse().ok()).unwrap_or(0);
        // cvParams outside the binary arrays (including resolved referenceableParamGroupRef).
        let meta_end = body.find("<binaryDataArrayList").unwrap_or(body.len());
        for p in collect_cv_params(&body[..meta_end], &groups) {
            match p.accession {
                "MS:1000511" => sp.ms_level = p.value.parse().unwrap_or(1),
                "MS:1000016" => {
                    let v: f64 = p.value.parse().unwrap_or(0.0);
                    sp.rt = if p.unit_accession == Some("UO:0000031") { v * 60.0 } else { v };
                }
                "MS:1000744" => sp.precursor_mz = p.value.parse().ok(),
                _ => {}
            }
        }
        let arrays_sec = &body[meta_end..];
        let mut apos = 0;
        while let Some(arel) = find_open_tag(&arrays_sec[apos..], "<binaryDataArray") {
            let a_start = apos + arel;
            let a_end = arrays_sec[a_start..]
                .find("</binaryDataArray>")
                .map(|k| a_start + k)
                .unwrap_or(arrays_sec.len());
            let arr = &arrays_sec[a_start..a_end];
            apos = a_end.saturating_add("</binaryDataArray>".len()).min(arrays_sec.len());

            let (mut f64_, mut zlib, mut kind) = (true, false, 0u8);
            for p in collect_cv_params(arr, &groups) {
                match p.accession {
                    "MS:1000521" => f64_ = false,
                    "MS:1000523" => f64_ = true,
                    "MS:1000574" => zlib = true,
                    "MS:1000576" => zlib = false,
                    "MS:1002312" | "MS:1002313" | "MS:1002314" => return Err("MS-Numpress compression is not supported".into()),
                    "MS:1000514" => kind = 1,
                    "MS:1000515" => kind = 2,
                    _ => {}
                }
            }
            let b64 = match arr.find("<binary>") {
                Some(i) => {
                    let b0 = i + 8;
                    let b1 = arr[b0..].find("</binary>").map(|k| b0 + k).unwrap_or(b0);
                    &arr[b0..b1]
                }
                None => "",
            };
            let mut raw = base64(b64)?;
            let w = if f64_ { 8usize } else { 4 };
            if zlib && !raw.is_empty() {
                if raw.len() < 6 {
                    return Err("mzML: truncated zlib binary data array".into());
                }
                let cmf = raw[0];
                let flg = raw[1];
                if (cmf & 0x0f) != 8 || (cmf >> 4) > 7 || ((u16::from(cmf) * 256 + u16::from(flg)) % 31) != 0 {
                    return Err("mzML: invalid zlib header".into());
                }
                if flg & 0x20 != 0 {
                    return Err("mzML: zlib preset dictionary is not supported".into());
                }
                let expected = n.checked_mul(w).ok_or("mzML: binary array size overflow")?;
                if expected > MAX_MZML_ARRAY_BYTES {
                    return Err(format!("mzML: binary array size {expected} exceeds limit"));
                }
                let want_adler = u32::from_be_bytes([raw[raw.len() - 4], raw[raw.len() - 3], raw[raw.len() - 2], raw[raw.len() - 1]]);
                let decompressed = inflate_max(&raw[2..raw.len() - 4], expected, MAX_MZML_ARRAY_BYTES).map_err(|e| e.to_string())?;
                if adler32(&decompressed) != want_adler {
                    return Err("mzML: zlib Adler-32 checksum mismatch".into());
                }
                raw = decompressed;
            }
            let vals: Vec<f64> = if f64_ {
                raw.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect()
            } else {
                raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap()) as f64).collect()
            };
            match kind {
                1 => sp.mz = vals,
                2 => sp.intensity = vals,
                _ => {}
            }
        }
        if sp.mz.len() != sp.intensity.len() {
            return Err(format!("spectrum {}: {} m/z values but {} intensities", sp.id, sp.mz.len(), sp.intensity.len()));
        }
        out.push(sp);
    }
    Ok(out)
}

pub fn summary(s: &[Spectrum]) -> Json {
    let ms2 = s.iter().filter(|x| x.ms_level >= 2).count();
    obj! { "format" => "mzML", "spectra" => s.len(), "ms1" => s.len() - ms2, "ms2" => ms2, "peaks" => s.iter().map(|x| x.mz.len()).sum::<usize>(),
        "rt_max_s" => s.iter().map(|x| x.rt).fold(0.0, f64::max) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_known() {
        assert_eq!(base64("TWFu").unwrap(), b"Man");
        assert_eq!(base64("TWE=").unwrap(), b"Ma");
    }

    /// Python-written fixture (`native/.work/bio2/scripts/mk_mzml.py`, stdlib zlib + base64).
    #[test]
    fn mzml_fixture() {
        let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../.work/bio2/fix");
        let Ok(x) = std::fs::read(dir.join("tiny.mzML")) else {
            eprintln!("skipping: no mzML fixture");
            return;
        };
        let exp = Json::parse(&std::fs::read_to_string(dir.join("tiny.mzML.expected.json")).unwrap()).unwrap();
        let s = read_mzml(&x).unwrap();
        let want = exp.get("spectra").and_then(Json::as_array).unwrap();
        assert_eq!(s.len(), want.len());
        for (a, b) in s.iter().zip(want) {
            assert_eq!(a.ms_level as i64, b.get("ms_level").and_then(Json::as_i64).unwrap());
            assert!((a.rt - b.get("rt").and_then(Json::as_f64).unwrap()).abs() < 1e-9);
            assert_eq!(a.mz.len() as i64, b.get("n").and_then(Json::as_i64).unwrap());
            assert!((a.tic() - b.get("tic").and_then(Json::as_f64).unwrap()).abs() < 1e-3 * a.tic().max(1.0));
            assert!((a.base_peak().unwrap().0 - b.get("base_mz").and_then(Json::as_f64).unwrap()).abs() < 1e-4);
            assert_eq!(a.precursor_mz.is_some(), b.get("precursor").is_some_and(|p| !matches!(p, Json::Null)));
        }
    }
}
