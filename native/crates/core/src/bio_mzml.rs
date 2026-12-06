//! mzML reader (HUPO-PSI mzML 1.1): spectra with MS level, retention time, precursor m/z and
//! their m/z + intensity arrays (base64; 32- or 64-bit floats; zlib or no compression). A
//! small streaming tag scanner rather than a full XML parser; indexedmzML wrappers are fine
//! (the index is ignored). Numpress compression is reported as unsupported.

use crate::readers::inflate::inflate_max;
use crate::{obj, Json};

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
    let p = tag.find(&format!(" {k}=\""))? + k.len() + 3;
    let e = tag[p..].find('"')?;
    Some(&tag[p..p + e])
}

/// Parse an mzML document.
pub fn read_mzml(data: &[u8]) -> Result<Vec<Spectrum>, String> {
    let t = std::str::from_utf8(data).map_err(|_| "mzML is not UTF-8".to_string())?;
    if !t.contains("<mzML") {
        return Err("not an mzML file".into());
    }
    let mut out = Vec::new();
    let mut pos = 0;
    while let Some(s) = t[pos..].find("<spectrum ") {
        let s = pos + s;
        let e = t[s..].find("</spectrum>").map(|e| s + e).ok_or("unterminated <spectrum>")?;
        let body = &t[s..e];
        pos = e + 11;
        let head = &body[..body.find('>').unwrap_or(body.len())];
        let mut sp = Spectrum { id: attr(head, "id").unwrap_or("").to_string(), ms_level: 1, ..Default::default() };
        let n: usize = attr(head, "defaultArrayLength").and_then(|x| x.parse().ok()).unwrap_or(0);
        // cvParams outside the binary arrays.
        let meta_end = body.find("<binaryDataArrayList").unwrap_or(body.len());
        for p in body[..meta_end].split("<cvParam").skip(1) {
            let acc = attr(p, "accession").unwrap_or("");
            let val = attr(p, "value").unwrap_or("");
            match acc {
                "MS:1000511" => sp.ms_level = val.parse().unwrap_or(1),
                "MS:1000016" => {
                    let v: f64 = val.parse().unwrap_or(0.0);
                    sp.rt = if attr(p, "unitAccession") == Some("UO:0000031") { v * 60.0 } else { v };
                }
                "MS:1000744" => sp.precursor_mz = val.parse().ok(),
                _ => {}
            }
        }
        for arr in body[meta_end..].split("<binaryDataArray ").skip(1) {
            let (mut f64_, mut zlib, mut kind) = (true, false, 0u8);
            for p in arr.split("<cvParam").skip(1) {
                match attr(p, "accession").unwrap_or("") {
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
            let b0 = arr.find("<binary>").map(|i| i + 8).unwrap_or(0);
            let b1 = arr.find("</binary>").unwrap_or(b0);
            let mut raw = base64(&arr[b0..b1])?;
            if zlib && raw.len() > 2 {
                let w = if f64_ { 8 } else { 4 };
                raw = inflate_max(&raw[2..raw.len().saturating_sub(4)], n * w, 1 << 30).map_err(|e| e.to_string())?;
            }
            let vals: Vec<f64> = if f64_ { raw.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect() } else { raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap()) as f64).collect() };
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
