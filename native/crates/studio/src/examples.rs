//! Small trained models that come with the app, one per kind of model, so every kind can be opened
//! and walked into without a download: a picture classifier, an autoencoder, recurrent networks,
//! a tiny transformer, graph networks and the built-in language model.

use std::path::PathBuf;

use crate::lang::mark;

pub struct Example {
    pub id: &'static str,
    pub name: &'static str,
    /// What kind of model it is, in two or three words.
    pub kind: &'static str,
    /// What it does, in a sentence.
    pub about: &'static str,
    files: &'static [(&'static str, &'static [u8])],
}

macro_rules! file {
    ($f:literal) => {
        ($f, include_bytes!(concat!("../assets/examples/", $f)) as &[u8])
    };
}

/// The language model is generated on first use (`demo_model`), so it has no files here.
pub const EXAMPLES: &[Example] = &[
    Example { id: "language", name: "Demo language model", kind: mark("Language model"), about: mark("Writes text one word at a time (built in, made to look inside, not to chat)"), files: &[] },
    Example { id: "digits", name: "Digit reader (CNN)", kind: mark("Picture classifier"), about: mark("Looks at a small picture and says which digit it is"), files: &[file!("cnn_digits.onnx")] },
    Example { id: "autoencoder", name: "Picture squeezer", kind: mark("Autoencoder"), about: mark("Squeezes a picture into a few numbers and draws it again"), files: &[file!("conv_autoencoder.onnx")] },
    Example { id: "dense", name: "Digit reader (dense)", kind: mark("Dense network"), about: mark("The simplest neural network: every point is joined to every point of the next layer"), files: &[file!("mlp_digits.onnx")] },
    Example { id: "text", name: "Sentence reader", kind: mark("Recurrent network"), about: mark("Reads a sentence forwards and backwards and sorts it"), files: &[file!("bilstm_text.onnx")] },
    Example { id: "wave", name: "Wave reader", kind: mark("Recurrent network"), about: mark("Follows a signal step by step and names its shape"), files: &[file!("gru_wave.onnx")] },
    Example { id: "transformer", name: "Tiny transformer", kind: mark("Transformer"), about: mark("Attention at its smallest: a few words, a few heads"), files: &[file!("tiny_transformer.onnx")] },
    Example { id: "graph", name: "Karate club", kind: mark("Graph network"), about: mark("Sorts the members of a club into groups by who knows whom"), files: &[file!("karate_gcn.pt"), file!("karate_gcn.gnn.json")] },
    Example { id: "molecule", name: "Molecule checker", kind: mark("Graph network"), about: mark("Reads a molecule as atoms and bonds and judges it"), files: &[file!("mutag_gin.pt"), file!("mutag_gin.gnn.json")] },
];

pub fn find(id: &str) -> Option<&'static Example> {
    EXAMPLES.iter().find(|e| e.id == id)
}

fn dir() -> PathBuf {
    crate::settings::dir().join("examples")
}

/// The example an opened path belongs to.
pub fn of(path: &str) -> Option<&'static Example> {
    let p = std::path::Path::new(path);
    if p == crate::demo_model::demo_dir() {
        return find("language");
    }
    let name = p.file_name()?.to_str()?;
    EXAMPLES.iter().find(|e| e.files.first().is_some_and(|(f, _)| *f == name) && p.starts_with(dir().join(e.id)))
}

/// The example on disk (written on first use, and again when a file is not what it should be).
pub fn ensure(e: &Example) -> Result<PathBuf, String> {
    let Some((first, _)) = e.files.first() else { return crate::demo_model::ensure() };
    let dir = dir().join(e.id);
    std::fs::create_dir_all(&dir).map_err(|x| format!("could not create {}: {x}", dir.display()))?;
    for (name, bytes) in e.files {
        let p = dir.join(name);
        if std::fs::read(&p).is_ok_and(|b| b == *bytes) {
            continue;
        }
        let tmp = dir.join(format!(".{name}.{}.tmp", std::process::id()));
        std::fs::write(&tmp, bytes).and_then(|()| std::fs::rename(&tmp, &p)).map_err(|x| format!("could not write {}: {x}", p.display()))?;
    }
    Ok(dir.join(first))
}

/// Ten handwritten digits (8 × 8, 0 to 16 as `0`..`g`) from the UCI "Optical Recognition of
/// Handwritten Digits" set, one of each, for the networks that read a small picture.
const DIGITS: [&str; 10] = [
    "005d910000dfaf5003f20b8004c008800580098004b01c7002e5ac00006da000",
    "000cd500000bg900003fg60007fgg200001gg300001gg600001gg600000bga00",
    "002gd100006fg7000036g8000003g600001dd00006eg400009ggda30004bfga0",
    "029fe93004d89g800006ef30000be2000002fb0000002f400156dg6002ccdb00",
    "000dc000006g700000ff114006ga9fe009gggg40028cg900000dg000000ef100",
    "05cdgg200bgf840008eb100008gge0000166g0000005g300015fd00004fg2000",
    "000ab000009g600000fd000000ea000001fc820000cggga1007gccg40009fc50",
    "0078dgf100774bc000008d100488ff6002bff400000g5000009f100000d50000",
    "004fea100079098000b92d70004fe400006ff10004e1d70007d15d00007egg10",
    "00bc000002gggd0003gcae0001g1cf0000dg9f20000309b000009f40009cd300",
];

/// Digit `k` as a `side` × `side` picture (0 to 1, light on dark).
pub fn digit(k: usize, side: usize) -> Vec<f32> {
    let small: Vec<f32> = DIGITS[k % 10].chars().map(|c| c.to_digit(17).unwrap_or(0) as f32 / 16.0).collect();
    let near = |i: usize| {
        let v = ((i as f32 + 0.5) * 8.0 / side.max(1) as f32 - 0.5).clamp(0.0, 7.0);
        (v as usize, (v as usize + 1).min(7), v.fract())
    };
    let mut out = Vec::with_capacity(side * side);
    for y in 0..side {
        let (y0, y1, fy) = near(y);
        for x in 0..side {
            let (x0, x1, fx) = near(x);
            let row = |r: usize| small[r * 8 + x0] * (1.0 - fx) + small[r * 8 + x1] * fx;
            out.push(row(y0) * (1.0 - fy) + row(y1) * fy);
        }
    }
    out
}

/// Digit `k` as a picture file, for a picture network that was given none.
pub fn picture(k: usize) -> Result<PathBuf, String> {
    const SIDE: usize = 224;
    let px: Vec<u8> = digit(k, SIDE).iter().flat_map(|v| [(v * 255.0) as u8; 3]).collect();
    let d = dir().join("pictures");
    std::fs::create_dir_all(&d).map_err(|e| e.to_string())?;
    let to = d.join(format!("digit-{}.png", k % 10));
    std::fs::write(&to, modeldive_core::datatk::media::encode_png(&modeldive_core::datatk::media::Img { w: SIDE, h: SIDE, c: 3, px })).map_err(|e| e.to_string())?;
    Ok(to)
}

/// A picture drawn by hand (`side` × `side`, 0 to 1), as a file any picture model can open.
pub fn drawn(v: &[f32], side: usize) -> Result<PathBuf, String> {
    const SIDE: usize = 224;
    let px: Vec<u8> = resized(v, side, SIDE).iter().flat_map(|v| [(v.clamp(0.0, 1.0) * 255.0) as u8; 3]).collect();
    let d = dir().join("pictures");
    std::fs::create_dir_all(&d).map_err(|e| e.to_string())?;
    // A name of its own for each drawing: the same name again would not be noticed as another picture.
    let id = px.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ u64::from(*b)).wrapping_mul(0x0100_0000_01b3));
    for old in std::fs::read_dir(&d).into_iter().flatten().flatten().filter(|e| e.file_name().to_string_lossy().starts_with("drawn-")) {
        let _ = std::fs::remove_file(old.path());
    }
    let to = d.join(format!("drawn-{id:016x}.png"));
    std::fs::write(&to, modeldive_core::datatk::media::encode_png(&modeldive_core::datatk::media::Img { w: SIDE, h: SIDE, c: 3, px })).map_err(|e| e.to_string())?;
    Ok(to)
}

/// A square picture at another size, blended between its points.
pub fn resized(v: &[f32], from: usize, to: usize) -> Vec<f32> {
    let near = |i: usize| {
        let p = ((i as f32 + 0.5) * from as f32 / to.max(1) as f32 - 0.5).clamp(0.0, from.saturating_sub(1) as f32);
        (p as usize, (p as usize + 1).min(from.saturating_sub(1)), p.fract())
    };
    let at = |r: usize, c: usize| v.get(r * from + c).copied().unwrap_or(0.0);
    (0..to * to)
        .map(|i| {
            let ((r0, r1, fr), (c0, c1, fc)) = (near(i / to), near(i % to));
            (at(r0, c0) * (1.0 - fc) + at(r0, c1) * fc) * (1.0 - fr) + (at(r1, c0) * (1.0 - fc) + at(r1, c1) * fc) * fr
        })
        .collect()
}

/// A drawing as the headset sends it: a square of digits, 0 (empty) to 9 (full), row by row.
pub fn drawing(text: &str) -> Option<(Vec<f32>, usize)> {
    let v: Vec<f32> = text.chars().map(|c| c.to_digit(10).map(|d| d as f32 / 9.0)).collect::<Option<_>>()?;
    let side = (v.len() as f32).sqrt().round() as usize;
    (side * side == v.len() && (8..=64).contains(&side)).then_some((v, side))
}

/// Something new to read on each run of the sentence reader and the tiny transformer.
pub const SENTENCES: [&str; 4] = ["the cat sat on the mat", "a quick brown fox", "hello world", "pizza with extra cheese"];

/// What answer `i` of an example means, where the file itself does not say.
pub fn answer(id: &str, i: usize) -> Option<String> {
    match id {
        "digits" | "dense" => Some(i.to_string()),
        "wave" => [mark("sine"), mark("square"), mark("saw"), mark("noise")].get(i).map(|w| crate::lang::tr(w)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_drawing_is_read_and_resized() {
        let (v, side) = drawing(&"0099".repeat(16)).unwrap();
        assert_eq!((side, v[0], v[2]), (8, 0.0, 1.0));
        assert_eq!(resized(&v, 8, 28).len(), 28 * 28);
        assert!(resized(&v, 8, 28).iter().any(|x| *x > 0.9));
        assert!(drawing("12").is_none() && drawing("x").is_none());
    }

    #[test]
    fn digits_fill_the_picture_asked_for() {
        assert!(DIGITS.iter().all(|d| d.len() == 64));
        for side in [8, 28] {
            let d = digit(3, side);
            assert_eq!(d.len(), side * side);
            assert!(d.iter().all(|v| (0.0..=1.0).contains(v)) && d.iter().any(|v| *v > 0.8));
        }
    }

    #[test]
    fn every_example_is_its_own_and_is_a_kind_the_app_runs() {
        let mut ids: Vec<_> = EXAMPLES.iter().map(|e| e.id).collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), EXAMPLES.len());
        let root = std::env::temp_dir().join(format!("modeldive-examples-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        for e in EXAMPLES.iter().filter(|e| !e.files.is_empty()) {
            for (name, bytes) in e.files {
                std::fs::write(root.join(name), bytes).unwrap();
            }
            let d = modeldive_engine::kind::detect(&root.join(e.files[0].0));
            assert_ne!(d.kind, modeldive_engine::kind::ModelKind::Unknown, "{}: {}", e.id, d.description);
        }
        std::fs::remove_dir_all(&root).unwrap();
    }
}
