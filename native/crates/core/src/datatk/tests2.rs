//! Round-two toolkit results against Pillow 12.3 / SciPy 1.18 / scikit-learn 1.9 and NumPy
//! re-implementations of librosa / imagehash (`research/test-models/make_datatk2.py`).

use super::frame::{Data, Frame};
use super::ops::{apply, Env};
use super::{audio, chart, checks, image, media};
use crate::{obj, Json};

fn dir() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/datatk/testdata")
}

fn reference() -> &'static Json {
    static R: std::sync::OnceLock<Json> = std::sync::OnceLock::new();
    R.get_or_init(|| Json::parse(include_str!("testdata/reference2.json")).unwrap())
}

fn r(k: &str) -> &'static Json {
    reference().get(k).unwrap_or_else(|| panic!("no reference {k}"))
}

fn v(j: &Json) -> Vec<f64> {
    j.as_array().unwrap().iter().map(|x| x.as_f64().unwrap_or(f64::NAN)).collect()
}

fn img() -> media::Img {
    media::read_image(&dir().join("img.ppm")).unwrap()
}

fn scratch(name: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("modeldive-datatk2-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d.join(name)
}

#[test]
fn png_decoder_reads_pillow_files() {
    let a = img();
    let b = media::read_image(&dir().join("img.png")).unwrap();
    assert_eq!(a, b);
    let c = media::read_image(&dir().join("img_rgba.png")).unwrap();
    assert_eq!(c.c, 4);
    for i in 0..a.w * a.h {
        assert_eq!(&c.px[i * 4..i * 4 + 3], &a.px[i * 3..i * 3 + 3]);
        assert_eq!(c.px[i * 4 + 3] as usize, i % 256);
    }
    // Our PNG writer round-trips through our reader.
    let p = scratch("rt.png");
    media::write_image(&a, &p).unwrap();
    assert_eq!(media::read_image(&p).unwrap(), a);
}

#[test]
fn resize_is_bit_exact_with_pillow() {
    let a = img();
    let mut worst = 0i32;
    for (k, want) in r("resize").as_object().unwrap() {
        let (name, size) = k.split_once('_').unwrap();
        let (w, h) = size.split_once('x').unwrap();
        let got = image::resize(&a, w.parse().unwrap(), h.parse().unwrap(), image::Filter::parse(name));
        let want = v(want);
        assert_eq!(got.px.len(), want.len(), "{k}");
        for (g, w) in got.px.iter().zip(&want) {
            worst = worst.max((*g as i32 - *w as i32).abs());
        }
        assert!(worst == 0, "{k}: max difference {worst}");
    }
}

#[test]
fn colour_conversions_match_pillow() {
    let a = img();
    assert_eq!(image::gray(&a).px.iter().map(|&x| x as f64).collect::<Vec<_>>(), v(r("gray")));
    let hsv = image::hsv(&a);
    let want = v(r("hsv"));
    let diff = hsv.px.iter().zip(&want).map(|(g, w)| (*g as f64 - w).abs()).fold(0.0, f64::max);
    assert!(diff <= 1.0, "hsv max difference {diff}");
    let y = image::ycbcr(&a);
    let want = v(r("ycbcr_pil"));
    let diff = y.px.iter().zip(&want).map(|(g, w)| (*g as f64 - w).abs()).fold(0.0, f64::max);
    assert!(diff <= 1.0, "ycbcr max difference {diff} (Pillow uses fixed-point tables)");
}

#[test]
fn quality_and_hashes_match_scipy_and_imagehash() {
    let a = img();
    let b = media::read_image(&dir().join("img_blur.ppm")).unwrap();
    let s = image::sharpness(&a);
    assert!((s - r("sharpness").as_f64().unwrap()).abs() < 1e-9 * s, "{s}");
    assert!((image::sharpness(&b) - r("sharpness_blur").as_f64().unwrap()).abs() < 1e-9 * s);
    assert_eq!(format!("{:016x}", image::phash(&a)), r("phash").as_str().unwrap());
    assert_eq!(format!("{:016x}", image::ahash(&a)), r("ahash").as_str().unwrap());
    assert_eq!(format!("{:016x}", image::dhash(&a)), r("dhash").as_str().unwrap());
    assert_eq!(format!("{:016x}", image::phash(&b)), r("phash_blur").as_str().unwrap());
    // Augmentations are deterministic per seed and differ between seeds.
    let spec = obj! {"flip" => 0.5, "crop" => 0.7, "brightness" => 0.3, "contrast" => 0.3, "noise" => 4.0};
    assert_eq!(image::augment(&a, &spec, 3), image::augment(&a, &spec, 3));
    assert_ne!(image::augment(&a, &spec, 3), image::augment(&a, &spec, 4));
    let cc = image::center_crop(&a, 20, 10);
    assert_eq!(cc.at(0, 0, 0), a.at(10, 10, 0));
    let t = image::normalise(&a, &image::IMAGENET_MEAN, &image::IMAGENET_STD);
    assert!((t[a.w * a.h] - (a.at(0, 0, 1) as f32 / 255.0 - 0.456) / 0.224).abs() < 1e-6);
}

fn tone() -> media::Sound {
    media::read_sound(&dir().join("tone.wav")).unwrap()
}

fn assert_close(got: &[f64], want: &[f64], tol: f64, what: &str) {
    assert_eq!(got.len(), want.len(), "{what} lengths");
    let scale = want.iter().fold(0f64, |a, b| a.max(b.abs())).max(1e-12);
    for (i, (a, b)) in got.iter().zip(want).enumerate() {
        assert!((a - b).abs() <= tol * scale, "{what}[{i}]: {a} vs {b}");
    }
}

#[test]
fn resample_poly_matches_scipy() {
    let y = tone();
    let rs = audio::resample_poly(&y.channels[0], 16000, 22050);
    assert_eq!(rs.len() as i64, r("resample_len").as_i64().unwrap());
    let got: Vec<f64> = rs.iter().step_by(7).take(v(r("resample_head")).len()).map(|&x| x as f64).collect();
    assert_close(&got, &v(r("resample_head")), 1e-5, "resample head");
    assert_close(&rs[8000..8200].iter().map(|&x| x as f64).collect::<Vec<_>>(), &v(r("resample_mid")), 1e-5, "resample mid");
    let r32 = audio::resample_poly(&y.channels[0][..3000], 3, 2);
    assert_close(&r32[..600].iter().map(|&x| x as f64).collect::<Vec<_>>(), &v(r("resample_3_2")), 1e-5, "3/2");
}

#[test]
fn trim_mel_and_mfcc_match_librosa_definitions() {
    let y = tone();
    let x = &y.channels[0];
    let t60 = v(r("trim_60"));
    assert_eq!(audio::trim_bounds(x, 60.0, 2048, 512), (t60[0] as usize, t60[1] as usize));
    let t30 = v(r("trim_30"));
    assert_eq!(audio::trim_bounds(x, 30.0, 2048, 512), (t30[0] as usize, t30[1] as usize));
    let fb = audio::mel_filters(22050.0, 2048, 128, 0.0, 11025.0);
    assert_close(&fb[10], &v(r("mel_fb_row10")), 1e-9, "mel row");
    let sum: f64 = fb.iter().flatten().sum();
    assert!((sum - r("mel_fb_sum").as_f64().unwrap()).abs() < 1e-9 * sum);
    let s = audio::melspectrogram(x, 22050, 2048, 512, 128);
    assert_eq!(s.len() as i64, r("mel_frames").as_i64().unwrap());
    assert_close(&s[20], &v(r("mel_frame20")), 1e-6, "mel frame");
    let m = audio::mfcc(x, 22050, 20, 128);
    assert_close(&m[20], &v(r("mfcc_frame20")), 1e-6, "mfcc 20");
    assert_close(&m[3], &v(r("mfcc_frame3")), 1e-6, "mfcc 3");
    let q = audio::quality(&y);
    let sil = q.get("silence").unwrap().as_f64().unwrap();
    assert!(sil > 0.3 && sil < 0.6, "silence {sil}");
    assert!(q.get("snr_db").unwrap().as_f64().unwrap() > 30.0);
    // WAV round trip (16-bit).
    let p = scratch("rt.wav");
    media::write_sound(&y, &p).unwrap();
    assert_eq!(media::read_sound(&p).unwrap(), y);
}

#[test]
fn drift_tests_match_scipy() {
    let k = r("ks");
    let (a, b) = (v(k.get("a").unwrap()), v(k.get("b").unwrap()));
    let (d, p) = checks::ks_2samp(&a, &b);
    assert!((d - k.get("d").unwrap().as_f64().unwrap()).abs() < 1e-12);
    assert!((p - k.get("p_asymp").unwrap().as_f64().unwrap()).abs() < 1e-10, "{p}");
    assert!((checks::psi_numeric(&a, &b, 10) - r("psi").as_f64().unwrap()).abs() < 1e-12);
    let c = r("chi2");
    let tab: Vec<Vec<f64>> = c.get("table").unwrap().as_array().unwrap().iter().map(v).collect();
    let (chi, p, dof) = checks::chi2_contingency(&tab);
    assert!((chi - c.get("chi2").unwrap().as_f64().unwrap()).abs() < 1e-10);
    assert!((p - c.get("p").unwrap().as_f64().unwrap()).abs() < 1e-10);
    assert_eq!(dof as i64, c.get("dof").unwrap().as_i64().unwrap());
    let (chi, p, _) = checks::chi2_contingency(&[vec![12.0, 30.0], vec![25.0, 18.0]]);
    assert!((chi - r("chi2_yates").get("chi2").unwrap().as_f64().unwrap()).abs() < 1e-10);
    assert!((p - r("chi2_yates").get("p").unwrap().as_f64().unwrap()).abs() < 1e-10);
    for ((x, k), want) in [(3.2, 1.0), (7.5, 4.0), (40.0, 30.0), (0.5, 2.0)].iter().zip(v(r("chi2_sf"))) {
        assert!((checks::chi2_sf(*x, *k) - want).abs() < 1e-12, "chi2 sf {x} {k}");
    }
    for (x, want) in [0.3, 0.8, 1.0, 1.2, 1.7, 2.5].iter().zip(v(r("kstwobign"))) {
        assert!((checks::kolmogorov_sf(*x) - want).abs() < 1e-12, "kstwobign {x}");
    }
}

fn anomaly_x() -> (Vec<f64>, usize) {
    let rows = r("anomaly").get("x").unwrap().as_array().unwrap();
    (rows.iter().flat_map(v).collect(), 3)
}

#[test]
fn lof_matches_sklearn_and_iforest_agrees() {
    let (x, p) = anomaly_x();
    let lof = checks::lof(&x, p, 20);
    let want = v(r("anomaly").get("lof").unwrap());
    assert_close(&lof, &want, 1e-9, "lof");
    let iso = checks::isolation_forest(&x, p, 100, 0);
    let sk = v(r("anomaly").get("iforest").unwrap());
    let rho = super::stats::spearman(&iso, &sk);
    assert!(rho > 0.9, "isolation forest rank agreement with sklearn {rho}");
    let mut idx: Vec<usize> = (0..iso.len()).collect();
    idx.sort_by(|&a, &b| iso[b].total_cmp(&iso[a]));
    let top: std::collections::HashSet<usize> = idx[..8].iter().copied().collect();
    assert!((0..8).filter(|i| top.contains(i)).count() >= 7, "planted outliers in the top 8: {:?}", &idx[..8]);
}

#[test]
fn iterative_imputer_matches_sklearn() {
    let it = r("iterative");
    let rows = it.get("x").unwrap().as_array().unwrap();
    let names = ["a", "b", "c", "d"];
    let mut f = Frame::new(names.iter().enumerate().map(|(j, n)| super::frame::Column { name: n.to_string(), data: Data::Num(rows.iter().map(|r| r.as_array().unwrap()[j].as_f64().unwrap_or(f64::NAN)).collect()) }).collect());
    let filled = checks::iterative_impute(&mut f, &names.map(String::from), 10).unwrap();
    assert!(filled > 0);
    let want = it.get("filled").unwrap().as_array().unwrap();
    let mut worst = 0f64;
    for (i, w) in want.iter().enumerate() {
        for (j, n) in names.iter().enumerate() {
            worst = worst.max((f.col(n).unwrap().data.to_f64()[i] - w.as_array().unwrap()[j].as_f64().unwrap()).abs());
        }
    }
    assert!(worst < 1e-6, "IterativeImputer max difference {worst}");
}

#[test]
fn schema_units_and_leakage() {
    let f = Frame::from_rows(&[
        obj! {"id" => 1, "w" => "5 kg", "len" => "5 ft 11 in", "city" => "Cairo", "split" => "train", "y" => "a"},
        obj! {"id" => 2, "w" => "1200 g", "len" => "180cm", "city" => "Paris", "split" => "train", "y" => "b"},
        obj! {"id" => 2, "w" => "2.2 lb", "len" => "2 m", "city" => "Rome", "split" => "test", "y" => "a"},
        obj! {"id" => 1, "w" => "5 kg", "len" => "5 ft 11 in", "city" => "Cairo", "split" => "test", "y" => "a"},
    ]);
    assert!((checks::convert("5 ft 11 in", "cm", "").unwrap() - 180.34).abs() < 1e-9);
    assert!((checks::convert("2.2 lb", "kg", "").unwrap() - 0.997_903_214).abs() < 1e-8);
    assert!((checks::convert("100 °F", "c", "").unwrap() - 37.777_777_777).abs() < 1e-8);
    assert!((checks::convert("1.5 GiB", "MB", "").unwrap() - 1_610.612_736).abs() < 1e-6);
    assert!(checks::convert("5 kg", "m", "").is_none());
    let schema = obj! {"id" => obj! {"type" => "integer", "unique" => true, "min" => 1}, "city" => obj! {"allowed" => Json::Array(vec!["Cairo".into(), "Paris".into()])}};
    let (ok, found) = checks::validate(&f, &schema).unwrap();
    assert_eq!(ok, vec![true, true, false, false]);
    assert_eq!(found.as_array().unwrap().len(), 2);
    let lk = checks::leakage(&f, "split", &[], "", "").unwrap();
    assert_eq!(lk.get("duplicate_rows").unwrap().as_i64(), Some(1));
    assert!(checks::glob("img_*.p?g", "img_001.png") && !checks::glob("img_*.png", "im_1.png"));
    let mut env = Env::default();
    let (g, _) = apply(&obj! {"op" => "parse_units", "columns" => "w", "to" => "kg"}, f.clone(), &mut env).unwrap();
    assert_eq!(g.col("w").unwrap().data.to_f64()[1], 1.2);
    let (g, rep) = apply(&obj! {"op" => "relabel", "column" => "y", "fixes" => Json::Array(vec![obj! {"row" => 1, "to" => "a"}])}, f, &mut env).unwrap();
    assert_eq!(g.col("y").unwrap().data.cell(1).text(), "a");
    assert_eq!(rep.get("fixed").unwrap().as_i64(), Some(1));
}

#[test]
fn image_and_audio_steps_run_on_path_columns() {
    let f = Frame::from_rows(&[obj! {"img" => "img.ppm", "snd" => "tone.wav"}, obj! {"img" => "img_blur.ppm", "snd" => "tone.wav"}, obj! {"img" => "img.png", "snd" => "missing.wav"}]);
    let out = scratch("media");
    let base = dir();
    let mut env = Env { base: Some(&base), ..Default::default() };
    let step = obj! {"op" => "image", "column" => "img", "as" => "img_out", "out_dir" => out.display().to_string(), "steps" => Json::Array(vec![obj! {"op" => "resize", "width" => 16, "height" => 12, "filter" => "lanczos"}, obj! {"op" => "gray"}])};
    let (g, _) = apply(&step, f.clone(), &mut env).unwrap();
    let p = g.col("img_out").unwrap().data.cell(0).text();
    let im = media::read_image(std::path::Path::new(&p)).unwrap();
    assert_eq!((im.w, im.h, im.c), (16, 12, 1));
    let (g, rep) = apply(&obj! {"op" => "image_quality", "column" => "img"}, f.clone(), &mut env).unwrap();
    assert!(g.col("img_sharpness").unwrap().data.to_f64()[0] > g.col("img_sharpness").unwrap().data.to_f64()[1]);
    assert!(rep.get("rows_after").is_some());
    let (g, _) = apply(&obj! {"op" => "image_dedup", "column" => "img", "action" => "flag"}, f.clone(), &mut env).unwrap();
    assert_eq!(g.col("image_duplicate_of").unwrap().data.to_f64()[2], 0.0); // the PNG is the same picture
    let (g, _) = apply(&obj! {"op" => "audio_quality", "column" => "snd"}, f.clone(), &mut env).unwrap();
    assert!((g.col("snd_seconds").unwrap().data.to_f64()[0] - 1.3).abs() < 1e-3);
    assert_eq!(g.col("snd_issue").unwrap().data.cell(2).text(), "unreadable");
    let step = obj! {"op" => "audio", "column" => "snd", "out_dir" => out.display().to_string(), "steps" => Json::Array(vec![obj! {"op" => "resample", "rate" => 16000}, obj! {"op" => "trim", "top_db" => 30}, obj! {"op" => "normalise"}])};
    let (g, rep) = apply(&step, f.clone(), &mut env).unwrap();
    assert_eq!(rep.get("failed").unwrap().as_i64(), Some(1));
    let s = media::read_sound(std::path::Path::new(&g.col("snd").unwrap().data.cell(0).text())).unwrap();
    assert_eq!(s.rate, 16000);
    assert!(s.seconds() < 1.0 && s.seconds() > 0.6);
    let (g, _) = apply(&obj! {"op" => "audio_features", "column" => "snd", "n_mfcc" => 5}, f, &mut env).unwrap();
    assert!(g.col("snd_mfcc0").unwrap().data.to_f64()[0].is_finite());
}

#[test]
fn parquet_and_arrow_round_trip_through_our_readers() {
    let src = super::frame::read(&dir().join("fixture.csv"), usize::MAX, &|_, _| true).unwrap();
    let mut f = src.clone();
    f.set("flag", Data::Bool((0..f.rows()).map(|i| if i % 7 == 0 { None } else { Some(i % 2 == 0) }).collect()));
    let (f, _) = apply(&obj! {"op" => "cast", "columns" => "date", "to" => "datetime"}, f, &mut Env::default()).unwrap();
    for ext in ["parquet", "arrow"] {
        let p = scratch(&format!("rt.{ext}"));
        // Two chunks → two row groups / record batches.
        let mut sink = super::frame::Sink::create(&p).unwrap();
        sink.write(&f.head(100)).unwrap();
        sink.write(&f.take(&(100..f.rows()).collect::<Vec<_>>())).unwrap();
        assert_eq!(sink.finish().unwrap(), f.rows() as u64);
        let back = super::frame::read(&p, usize::MAX, &|_, _| true).unwrap();
        assert_eq!(back.rows(), f.rows(), "{ext}");
        for c in ["age", "income", "city", "text"] {
            assert_eq!(back.col(c).unwrap().data.to_text(), f.col(c).unwrap().data.to_text(), "{ext} {c}");
        }
        let flags: Vec<String> = back.col("flag").unwrap().data.to_text().into_iter().map(|x| x.unwrap_or_default().to_lowercase()).collect();
        assert_eq!(flags, f.col("flag").unwrap().data.to_text().into_iter().map(|x| x.unwrap_or_default().to_lowercase()).collect::<Vec<_>>(), "{ext} flag");
    }
    let p = scratch("shard.tar");
    let mut w = super::export::WdsSink::create(&p, 100, vec![], None).unwrap();
    w.write(&f).unwrap();
    let shards = w.shards.clone();
    w.finish().unwrap();
    assert_eq!(shards.len(), 3);
    let t = std::fs::read(&shards[0]).unwrap();
    assert_eq!(&t[257..262], b"ustar");
    assert!(t.len().is_multiple_of(512));
}

#[test]
fn new_charts_and_brushing() {
    let f = super::frame::read(&dir().join("fixture.csv"), usize::MAX, &|_, _| true).unwrap();
    let sel: Vec<bool> = f.col("age").unwrap().data.to_f64().iter().map(|a| *a > 40.0).collect();
    let k = chart::chart_sel(&f, &obj! {"kind" => "kde", "x" => "age"}, Some(&sel)).unwrap();
    let grid = v(k.get("grid").unwrap());
    let d = v(k.at(&["series"]).unwrap().as_array().unwrap()[0].get("density").unwrap());
    let area: f64 = d.windows(2).zip(grid.windows(2)).map(|(a, g)| (a[0] + a[1]) / 2.0 * (g[1] - g[0])).sum();
    assert!((area - 1.0).abs() < 0.01, "kde area {area}");
    assert!(k.get("selected").is_some());
    let h = chart::chart_sel(&f, &obj! {"kind" => "histogram", "x" => "age"}, Some(&sel)).unwrap();
    assert_eq!(v(h.get("selected").unwrap()).iter().sum::<f64>() as usize, sel.iter().filter(|b| **b).count());
    let p = chart::chart(&f, &obj! {"kind" => "parallel", "by" => "label"}).unwrap();
    assert!(p.get("axes").unwrap().as_array().unwrap().len() >= 3);
    let s = chart::chart_sel(&f, &obj! {"kind" => "sankey", "columns" => Json::Array(vec!["city".into(), "label".into()])}, Some(&sel)).unwrap();
    let total: i64 = s.get("links").unwrap().as_array().unwrap().iter().map(|l| l.get("count").unwrap().as_i64().unwrap()).sum();
    assert_eq!(total as usize, f.rows());
    let d = checks::drift(&{
        let (g, _) = apply(&obj! {"op" => "split", "ratios" => Json::Array(vec![0.7.into(), 0.3.into()]), "seed" => 1}, f.clone(), &mut Env::default()).unwrap();
        g
    }, "split", &["age".into(), "city".into()]).unwrap();
    assert_eq!(d.as_array().unwrap().len(), 2);
}
