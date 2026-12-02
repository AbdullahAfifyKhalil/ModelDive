//! Encoder–decoder runners against transformers (fixtures from
//! research/test-models/make_runners3.py): tokenisation, encoder states, first-step logits and
//! generated ids under greedy and beam-search configurations, for every family on tiny random weights.

use std::path::PathBuf;

use modeldive_core::Json;
use modeldive_engine::inspect::Flow;
use modeldive_engine::seq2seq::{EarlyStop, GenConfig, Seq2Seq};

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/runners3")
}

fn ids(j: Option<&Json>) -> Vec<u32> {
    j.and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_i64).map(|v| v as u32).collect()
}

fn floats(j: Option<&Json>) -> Vec<f32> {
    j.and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_f64).map(|v| v as f32).collect()
}

fn rel(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "length differs");
    let scale = b.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
    a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs())) / scale
}

/// The model's generation settings with a fixture row's overrides (transformers' kwargs).
pub fn config(m: &Seq2Seq, c: &Json, tgt: Option<&str>) -> GenConfig {
    let mut g = m.config_for(m.gen.clone(), tgt);
    let f = |k: &str| c.get(k).and_then(Json::as_f64);
    g.num_beams = f("num_beams").unwrap_or(1.0) as usize;
    g.do_sample = false;
    g.max_length = 1 + f("max_new_tokens").unwrap_or(20.0) as usize;
    if let Some(v) = f("length_penalty") {
        g.length_penalty = v as f32;
    }
    match c.get("early_stopping") {
        Some(Json::Bool(true)) => g.early_stopping = EarlyStop::Yes,
        Some(Json::Bool(false)) => g.early_stopping = EarlyStop::No,
        Some(Json::Str(s)) if s == "never" => g.early_stopping = EarlyStop::Never,
        _ => {}
    }
    if let Some(v) = f("no_repeat_ngram_size") {
        g.no_repeat_ngram_size = v as usize;
    }
    if let Some(v) = f("repetition_penalty") {
        g.repetition_penalty = v as f32;
    }
    if let Some(v) = f("min_length") {
        g.min_length = v as usize;
    }
    if let Some(b) = c.get("bad_words_ids").and_then(Json::as_array) {
        g.bad_words = b.iter().map(|w| ids(Some(w))).collect();
    }
    g
}

fn check(name: &str) -> (f32, usize, usize) {
    let m = Seq2Seq::open(&fixtures().join(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
    let e = Json::parse(&std::fs::read_to_string(fixtures().join(name).join("expected.json")).expect("expected")).expect("json");
    let (mut worst, mut matched, mut total) = (0f32, 0, 0);
    let mut failures = Vec::new();
    for row in e.get("rows").and_then(Json::as_array).expect("rows") {
        let text = row.get("text").and_then(Json::as_str).expect("text");
        let src = row.get("src_lang").and_then(Json::as_str);
        let tgt = row.get("tgt_lang").and_then(Json::as_str);
        let want = ids(row.get("ids"));
        let (pieces, got) = m.tokenize_lang(text, src);
        if got != want {
            failures.push(format!("{name} tokens {text:?}\n  got  {got:?}\n  want {want:?}"));
        }
        let enc = m.encode_ids(&want, pieces).expect("encode");
        worst = worst.max(rel(&enc.states, &floats(row.get("states"))));
        let start = row.get("decoder_start").and_then(Json::as_i64).expect("start") as u32;
        worst = worst.max(rel(&m.first_logits_ids(&want, start).expect("logits"), &floats(row.get("first_logits"))));
        for gcase in row.get("generate").and_then(Json::as_array).expect("generate") {
            let c = gcase.get("config").expect("config");
            let g = config(&m, c, tgt);
            let (_, out) = m.generate_ids(&want, Vec::new(), &g, |_| Flow::Continue).expect("generate");
            let mut expect = ids(gcase.get("ids"));
            while expect.len() > out.ids.len() && expect.last() == Some(&g.pad) {
                expect.pop();
            }
            total += 1;
            if out.ids == expect {
                matched += 1;
            } else {
                failures.push(format!("{name} {} {text:?}\n  got  {:?}\n  want {expect:?}", c.get("name").and_then(Json::as_str).unwrap_or(""), out.ids));
            }
            let text_want = gcase.get("text").and_then(Json::as_str).unwrap_or("");
            if out.ids == expect && !text_want.contains("__") && m.detokenize(&out.ids) != text_want {
                failures.push(format!("{name} decode {:?}: got {:?} want {text_want:?}", out.ids, m.detokenize(&out.ids)));
            }
        }
    }
    assert!(failures.is_empty(), "max relative error {worst:.2e}; {} failures:\n{}", failures.len(), failures.join("\n"));
    (worst, matched, total)
}

macro_rules! family {
    ($($t:ident),*) => {$(
        #[test]
        fn $t() {
            let (worst, matched, total) = check(stringify!($t));
            eprintln!("{}: max relative error {worst:.2e}, generation {matched}/{total}", stringify!($t));
            assert!(worst <= 1e-4, "{}: relative error {worst}", stringify!($t));
        }
    )*};
}

family!(t5_v1_0, t5_v1_1, mt5, byt5, bart, mbart_cc25, mbart50, pegasus, blenderbot_small, blenderbot, m2m100, nllb, marian);
