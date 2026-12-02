//! Look inside vision-language models against transformers (fixtures from
//! research/test-models/make_runners10_look.py): attention from the answer's tokens to every
//! position (eager `output_attentions`) and the logit lens at image positions (hidden states
//! through the final norm and the output head) on the tiny random-weight fixtures, ≤ 1e-4.
//! Also: image-token places, occlusion determinism and cancelling.

use std::path::PathBuf;

use modeldive_core::Json;
use modeldive_engine::vlm_look;

fn folder(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/runners10").join(name)
}

fn f32s(dir: &std::path::Path, name: &str) -> Vec<f32> {
    std::fs::read(dir.join(name)).expect(name).chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn ints(j: Option<&Json>) -> Vec<i64> {
    j.and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_i64).collect()
}

struct Case {
    vlm: modeldive_engine::vlm::Vlm,
    text: String,
    images: Vec<modeldive_engine::image::Image>,
    answer: Vec<u32>,
}

fn case(name: &str) -> Case {
    let dir = folder(name);
    let vlm = modeldive_engine::vlm::open(&dir).expect("open");
    let e = Json::parse(&std::fs::read_to_string(dir.join("expected.json")).expect("expected")).expect("json");
    let c = &e.get("cases").and_then(Json::as_array).expect("cases")[0];
    let images: Vec<_> = c.get("images").and_then(Json::as_array).expect("images").iter().map(|p| modeldive_engine::image::open(&dir.join(std::path::Path::new(p.as_str().unwrap_or("")).file_name().unwrap())).expect("picture")).collect();
    let question = c.get("question").and_then(Json::as_str).expect("question");
    let text = vlm.chat_text(&[("user".into(), images.len(), question.into())]).expect("template");
    let answer = ints(c.get("greedy")).into_iter().map(|v| v as u32).collect();
    Case { vlm, text, images, answer }
}

fn check(name: &str) {
    let dir = folder(name);
    let c = case(name);
    let meta = Json::parse(&std::fs::read_to_string(dir.join("look.json")).expect("look.json")).expect("json");
    let prompt = c.vlm.prepare(&c.text, &c.images).expect("prepare");
    let want_places: Vec<usize> = ints(meta.get("places")).into_iter().map(|v| v as usize).collect();
    assert_eq!(prompt.places, want_places, "{name}: image places");
    let look = c.vlm.look_inside(&prompt, &c.answer).expect("look");
    let n = look.ids.len();
    assert_eq!(n, meta.get("positions").and_then(Json::as_i64).unwrap() as usize, "{name}: positions");
    let heads = meta.get("heads").and_then(Json::as_i64).unwrap() as usize;
    assert_eq!(look.heads, heads, "{name}: heads");
    let attn: Vec<f32> = look.attention.concat();
    let want = f32s(&dir, "look.attn.f32");
    assert_eq!(attn.len(), want.len(), "{name}: attention size");
    let da = attn.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
    // The lens: log-softmax at the first image positions, every hidden state.
    let keep = meta.get("lens_places").and_then(Json::as_i64).unwrap() as usize;
    let v = c.vlm.llm.vocab;
    let want = f32s(&dir, "look.lens.f32");
    let d = c.vlm.llm.hidden;
    let mut dl = 0f32;
    for (k, s) in look.states.iter().enumerate() {
        let rows: Vec<f32> = prompt.places[..keep].iter().flat_map(|&p| s[p * d..(p + 1) * d].iter().copied()).collect();
        let logits = c.vlm.llm.logits(&rows, keep);
        for i in 0..keep {
            let row = &logits[i * v..(i + 1) * v];
            let m = row.iter().copied().fold(f32::MIN, f32::max);
            let lse = m + row.iter().map(|x| (x - m).exp()).sum::<f32>().ln();
            for t in 0..v {
                dl = dl.max((row[t] - lse - want[(k * keep + i) * v + t]).abs());
            }
        }
    }
    eprintln!("{name}: attention max |Δ| {da:.2e}, lens max |Δ| {dl:.2e} ({} layers, {heads} heads, {} image tokens)", look.layers(), prompt.places.len());
    assert!(da <= 1e-4, "{name}: attention differs by {da}");
    assert!(dl <= 1e-4, "{name}: lens differs by {dl}");
    // Every image token but LLaVA-NeXT's newlines has a place inside (or around) its picture.
    let placed = look.cells.iter().flatten().count();
    assert!(placed > 0 && placed <= prompt.places.len());
    let shown = look.to_image(None, None, None);
    assert_eq!(shown.len(), prompt.places.len());
}

#[test]
fn smolvlm() {
    check("smolvlm");
}
#[test]
fn llava() {
    check("llava");
}
#[test]
fn llava_next() {
    check("llava_next");
}
#[test]
fn qwen2_vl() {
    check("qwen2_vl");
}
#[test]
fn qwen2_5_vl() {
    check("qwen2_5_vl");
}
#[test]
fn paligemma() {
    check("paligemma");
}

#[test]
fn cells_follow_the_layout() {
    let c = case("smolvlm");
    let p = c.vlm.prepare(&c.text, &c.images).unwrap();
    let cells = c.vlm.cells(&p);
    assert!(cells.iter().all(Option::is_some));
    let (rows, cols, _) = p.layout[0];
    let global = cells.iter().flatten().filter(|c| c.global).count();
    assert_eq!(global * (rows * cols + 1), cells.len(), "one global tile's worth of tokens");
    let next = case("llava_next");
    let p = next.vlm.prepare(&next.text, &next.images).unwrap();
    let cells = next.vlm.cells(&p);
    assert_eq!(cells.len(), p.places.len());
    assert!(cells.iter().any(Option::is_none), "LLaVA-NeXT newlines have no place");
}

#[test]
fn occlusion_is_deterministic_and_stops() {
    let c = case("smolvlm");
    let run = || vlm_look::occlusion(&c.vlm, &c.text, &c.images, &c.answer, 3, &mut |_, _| true).unwrap();
    let (a, b) = (run(), run());
    assert_eq!(a.0, b.0);
    assert_eq!(a.1, b.1);
    assert_eq!(a.1[0].len(), 9);
    assert!(a.1[0].iter().any(|v| v.abs() > 0.0));
    let mut seen = 0;
    let r = vlm_look::occlusion(&c.vlm, &c.text, &c.images, &c.answer, 3, &mut |done, _| {
        seen = done;
        done < 2
    });
    assert!(r.is_err() && seen == 2, "stops when asked");
    let p = c.vlm.prepare(&c.text, &c.images).unwrap();
    let f = c.vlm.features(&p).unwrap();
    let pa = vlm_look::prompt_attribution(&c.vlm, &p, &f, &c.answer, &mut |_, _| true).unwrap();
    assert_eq!(pa.len(), p.ids.len() - p.places.len());
    let near = vlm_look::nearest_tokens(&c.vlm.llm, &f[..4 * c.vlm.llm.hidden], 5, &|| false).unwrap();
    assert_eq!(near.len(), 4);
    assert!(near[0].windows(2).all(|w| w[0].1 >= w[1].1));
}
