//! Checks for the non-LLM runners, used to verify them against their reference implementations
//! (see research/engine-nonllm.md):
//!
//!     cargo run --release -p modeldive-engine --example nonllm -- <command> <path> [args]
//!
//! Commands: `marian MODEL TEXT...`, `whisper MODEL AUDIO...`, `vision MODEL IMAGE [DUMP]`,
//! `mel AUDIO OUT`, `spm MODEL.spm LINES`, `audio FILE`, `tensors MODEL`, `kind PATH...`,
//! `bench WEIGHTS TENSOR`.
use modeldive_engine::inspect::{Flow, Sampling};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let what = args.get(1).map(String::as_str).unwrap_or("");
    let path = std::path::Path::new(args.get(2).map(String::as_str).unwrap_or("."));
    match what {
        "marian" => {
            let m = modeldive_engine::seq2seq::open(path).unwrap();
            for text in &args[3..] {
                let (pieces, ids) = m.tokenize(text);
                println!("SRC {:?}\nPIECES {:?}", ids, pieces);
                let logits = m.first_logits(text).unwrap();
                println!("LOGITS0 {:?}", &logits[..8]);
                let t0 = std::time::Instant::now();
                let mut events = 0; let mut secs = 0.0; let mut enc = 0.0;
                let t = m.translate_live(text, &Sampling::greedy(), 256, |_, live| { events += 1; secs += live.seconds; enc = live.encoder_seconds; if events == 3 { eprintln!("live: phase {:?} self {:?} cross {} norms {}", live.phase, live.self_attention.iter().map(Vec::len).collect::<Vec<_>>(), live.cross_attention[0].len(), live.decoder_norms.len()); } Flow::Continue }).unwrap();
                println!("OUT {:?}\nTEXT {}\n({:.3}s, {} events, encoder {:.4}s, decoder steps {:.4}s)", t.ids, t.text, t0.elapsed().as_secs_f64(), events, enc, secs);
            }
        }
        "tensors" => {
            let src = modeldive_core::open(path).unwrap();
            println!("format {} metadata {}", src.format(), src.metadata().to_compact());
            for t in src.tensors() {
                if t.name.contains("layer_") && !t.name.contains("layer_0/") { continue; }
                println!("{} {:?} {}", t.name, t.shape, t.dtype);
            }
        }
        "mel" => {
            let s = modeldive_engine::audio::load(path).unwrap();
            let mel = modeldive_engine::whisper::log_mel(&s, 80);
            let out = args.get(3).expect("output path");
            let bytes: Vec<u8> = mel.iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(out, bytes).unwrap();
            println!("wrote {} values", mel.len());
        }
        "whisper" => {
            use modeldive_engine::whisper::{Event, Options};
            let t0 = std::time::Instant::now();
            let w = modeldive_engine::whisper::open(path).unwrap();
            println!("opened in {:.2}s ({} + {} layers, {} languages)", t0.elapsed().as_secs_f64(), w.encoder_layers(), w.decoder_layers(), w.languages.len());
            for audio in &args[3..] {
                let samples = modeldive_engine::audio::load(std::path::Path::new(audio)).unwrap();
                let t0 = std::time::Instant::now();
                let mut enc = 0.0;
                let mut tokens = 0;
                let mut dec = 0.0;
                let options = Options { language: std::env::var("LANG_CODE").ok(), ..Default::default() };
                let t = w.transcribe_live(&samples, &options, |e| {
                    match e {
                        Event::Mel { bins, frames, audio_frames, .. } => println!("mel {bins}x{frames} ({audio_frames} with sound)"),
                        Event::EncoderLayer { seconds, .. } => enc += seconds,
                        Event::Language { code, probability, top } => println!("language {code} {probability:.3} {:?}", top),
                        Event::Probe { .. } => {}
                        Event::Token { step, live } => {
                            tokens += 1;
                            if tokens <= 3 { println!("  step {} top {:?}", tokens - 1, step.alternatives.iter().take(4).map(|(t, p)| (*t, (p * 1e5).round() / 1e5)).collect::<Vec<_>>()); }
                            dec += live.seconds;
                            let peak = live.alignment.iter().enumerate().fold((0, 0f32), |a, (i, &v)| if v > a.1 { (i, v) } else { a });
                            println!("  tok {:>6} p={:.3} {:?} align peak frame {} ({:.2}s) layers {}", step.token, step.probability, live.piece, peak.0, peak.0 as f32 * 0.02, live.cross_attention.len());
                        }
                    }
                    Flow::Continue
                }).unwrap();
                println!("TEXT {:?} [{}] total {:.2}s, encoder {:.2}s, {} tokens decoder {:.2}s", t.text, t.language, t0.elapsed().as_secs_f64(), enc, tokens, dec);
            }
        }
        "vision" => {
            use modeldive_engine::vision::{Focus, Preprocess};
            let t0 = std::time::Instant::now();
            let v = modeldive_engine::vision::open(path).unwrap();
            println!("opened in {:.2}s ({} layers, full attention at {:?})", t0.elapsed().as_secs_f64(), v.layers(), v.full_attention);
            let image = modeldive_engine::image::open(std::path::Path::new(&args[3])).unwrap();
            println!("image {}x{}", image.width, image.height);
            let prepared = v.prepare(&image, &Preprocess::default()).unwrap();
            println!("resized {}x{} grid {}x{} patches {}", prepared.width, prepared.height, prepared.grid_h, prepared.grid_w, prepared.patches.len());
            let focus = match std::env::var("FOCUS") { Ok(f) => { let (r, c) = f.split_once(',').unwrap(); Focus::Patch(r.parse().unwrap(), c.parse().unwrap()) } _ => Focus::Average };
            let t0 = std::time::Instant::now();
            let enc = v.encode_prepared(&prepared, focus, |l| {
                let total: f32 = l.attention.iter().sum();
                let peak = l.attention.iter().enumerate().fold((0, 0f32), |a, (i, &x)| if x > a.1 { (i, x) } else { a });
                let mean_norm = l.norms.iter().sum::<f32>() / l.norms.len() as f32;
                println!("layer {:>2} full={} {:.3}s attention sum {:.3} peak patch {} ({:.4}) mean norm {:.1}", l.layer, l.full_attention, l.seconds, total, peak.0, peak.1, mean_norm);
            }).unwrap();
            println!("encoded in {:.2}s: {} merged x {}", t0.elapsed().as_secs_f64(), enc.merged.len() / enc.out_hidden, enc.out_hidden);
            println!("merged[0][..6] {:?}", &enc.merged[..6]);
            if let Some(prefix) = args.get(4) {
                let w = |name: &str, v: &[f32]| std::fs::write(format!("{prefix}.{name}"), v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
                w("patches", &prepared.patches);
                w("merged", &enc.merged);
                std::fs::write(format!("{prefix}.grid"), format!("{} {} {} {}", prepared.grid_h, prepared.grid_w, prepared.height, prepared.width)).unwrap();
            }
        }
        "spm" => {
            let m = modeldive_engine::spm::SentencePiece::open(path).unwrap();
            let text = std::fs::read_to_string(&args[3]).unwrap();
            for line in text.lines() {
                println!("{}", m.encode_pieces(line).join(" "));
            }
        }
        "bench" => {
            let src = modeldive_core::open(path).unwrap();
            let lin = modeldive_engine::linear::Linear::load(src.as_ref(), &args[3], None).unwrap();
            for tokens in [1usize, 2, 4, 6, 8, 16] {
                let x = vec![0.01f32; tokens * lin.cols];
                let _ = lin.forward(&x, tokens);
                let t0 = std::time::Instant::now();
                for _ in 0..10 { let _ = lin.forward(&x, tokens); }
                println!("{} x {} with {tokens} tokens: {:.2} ms", lin.rows, lin.cols, t0.elapsed().as_secs_f64() * 100.0);
            }
        }
        "kind" => {
            for p in &args[2..] {
                let d = modeldive_engine::kind::detect(std::path::Path::new(p));
                println!("{:?} | {} | {}", d.kind, d.kind.title(), d.description);
            }
        }
        "audio" => {
            let s = modeldive_engine::audio::load(path).unwrap();
            let peak = s.iter().fold(0f32, |a, b| a.max(b.abs()));
            println!("{} samples ({:.2}s), peak {peak:.3}, first {:?}", s.len(), s.len() as f32 / 16000.0, &s[..8.min(s.len())]);
        }
        _ => eprintln!("usage: nonllm marian|whisper|vision|mel|spm|audio|tensors|kind|bench PATH ..."),
    }
}
