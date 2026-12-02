//! `tokenizer.encode` / `tokenizer.decode` for every model kind with a tokenizer: language
//! models (and RWKV/Mamba, which are language models here), encoders, encoder–decoders, CLIP /
//! SigLIP text towers, vision–language models and Whisper (its text decoder's tokenizer).

use std::sync::Arc;

use modeldive_core::{obj, Json};

use crate::{Engine, ModelKind, Opened, Runner};

pub enum AnyTok {
    Lm(Arc<Engine>),
    Enc(Arc<modeldive_engine::encoder::Encoder>),
    S2s(Arc<modeldive_engine::seq2seq::Seq2Seq>),
    Clip(Arc<modeldive_engine::clip::Clip>),
    Vlm(Arc<modeldive_engine::vlm::Vlm>),
    Whisper(Arc<modeldive_engine::whisper::Whisper>),
}

fn map<T, U: Send + Sync>(r: Runner<T>, f: impl FnOnce(Arc<T>) -> U) -> Runner<U> {
    match r {
        Runner::Ready(x) => Runner::Ready(Arc::new(f(x))),
        Runner::Loading(k, m) => Runner::Loading(k, m),
        Runner::Failed(e) => Runner::Failed(e),
    }
}

/// The open model's tokenizer, through whichever runner has it.
pub fn runner(m: &mut Opened) -> Runner<AnyTok> {
    match m.kind {
        ModelKind::Encoder => map(m.encoder(), AnyTok::Enc),
        ModelKind::Translation => map(m.translator(), AnyTok::S2s),
        ModelKind::SpeechToText => map(m.listener(), AnyTok::Whisper),
        ModelKind::VisionEncoder if m.contrastive => map(m.clip(), AnyTok::Clip),
        ModelKind::VisionEncoder if m.vlm_model => map(m.vlm(), AnyTok::Vlm),
        ModelKind::VisionEncoder => Runner::Failed("this image model has no text tokenizer".into()),
        _ => map(super::runners::engine_runner(m), AnyTok::Lm),
    }
}

impl AnyTok {
    /// (ids, pieces). `special`: the start/end tokens the model adds.
    pub fn encode(&self, text: &str, special: bool) -> (Vec<u32>, Vec<String>) {
        match self {
            AnyTok::Lm(e) => {
                let mut ids = e.tokenizer.encode(text);
                if special {
                    ids = e.tokenizer.with_start(ids);
                }
                let pieces = ids.iter().map(|i| e.tokenizer.decode(&[*i], false)).collect();
                (ids, pieces)
            }
            AnyTok::Enc(e) => {
                let enc = e.tokenizer.encode(text, None);
                let specials = e.tokenizer.special_ids();
                let keep: Vec<usize> = (0..enc.ids.len()).filter(|&i| special || !specials.contains(&enc.ids[i])).collect();
                (keep.iter().map(|&i| enc.ids[i]).collect(), keep.iter().map(|&i| enc.pieces.get(i).cloned().unwrap_or_default()).collect())
            }
            AnyTok::S2s(s) => {
                let (pieces, ids) = s.tokenizer().encode(text, None);
                let n = if special { ids.len() } else { pieces.len().min(ids.len()) };
                (ids[..n].to_vec(), ids[..n].iter().map(|i| s.tokenizer().token(*i).to_string()).collect())
            }
            AnyTok::Clip(c) => {
                let t = c.tok.tokenize(text);
                let n = t.real.min(t.ids.len());
                (t.ids[..n].to_vec(), t.pieces.iter().take(n).cloned().collect())
            }
            AnyTok::Whisper(w) => {
                let mut ids = w.tokenizer.encode(text);
                if special {
                    ids = w.tokenizer.with_start(ids);
                }
                let pieces = ids.iter().map(|i| w.tokenizer.decode(&[*i], false)).collect();
                (ids, pieces)
            }
            AnyTok::Vlm(v) => {
                let ids = v.tokenizer.encode(text);
                let pieces = ids.iter().map(|i| v.tokenizer.decode(&[*i], false)).collect();
                (ids, pieces)
            }
        }
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        match self {
            AnyTok::Lm(e) => e.tokenizer.decode(&ids.iter().copied().filter(|i| (*i as usize) < e.model.vocab).collect::<Vec<_>>(), false),
            AnyTok::Enc(e) => e.tokenizer.decode(ids, &[]),
            AnyTok::S2s(s) => s.tokenizer().decode(&ids.iter().copied().filter(|i| (*i as usize) < s.tokenizer().vocab_size()).collect::<Vec<_>>()),
            AnyTok::Clip(c) => match &c.tok.tokenizer {
                modeldive_engine::clip::TextTokenizer::Clip(b) => ids.iter().map(|i| b.token(*i).replace("</w>", " ")).collect::<String>().trim().to_string(),
                modeldive_engine::clip::TextTokenizer::Pieces(p) => p.decode(ids, &[]),
            },
            AnyTok::Vlm(v) => v.tokenizer.decode(&ids.iter().copied().filter(|i| (*i as usize) < v.llm.vocab).collect::<Vec<_>>(), false),
            AnyTok::Whisper(w) => w.tokenizer.decode(&ids.iter().copied().filter(|i| (*i as usize) < w.vocab).collect::<Vec<_>>(), false),
        }
    }

    pub fn kind(&self) -> &'static str {
        match self {
            AnyTok::Lm(_) => "language model",
            AnyTok::Enc(_) => "encoder",
            AnyTok::S2s(_) => "encoder–decoder",
            AnyTok::Clip(_) => "text tower (CLIP/SigLIP)",
            AnyTok::Vlm(_) => "vision–language model",
            AnyTok::Whisper(_) => "speech to text (Whisper)",
        }
    }

    pub fn encode_json(&self, text: &str, special: bool) -> Json {
        let (ids, pieces) = self.encode(text, special);
        obj! { "ids" => ids.clone(), "pieces" => Json::Array(pieces.into_iter().map(Json::from).collect()), "count" => ids.len(), "tokenizer" => self.kind() }
    }
}
