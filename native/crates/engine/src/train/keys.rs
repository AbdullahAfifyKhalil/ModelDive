//! A recipe's keys and values checked before a run: a misspelt key or an impossible number is an
//! error that says what to write, never a silent default.

use modeldive_core::{bail, Json, Result};

/// What each kind of value may be.
#[derive(Debug, Clone, Copy)]
pub enum Want {
    /// A number in this range (ends included).
    Num(f64, f64),
    /// A number above zero, up to this.
    Above0(f64),
    /// A whole number of at least this.
    Whole(i64),
    Flag,
    /// One of these words.
    Word(&'static [&'static str]),
    /// Anything: checked where it is used.
    Any,
}

/// Keys both kinds of run share (the optimiser's and the schedule's).
const COMMON: [(&str, Want); 14] = [
    ("lr", Want::Above0(10.0)),
    ("optimizer", Want::Word(&["adamw", "adam", "sgd", "lion"])),
    ("momentum", Want::Num(0.0, 0.9999)),
    ("nesterov", Want::Flag),
    ("dampening", Want::Num(0.0, 1.0)),
    ("beta1", Want::Num(0.0, 0.99999)),
    ("beta2", Want::Num(0.0, 0.999_999_9)),
    ("eps", Want::Above0(1.0)),
    ("weight_decay", Want::Num(0.0, 10.0)),
    ("skip_1d_decay", Want::Flag),
    ("schedule", Want::Word(&["cosine", "linear", "constant"])),
    ("warmup", Want::Whole(0)),
    ("epochs", Want::Whole(1)),
    ("batch", Want::Whole(1)),
];

/// The keys of a run from the Recipe tab (`run::Recipe` and the data options beside it).
pub const RUN: [(&str, Want); 20] = [
    ("accumulation", Want::Whole(1)),
    ("clip", Want::Num(0.0, 1e6)),
    ("seed", Want::Whole(0)),
    ("max_steps", Want::Whole(1)),
    ("eval_every", Want::Whole(0)),
    ("sample_every", Want::Whole(0)),
    ("checkpoint_every", Want::Whole(0)),
    ("augment", Want::Flag),
    ("shuffle", Want::Flag),
    ("rows", Want::Whole(1)),
    ("val_fraction", Want::Num(0.0, 0.9)),
    ("seq_len", Want::Whole(4)),
    ("label", Want::Any),
    ("text", Want::Any),
    ("tokenizer", Want::Any),
    ("model", Want::Any),
    ("dataset", Want::Any),
    ("resume", Want::Any),
    ("spec", Want::Any),
    ("design_name", Want::Any),
];

/// The keys of a fine-tune (`finetune::Recipe`).
pub const FINETUNE: [(&str, Want); 38] = [
    ("method", Want::Word(&["lora", "qlora", "dpo", "simpo", "orpo"])),
    ("lora", Want::Any),
    ("r", Want::Whole(1)),
    ("rank", Want::Whole(1)),
    ("lora_alpha", Want::Above0(1e6)),
    ("alpha", Want::Above0(1e6)),
    ("lora_dropout", Want::Num(0.0, 0.95)),
    ("dropout", Want::Num(0.0, 0.95)),
    ("target_modules", Want::Any),
    ("targets", Want::Any),
    ("use_rslora", Want::Flag),
    ("rslora", Want::Flag),
    ("layers_to_transform", Want::Any),
    ("rows", Want::Whole(0)),
    ("seq_len", Want::Whole(2)),
    ("mask", Want::Word(&["assistant", "all"])),
    ("pack", Want::Flag),
    ("val", Want::Num(0.0, 0.9)),
    ("seed", Want::Whole(0)),
    ("steps", Want::Whole(0)),
    ("accum", Want::Whole(1)),
    ("clip", Want::Num(0.0, 1e6)),
    ("checkpointing", Want::Flag),
    ("half_checkpoints", Want::Flag),
    ("beta", Want::Num(0.0, 1e4)),
    ("gamma", Want::Num(0.0, 1e4)),
    ("eval_every", Want::Whole(0)),
    ("sample_every", Want::Whole(0)),
    ("sample_tokens", Want::Whole(0)),
    ("save_every", Want::Whole(0)),
    ("prompts", Want::Any),
    ("model", Want::Any),
    ("dataset", Want::Any),
    ("gguf", Want::Any),
    ("adapter", Want::Any),
    ("resume", Want::Any),
    ("label", Want::Any),
    ("text", Want::Any),
];

/// Names other tools use for the same thing.
const ALIASES: [(&str, &[&str]); 18] = [
    ("learning_rate", &["lr"]),
    ("learningrate", &["lr"]),
    ("optimiser", &["optimizer"]),
    ("optim", &["optimizer"]),
    ("batch_size", &["batch"]),
    ("num_epochs", &["epochs"]),
    ("num_train_epochs", &["epochs"]),
    ("epoch", &["epochs"]),
    ("steps", &["max_steps"]),
    ("max_steps", &["steps"]),
    ("gradient_accumulation_steps", &["accumulation", "accum"]),
    ("accum", &["accumulation"]),
    ("accumulation", &["accum"]),
    ("max_grad_norm", &["clip"]),
    ("warmup_steps", &["warmup"]),
    ("scheduler", &["schedule"]),
    ("target", &["label"]),
    ("val", &["val_fraction"]),
];

/// Letters to change, add, drop or swap with the next one to get from one word to the other.
fn distance(a: &str, b: &str) -> usize {
    let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    let mut d = vec![vec![0usize; b.len() + 1]; a.len() + 1];
    for i in 0..=a.len() {
        for j in 0..=b.len() {
            d[i][j] = if i == 0 || j == 0 {
                i + j
            } else {
                let mut v = (d[i - 1][j] + 1).min(d[i][j - 1] + 1).min(d[i - 1][j - 1] + usize::from(a[i - 1] != b[j - 1]));
                if i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1] {
                    v = v.min(d[i - 2][j - 2] + 1);
                }
                v
            };
        }
    }
    d[a.len()][b.len()]
}

/// The key that was probably meant.
pub fn nearest<'a>(key: &str, known: &[&'a str]) -> Option<&'a str> {
    let k = key.to_ascii_lowercase().replace(['-', ' '], "_");
    if let Some((_, to)) = ALIASES.iter().find(|(a, _)| *a == k) {
        if let Some(hit) = to.iter().find_map(|t| known.iter().find(|n| *n == t)) {
            return Some(hit);
        }
    }
    // "batchsize" for batch, "weightdecay" for weight_decay.
    let plain = |s: &str| s.replace('_', "");
    let p = plain(&k);
    if let Some(n) = known.iter().filter(|n| n.len() > 3 && p.starts_with(&plain(n))).max_by_key(|n| n.len()) {
        return Some(n);
    }
    known.iter().map(|n| (distance(&k, n), *n)).filter(|(d, n)| *d <= (n.len().max(k.len()) / 3).max(1)).min().map(|(_, n)| n)
}

/// Why `v` cannot be the value of `key`, in words.
pub fn wrong(key: &str, v: &Json, want: Want) -> Option<String> {
    let shown = v.to_compact();
    let number = v.as_f64().filter(|v| v.is_finite());
    match want {
        Want::Any => None,
        Want::Flag => v.as_bool().is_none().then(|| format!("{key} must be true or false, not {shown}")),
        Want::Word(words) => match v.as_str() {
            Some(s) if words.contains(&s.to_ascii_lowercase().as_str()) => None,
            _ => Some(format!("{key} must be one of {}, not {shown}", words.join(", "))),
        },
        Want::Num(lo, hi) => number.is_none_or(|x| x < lo || x > hi).then(|| format!("{key} must be a number from {lo} to {hi}, not {shown}")),
        Want::Above0(hi) => number.is_none_or(|x| x <= 0.0 || x > hi).then(|| format!("{key} must be a number above 0 and at most {hi}, not {shown}")),
        Want::Whole(lo) => number.is_none_or(|x| x < lo as f64 || x.fract() != 0.0).then(|| format!("{key} must be a whole number of at least {lo}, not {shown}")),
    }
}

/// What a key of a run's recipe may be.
pub fn want(own: &[(&'static str, Want)], key: &str) -> Option<Want> {
    own.iter().chain(&COMMON).find(|(k, _)| *k == key).map(|(_, w)| *w)
}

/// Refuse keys this recipe does not know and values that cannot work. A null is a key left out.
pub fn check(j: &Json, own: &[(&'static str, Want)]) -> Result<()> {
    let Some(fields) = j.as_object() else { bail!("A recipe is a JSON object, like {{\"lr\": 0.001}}") };
    for (k, v) in fields {
        if v.is_null() {
            continue;
        }
        let Some(w) = want(own, k) else {
            let known: Vec<&str> = own.iter().chain(&COMMON).map(|(k, _)| *k).collect();
            match nearest(k, &known) {
                Some(n) => bail!("The recipe has no \"{k}\"; did you mean \"{n}\"?"),
                None => bail!("The recipe has no \"{k}\". It takes {}", known.join(", ")),
            }
        };
        if let Some(why) = wrong(k, v, w) {
            bail!("{why}");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_wrong_recipe_says_what_to_write() {
        let no = |s: &str| check(&Json::parse(s).unwrap(), &RUN).unwrap_err().to_string();
        assert!(no(r#"{"batchsize":3}"#).contains("did you mean \"batch\""));
        assert!(no(r#"{"learning_rate":0.1}"#).contains("did you mean \"lr\""));
        assert!(no(r#"{"epohcs":3}"#).contains("\"epochs\""));
        assert!(no(r#"{"steps":3}"#).contains("\"max_steps\""));
        assert!(no(r#"{"zzzzqq":3}"#).contains("It takes"));
        assert!(no(r#"{"lr":0}"#).contains("above 0"));
        assert!(no(r#"{"lr":-0.1}"#).contains("above 0"));
        assert!(no(r#"{"lr":"fast"}"#).contains("\"fast\""));
        assert!(no(r#"{"batch":0}"#).contains("at least 1"));
        assert!(no(r#"{"epochs":1.5}"#).contains("whole number"));
        assert!(no(r#"{"optimizer":"adamm"}"#).contains("adamw"));
        check(&Json::parse(r#"{"lr":0.01,"epochs":3,"batch":8,"optimizer":"SGD","max_steps":null}"#).unwrap(), &RUN).unwrap();
        // What a run writes into its checkpoint reads back.
        check(&super::super::run::Recipe::default().to_json(), &RUN).unwrap();
        let ft = |s: &str| check(&Json::parse(s).unwrap(), &FINETUNE);
        assert!(ft(r#"{"method":"lora","max_steps":3}"#).unwrap_err().to_string().contains("\"steps\""));
        ft(r#"{"method":"lora","r":8,"steps":0,"lora":{"r":8}}"#).unwrap();
    }
}
