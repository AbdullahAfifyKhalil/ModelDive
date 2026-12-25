//! Suggested questions for the assistant: picked from the open model's kind and the view on
//! screen, with the selection's numbers in them (layer 12 head 3), so a click asks something
//! the assistant can answer here.

use crate::lang::{mark, tr, tr_dyn, trf};
use crate::ModelKind;

/// What the suggestions are made from.
#[derive(Debug, Clone, PartialEq)]
pub struct Here {
    pub model: Option<ModelKind>,
    pub view: String,
    pub layer: usize,
    pub head: usize,
}

/// What the assistant can do, for someone who has not connected one yet.
pub const CAN_DO: [&str; 5] = [
    mark("Explain what is on the screen, in plain words"),
    mark("Teach you AI from zero, one small step at a time"),
    mark("Run the model and show where it decides"),
    mark("Compare models and results"),
    mark("Find the right view and open it for you"),
];

/// Things to do here, as (title, the question it asks).
pub fn offers(h: &Here) -> Vec<(String, String)> {
    let view = tr_dyn(crate::shell::sidebar::display_name(&h.view));
    let mut v = Vec::new();
    if h.model.is_some() {
        v.push((tr("Explain this screen"), trf("Explain what the {} view is showing me.", &[&view])));
    }
    v.push((tr("Teach me from zero"), tr("I know nothing about AI yet. Teach me from zero, one small step at a time, and show me each thing in the app.")));
    if h.model == Some(ModelKind::TextGeneration) {
        v.push((tr("Run the model"), tr("Run the open model on a short sentence and explain what happens inside it.")));
    } else if h.model.is_none() {
        v.push((tr("Pick a first model"), tr("Which small model should I open first, and how do I open it here?")));
    }
    v.push((tr("Compare"), tr("How can I compare two models here, and what should I look at?")));
    v.push((tr("Find a view"), tr("Which views should I try next, and what does each one show?")));
    v
}

/// Three or four questions, the view's own first.
pub fn suggestions(h: &Here) -> Vec<String> {
    let Some(kind) = h.model else {
        return vec![tr("What can ModelDive show me about a model?"), tr("Which kind of model should I open to try this?"), tr("What is the logit lens?")];
    };
    let (l, hd) = (h.layer.to_string(), h.head.to_string());
    let mut v: Vec<String> = Vec::new();
    match h.view.as_str() {
        "Attention" => {
            v.push(trf("What does layer {} head {} do?", &[&l, &hd]));
            v.push(tr("Which heads look at the previous token?"));
        }
        "Heads" => {
            v.push(tr("Which kinds of heads does this model have, and where?"));
            v.push(trf("What does layer {} head {} do?", &[&l, &hd]));
        }
        "Logit lens" => v.push(tr("At which layer does the model settle on its answer?")),
        "Tensors" | "Health" => v.push(tr("Are there unusual weights or outliers in this model?")),
        "Benchmark" => v.push(tr("Run a short benchmark and explain the wrong answers.")),
        "Overview" => v.push(tr("What kind of model is this, and how is it built?")),
        _ => {}
    }
    v.push(trf("Explain what the {} view is showing me.", &[&tr_dyn(crate::shell::sidebar::display_name(&h.view))]));
    match kind {
        ModelKind::TextGeneration => {
            v.push(tr("Run the model on “The capital of France is” and show me where it decides the answer."));
            v.push(tr("Which layers matter most for this prompt?"));
            v.push(tr("How fast is this model on this computer?"));
        }
        ModelKind::Translation => v.push(tr("Translate a sentence and show which words the model looked at.")),
        ModelKind::SpeechToText => v.push(tr("How does this model turn sound into text?")),
        ModelKind::Encoder => v.push(tr("Which sentences does this model find similar?")),
        ModelKind::VisionEncoder => v.push(tr("What does this model look at in a picture?")),
        ModelKind::ImageGeneration => v.push(tr("How does this model turn a prompt into a picture?")),
        _ => {}
    }
    v.push(tr("What kind of model is this, and how is it built?"));
    v.push(tr("How much memory does this model need?"));
    let mut out: Vec<String> = Vec::new();
    for s in v {
        if !out.contains(&s) {
            out.push(s);
        }
    }
    out.truncate(4);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suggestions_follow_the_view_and_kind() {
        let h = Here { model: Some(ModelKind::TextGeneration), view: "Attention".into(), layer: 12, head: 3 };
        let s = suggestions(&h);
        assert_eq!(s.len(), 4);
        assert!(s[0].contains("12") && s[0].contains('3'), "{s:?}");
        let none = suggestions(&Here { model: None, view: String::new(), layer: 0, head: 0 });
        assert_eq!(none.len(), 3);
        let sd = suggestions(&Here { model: Some(ModelKind::ImageGeneration), view: "Generate".into(), layer: 0, head: 0 });
        assert!(sd.iter().any(|q| q.contains("picture")), "{sd:?}");
    }
}
