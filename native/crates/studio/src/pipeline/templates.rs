//! Ready-made pipelines. Each starts from Parameter blocks (the model, the data, where outputs
//! go) so the same template runs on any model: in the canvas, or headless with
//! `modeldive pipeline run --template ID --set model=PATH …`.

use modeldive_core::{obj, Json};

use super::{BlockKind, Node, Pipeline};

/// (id, English title, one-line description).
pub const TEMPLATES: &[(&str, &str, &str)] = &[
    ("quantise_fidelity_bench", "Quantise → measure fidelity → benchmark", "Quantise a model to GGUF, measure how far the quantised model's predictions move (KL, top-1 agreement, perplexity), then open it and time it."),
    ("finetune_lora_export", "Fine-tune LoRA → evaluate → merge → export GGUF", "Train a LoRA adapter on a chat dataset, compare base and tuned answers, then merge the adapter and export a GGUF."),
    ("direction_edit_compare", "Find a direction → edit → compare", "Find the direction separating two sets of prompts, scale it away in a copy of the model, and compare the copy with the original."),
    ("dataset_classifier", "Dataset → train classifier → confusion matrix", "Open a table dataset, train a small classifier on it, and read its validation accuracy and confusion matrix."),
];

fn param(p: &mut Pipeline, name: &str, ty: &str, value: impl Into<Json>, title: &str) -> u32 {
    p.add(Node::new(0, BlockKind::Param, 0.0, 0.0).with("name", name).with("type", ty).with("value", value.into()).titled(title))
}

fn note(p: &mut Pipeline, text: &str) -> u32 {
    p.add(Node::new(0, BlockKind::Note, 0.0, 0.0).with("text", text))
}

/// A template's name and description in the UI language (for the canvas; headless runs keep English).
pub fn localised(mut p: Pipeline) -> Pipeline {
    p.name = crate::lang::tr_dyn(&p.name);
    p.description = crate::lang::tr_dyn(&p.description);
    p
}

/// Build a template by id.
pub fn build(id: &str) -> Option<Pipeline> {
    let (_, title, desc) = TEMPLATES.iter().find(|(t, _, _)| *t == id)?;
    let mut p = Pipeline::new(title);
    p.description = desc.to_string();
    match id {
        "quantise_fidelity_bench" => {
            let m = param(&mut p, "model", "model", "", "Model");
            let o = param(&mut p, "output", "path", "", "Output GGUF");
            let q = p.add_cap("view.convert.quantize", 0.0, 0.0, obj! { "preset" => "Q4_K_M" });
            p.connect(m, "value", q, "input");
            p.connect(o, "value", q, "output");
            let f = p.add_cap("view.convert.fidelity", 0.0, 0.0, obj! { "ctx" => 128, "chunks" => 4 });
            p.connect(m, "value", f, "base");
            p.connect(q, "output", f, "quant");
            let open = p.add_cap("model.open", 0.0, 0.0, Json::object());
            p.connect(q, "output", open, "path");
            p.connect(f, "result", open, "after");
            let s = p.add_cap("view.benchmark.suite", 0.0, 0.0, obj! { "name" => "Speed", "n" => 3 });
            p.connect(open, "model", s, "model");
            let b = p.add_cap("view.benchmark.start", 0.0, 0.0, Json::object());
            p.connect(s, "result", b, "after");
            let c = p.add(Node::new(0, BlockKind::Compare, 0.0, 0.0).with("op", "<").with("b", 0.05).titled("Mean KL below 0.05?"));
            p.connect_pick(f, "result", c, "a", "data.last.result.kld_mean");
            note(&mut p, "Set model and output (a .gguf path), or run headless with --set model=… --set output=….");
        }
        "finetune_lora_export" => {
            let m = param(&mut p, "model", "model", "", "Model");
            let d = param(&mut p, "dataset", "dataset", "", "Chat dataset");
            let r = p.add_cap("view.train.finetune", 0.0, 0.0, obj! { "method" => "lora", "r" => 8, "lora_alpha" => 16, "steps" => 20, "seq_len" => 64, "lr" => 0.0002 });
            p.connect(m, "value", r, "model");
            p.connect(d, "value", r, "dataset");
            let s = p.add_cap("view.train.ft_start", 0.0, 0.0, Json::object());
            p.connect(r, "result", s, "after");
            let c = p.add_cap("view.train.ft_compare", 0.0, 0.0, Json::object());
            p.connect(s, "result", c, "after");
            let e = p.add_cap("view.train.ft_export", 0.0, 0.0, obj! { "gguf" => "Q8_0" });
            p.connect(c, "result", e, "after");
            note(&mut p, "Export merges the adapter into the base weights, then writes a GGUF.");
        }
        "direction_edit_compare" => {
            let m = param(&mut p, "model", "model", "", "Model");
            let o = param(&mut p, "output", "path", "", "Edited copy folder");
            let edits = Json::parse(r#"[{"kind":"direction","a":["the cat sat on the mat and it was happy","a good warm day in the sun"],"b":["the war is over and the rain is cold","a bad and sad night alone"],"state":2,"op":"scale","value":0.0}]"#).unwrap_or(Json::Null);
            let r = p.add_cap("view.edit.recipe", 0.0, 0.0, obj! { "edits" => edits, "prompts" => "the cat sat|the rain is" });
            p.connect(m, "value", r, "model");
            p.connect(o, "value", r, "output");
            let pv = p.add_cap("view.edit.preview", 0.0, 0.0, Json::object());
            p.connect(r, "result", pv, "after");
            let a = p.add_cap("view.edit.apply", 0.0, 0.0, Json::object());
            p.connect(pv, "result", a, "after");
            p.connect(o, "value", a, "output");
            let c = p.add_cap("view.compare.with", 0.0, 0.0, Json::object());
            p.connect(a, "output", c, "path");
            note(&mut p, "a and b are the two prompt sets; the direction between them is scaled to 0 at state 2.");
        }
        "dataset_classifier" => {
            let m = param(&mut p, "model", "model", "", "Any open model (the app needs one)");
            let d = param(&mut p, "dataset", "dataset", "", "Table dataset (CSV / Parquet, with a label column)");
            let o = p.add_cap("view.datasets.open", 0.0, 0.0, Json::object());
            p.connect(m, "value", o, "model");
            p.connect(d, "value", o, "path");
            let r = p.add_cap("view.train.recipe", 0.0, 0.0, obj! { "model" => "mlp", "epochs" => 20, "batch" => 32, "lr" => 0.01, "warmup" => 0 });
            p.connect(o, "dataset", r, "dataset");
            let s = p.add_cap("view.train.start", 0.0, 0.0, Json::object());
            p.connect(r, "result", s, "after");
            let rd = p.add_cap("view.train.read", 0.0, 0.0, Json::object());
            p.connect(s, "result", rd, "after");
            let c = p.add(Node::new(0, BlockKind::Compare, 0.0, 0.0).with("op", ">").with("b", 0.5).titled("Accuracy above 0.5?"));
            p.connect_pick(rd, "result", c, "a", "data.accuracy");
            note(&mut p, "The confusion matrix is in Read the Train state → data.confusion.");
        }
        _ => return None,
    }
    p.auto_layout();
    // Notes go under everything.
    let bottom = p.nodes.iter().filter(|n| n.kind != BlockKind::Note).map(|n| n.y).fold(0.0f32, f32::max) + 150.0;
    for n in p.nodes.iter_mut().filter(|n| n.kind == BlockKind::Note) {
        n.x = 40.0;
        n.y = bottom;
    }
    Some(p)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_template_validates_and_round_trips() {
        let caps = crate::catalog::standard();
        for (id, _, _) in TEMPLATES {
            let p = build(id).unwrap();
            let issues = p.validate(&caps);
            assert!(issues.iter().all(|i| !i.error), "{id}: {issues:?}");
            let back = Pipeline::from_json(&Json::parse(&p.to_json().to_pretty()).unwrap()).unwrap();
            assert_eq!(back, p, "{id}");
            assert!(p.topo_order().is_ok());
        }
    }
}
