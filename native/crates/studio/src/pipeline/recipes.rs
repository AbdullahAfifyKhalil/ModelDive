//! "Open in canvas": a view's current recipe (Convert, Train, Fine-tune, Edit, Benchmark) as a
//! pipeline of blocks, with the open model as a Parameter block.

use modeldive_core::{obj, Json};

use super::{BlockKind, Node, Pipeline};

/// Keep only the fields a capability takes (by its schema), with nested `lora` settings
/// flattened the way `view.train.finetune` names them.
fn fit(cap: &str, recipe: &Json) -> Json {
    let caps = crate::catalog::standard();
    let Some(c) = caps.iter().find(|c| c.name == cap) else { return Json::object() };
    let mut flat: Vec<(String, Json)> = recipe.as_object().map(|o| o.to_vec()).unwrap_or_default();
    if let Some(l) = recipe.get("lora").and_then(Json::as_object) {
        for (k, v) in l {
            let v = match (k.as_str(), v) {
                ("target_modules", Json::Array(a)) => Json::from(a.iter().filter_map(Json::as_str).collect::<Vec<_>>().join(",")),
                _ => v.clone(),
            };
            flat.push((k.clone(), v));
        }
    }
    let mut out = Json::object();
    for (k, v) in flat {
        if let Some(p) = c.params.iter().find(|p| p.name == k) {
            let v = match (p.ty, &v) {
                (crate::catalog::spec::Ty::Str, Json::Array(a)) => Json::from(a.iter().filter_map(Json::as_str).collect::<Vec<_>>().join("|")),
                (crate::catalog::spec::Ty::Int, Json::Float(f)) => Json::from(f.round() as i64),
                _ => v,
            };
            if !v.is_null() && v.as_str() != Some("") {
                out.insert(k, v);
            }
        }
    }
    out
}

fn model_param(p: &mut Pipeline, model: &str) -> u32 {
    p.add(Node::new(0, BlockKind::Param, 0.0, 0.0).with("name", "model").with("type", "model").with("value", model).titled("Model"))
}

fn finish(mut p: Pipeline) -> Pipeline {
    p.auto_layout();
    p
}

/// Convert → quantise with the view's recipe (per-tensor rules as blocks first), then fidelity.
pub fn convert(input: &str, output: &str, recipe: &Json) -> Pipeline {
    let mut p = Pipeline::new("Quantise (from Convert)");
    let m = model_param(&mut p, input);
    let o = p.add(Node::new(0, BlockKind::Param, 0.0, 0.0).with("name", "output").with("type", "path").with("value", output).titled("Output GGUF"));
    let mut prev = None;
    if let Some(f) = recipe.get("imatrix").and_then(Json::as_str).filter(|f| !f.is_empty()) {
        prev = Some(p.add_cap("view.convert.imatrix_file", 0.0, 0.0, obj! { "file" => f }));
    }
    for r in recipe.get("overrides").and_then(Json::as_array).unwrap_or(&[]) {
        let id = p.add_cap("view.convert.override", 0.0, 0.0, obj! { "pattern" => r.get("pattern").cloned().unwrap_or(Json::Null), "type" => r.get("type").cloned().unwrap_or(Json::Null) });
        if let Some(pr) = prev {
            p.connect(pr, "result", id, "after");
        }
        prev = Some(id);
    }
    let q = p.add_cap("view.convert.quantize", 0.0, 0.0, obj! { "preset" => recipe.get("preset").cloned().unwrap_or(Json::from("Q4_K_M")) });
    p.connect(m, "value", q, "input");
    p.connect(o, "value", q, "output");
    if let Some(pr) = prev {
        p.connect(pr, "result", q, "after");
    }
    let f = p.add_cap("view.convert.fidelity", 0.0, 0.0, obj! { "ctx" => 512, "chunks" => 8 });
    p.connect(m, "value", f, "base");
    p.connect(q, "output", f, "quant");
    finish(p)
}

/// Train → set the recipe, start, read the run.
pub fn train(model: &str, dataset: &str, preset: &str, recipe: &Json) -> Pipeline {
    let mut p = Pipeline::new("Train (from Train)");
    let m = model_param(&mut p, model);
    let d = p.add(Node::new(0, BlockKind::Param, 0.0, 0.0).with("name", "dataset").with("type", "dataset").with("value", dataset).titled("Dataset"));
    let mut args = fit("view.train.recipe", recipe);
    args.insert("model", preset);
    let r = p.add_cap("view.train.recipe", 0.0, 0.0, args);
    p.connect(m, "value", r, "open_model");
    p.connect(d, "value", r, "dataset");
    let s = p.add_cap("view.train.start", 0.0, 0.0, Json::object());
    p.connect(r, "result", s, "after");
    let rd = p.add_cap("view.train.read", 0.0, 0.0, Json::object());
    p.connect(s, "result", rd, "after");
    finish(p)
}

/// Fine-tune → recipe, start, compare base and tuned, export.
pub fn finetune(model: &str, dataset: &str, recipe: &Json) -> Pipeline {
    let mut p = Pipeline::new("Fine-tune (from Train)");
    let m = model_param(&mut p, model);
    let d = p.add(Node::new(0, BlockKind::Param, 0.0, 0.0).with("name", "dataset").with("type", "dataset").with("value", dataset).titled("Dataset"));
    let r = p.add_cap("view.train.finetune", 0.0, 0.0, fit("view.train.finetune", recipe));
    p.connect(m, "value", r, "model");
    p.connect(d, "value", r, "dataset");
    let s = p.add_cap("view.train.ft_start", 0.0, 0.0, Json::object());
    p.connect(r, "result", s, "after");
    let c = p.add_cap("view.train.ft_compare", 0.0, 0.0, Json::object());
    p.connect(s, "result", c, "after");
    let e = p.add_cap("view.train.ft_export", 0.0, 0.0, obj! { "gguf" => "none" });
    p.connect(c, "result", e, "after");
    finish(p)
}

/// Edit → recipe, preview, apply to a copy, compare.
pub fn edit(model: &str, output: &str, recipe: &Json) -> Pipeline {
    let mut p = Pipeline::new("Edit (from Edit)");
    let m = model_param(&mut p, model);
    let o = p.add(Node::new(0, BlockKind::Param, 0.0, 0.0).with("name", "output").with("type", "path").with("value", output).titled("Edited copy folder"));
    let r = p.add_cap("view.edit.recipe", 0.0, 0.0, fit("view.edit.recipe", recipe));
    p.connect(m, "value", r, "model");
    p.connect(o, "value", r, "output");
    let pv = p.add_cap("view.edit.preview", 0.0, 0.0, Json::object());
    p.connect(r, "result", pv, "after");
    let a = p.add_cap("view.edit.apply", 0.0, 0.0, Json::object());
    p.connect(pv, "result", a, "after");
    p.connect(o, "value", a, "output");
    let c = p.add_cap("view.compare.with", 0.0, 0.0, Json::object());
    p.connect(a, "output", c, "path");
    finish(p)
}

/// Benchmark → choose the suite, start.
pub fn benchmark(model: &str, suite: &str, n: usize) -> Pipeline {
    let mut p = Pipeline::new("Benchmark (from Benchmark)");
    let m = model_param(&mut p, model);
    let s = p.add_cap("view.benchmark.suite", 0.0, 0.0, obj! { "name" => suite, "n" => n });
    p.connect(m, "value", s, "model");
    let b = p.add_cap("view.benchmark.start", 0.0, 0.0, Json::object());
    p.connect(s, "result", b, "after");
    finish(p)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recipes_become_valid_pipelines() {
        let caps = crate::catalog::standard();
        let ft = Json::parse(r#"{"method":"lora","lora":{"r":8.0,"lora_alpha":16.0,"target_modules":["q_proj","v_proj"]},"steps":30.0,"lr":0.0002}"#).unwrap();
        let ps = [
            convert("/m", "/o.gguf", &Json::parse(r#"{"preset":"Q5_K_M","imatrix":"","overrides":[{"pattern":"blk.*.ffn_down.weight","type":"Q8_0"}]}"#).unwrap()),
            train("/m", "/d.csv", "mlp", &Json::parse(r#"{"optimizer":"adamw","lr":0.01,"epochs":3,"eval_every":25}"#).unwrap()),
            finetune("/m", "/d.jsonl", &ft),
            edit("/m", "/out", &Json::parse(r#"{"edits":[{"kind":"remove_layers","layers":[1]}],"prompts":["a","b"]}"#).unwrap()),
            benchmark("/m", "Speed", 3),
        ];
        for p in &ps {
            assert!(p.validate(&caps).iter().all(|i| !i.error), "{}: {:?}", p.name, p.validate(&caps));
        }
        let f = ps[2].nodes.iter().find(|n| n.kind == BlockKind::Cap("view.train.finetune".into())).unwrap();
        assert_eq!(f.param_str("target_modules"), "q_proj,v_proj");
        assert_eq!(f.param("r"), Some(&Json::from(8)));
        let e = ps[3].nodes.iter().find(|n| n.kind == BlockKind::Cap("view.edit.recipe".into())).unwrap();
        assert_eq!(e.param_str("prompts"), "a|b");
    }
}
