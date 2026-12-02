//! Deploy: where this model can run and how — the precision that fits each class of machine,
//! the memory it takes there, a speed ceiling and the runtimes to use (ROADMAP E17).

use crate::lang::{mark, tr, tr_dyn, trf};
use modeldive_core::Json;
use modeldive_ui::canvas::Rect;
use modeldive_ui::{Font, Ui};

use super::{empty, stat, View};
use crate::pro::deploy;
use crate::util::{arr, s};
use crate::Ctx;

pub struct Deploy {
    context: usize,
    table: crate::components::table::Table,
}

impl Default for Deploy {
    fn default() -> Self {
        let context = std::env::var("MODELDIVE_DEPLOY_CONTEXT").ok().and_then(|v| CONTEXTS.iter().position(|c| c.to_string() == v)).unwrap_or(0);
        Deploy { context, table: Default::default() }
    }
}

const CONTEXTS: [usize; 4] = [4096, 16384, 32768, 131072];
const CONTEXT_LABELS: [&str; 4] = ["4K", "16K", "32K", "128K"];

fn quality_word(q: &str) -> String {
    match q {
        "lossless" => tr("Same as the original"),
        "near" => tr("Nearly the same"),
        "small" => tr("Small loss"),
        "noticeable" => tr("Noticeable loss"),
        _ => tr("Does not fit"),
    }
}

impl Deploy {
    fn advice(&self, ctx: &Ctx) -> Option<Json> {
        let m = ctx.model.as_ref()?;
        let n = |k: &str| m.summary.get(k).and_then(Json::as_f64).unwrap_or(0.0);
        Some(deploy::advise(n("params"), n("bytes"), m.kind, &m.source.format(), &m.source.config(), CONTEXTS[self.context] as f64))
    }
}

impl View for Deploy {
    fn name(&self) -> &'static str {
        mark("Deploy")
    }
    fn group(&self) -> &'static str {
        mark("Model")
    }
    fn hint(&self) -> &'static str {
        mark("Which precision fits a phone, a laptop, a Mac, a GPU or a server, how fast it could answer there, and what to run it with")
    }
    fn applies(&self, _kind: crate::ModelKind) -> bool {
        true
    }
    fn context(&self, ctx: &Ctx) -> String {
        let Some(a) = self.advice(ctx) else { return "Deploy view: no model.".into() };
        let rows: Vec<String> = arr(&a, "targets").iter().map(|r| if r.get("fits").and_then(Json::as_bool) == Some(true) { format!("{}: {} ({:.1} GB, ~{:.0} tok/s max) via {}", s(r, "name"), s(r, "precision"), r.get("memory").and_then(Json::as_f64).unwrap_or(0.0) / 1e9, r.get("tokens_per_second").and_then(Json::as_f64).unwrap_or(0.0), s(r, "runtime")) } else { format!("{}: does not fit", s(r, "name")) }).collect();
        format!("Deploy view, context {} tokens. {}", CONTEXTS[self.context], rows.join("; "))
    }
    fn actions(&self) -> Vec<super::ActionSpec> {
        use super::ActionSpec as A;
        let data = crate::catalog::spec::t("object", "params, bytes, format, kind, context, kv_cache (bytes at 16 bits), active_share, decoder, sizes [{precision, bits, weights, total}], targets [{target, name, fits, precision, memory, headroom, tokens_per_second (upper bound), quality lossless|near|small|noticeable, runtime}], smallest_good.");
        vec![
            A::new("context", mark("Choose the context length"), "The context the KV cache is sized for.").choice("tokens", "Context length in tokens.", &["4096", "16384", "32768", "131072"]).req().returns("data", data.clone()),
            A::new("read", mark("Read the deployment advice"), "For each class of machine: the best precision that fits, memory, a bandwidth speed ceiling and suggested runtimes, as data.").read_only().returns("data", data),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        ctx.model.as_ref()?;
        match action {
            "context" => {
                let v = args.get("tokens").and_then(|j| j.as_str().map(String::from).or_else(|| j.as_i64().map(|i| i.to_string())))?;
                self.context = CONTEXTS.iter().position(|c| c.to_string() == v)?;
                Some(format!("context {v}"))
            }
            "read" => Some("read".into()),
            _ => None,
        }
    }
    fn data(&self, ctx: &Ctx) -> Json {
        self.advice(ctx).unwrap_or(Json::Null)
    }
    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let Some(a) = self.advice(ctx) else { return };
        let t = ui.theme.clone();
        let r = super::header(ui, r, &tr("Deploy"), &tr("Where this model can run: the best precision that fits each class of machine, the memory it takes, the most tokens per second its memory bandwidth allows, and what to run it with. Estimates, not measurements."));
        let g = |k: &str| a.get(k).and_then(Json::as_f64).unwrap_or(0.0);
        if g("params") <= 0.0 {
            return empty(ui, r, &tr("No size known"), &tr("The file does not say how many parameters the model has."));
        }
        let (tiles, rest) = r.take_top(78.0);
        let ts = tiles.pad(0.0, 0.0, 0.0, 12.0).columns(4, 10.0);
        stat(ui, ts[0], &tr("Parameters"), &crate::util::count(g("params")));
        stat(ui, ts[1], &tr("On disk"), &crate::util::bytes(g("bytes")));
        stat(ui, ts[2], &tr("KV cache"), &if g("kv_cache") > 0.0 { crate::util::bytes(g("kv_cache")) } else { "—".into() });
        let best = s(&a, "smallest_good").to_string();
        let best_name = arr(&a, "targets").iter().find(|r| s(r, "target") == best).map(|r| tr_dyn(s(r, "name"))).unwrap_or_else(|| tr("none of these"));
        stat(ui, ts[3], &tr("Smallest machine at full quality"), &best_name);
        let (bar, rest) = rest.take_top(40.0);
        ui.label(ui.at(bar, 0.0, 130.0, bar.y + 6.0, 20.0), &tr("Context length"), 12.0, Font::Medium, t.ink2);
        if let Some(k) = super::segmented(ui, ui.at(bar, 136.0, 300.0_f32.min(bar.w - 136.0).max(0.0), bar.y, 30.0), &CONTEXT_LABELS, self.context) {
            self.context = k;
        }
        let targets: Vec<Json> = arr(&a, "targets").to_vec();
        let (foot, body) = rest.take_bottom(26.0);
        ui.card(body);
        use crate::components::table::{Column, Value};
        let cols = [Column::new(mark("Machine"), 0.22), Column::new(mark("Precision"), 0.1).mono(), Column::new(mark("Memory"), 0.1), Column::new(mark("Quality"), 0.15), Column::new(mark("Tokens/s at most"), 0.12), Column::new(mark("Run it with"), 0.31)];
        let decoder = a.get("decoder").and_then(Json::as_bool) == Some(true);
        let cell = |r: usize, c: usize| {
            let x = &targets[r];
            let fits = x.get("fits").and_then(Json::as_bool) == Some(true);
            let n = |k: &str| x.get(k).and_then(Json::as_f64).unwrap_or(0.0);
            match c {
                0 => Value::Text(tr_dyn(s(x, "name"))),
                1 => Value::Text(if fits { s(x, "precision").to_string() } else { "—".into() }),
                2 => Value::Num(n("memory"), crate::util::bytes(n("memory"))),
                3 => Value::Num(if fits { 1.0 } else { 0.0 }, quality_word(s(x, "quality"))),
                4 => Value::Num(n("tokens_per_second"), if fits && decoder { format!("~{:.0}", n("tokens_per_second")) } else { "—".into() }),
                _ => Value::Text(s(x, "runtime").to_string()),
            }
        };
        self.table.draw(ui, ctx, "deploy-targets", body.inset(6.0), &cols, targets.len(), 30.0, &cell, None);
        ui.label(foot.pad(0.0, 8.0, 0.0, 0.0), &trf("Sizes: parameters × bits per weight (llama.cpp averages) + KV cache at 16 bits + 10%. Speed: bandwidth ÷ bytes read per token ({}% of weights active); real runs reach 50–80% of it.", &[&format!("{:.0}", g("active_share") * 100.0)]), 10.5, Font::Regular, t.muted);
    }
}
