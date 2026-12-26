//! Trust: is it safe to load, where does it come from, may I use it — and a report to share.
//! The safety scan (ROADMAP E14) starts when a model opens; the provenance and licence card
//! (E19) and SHA-256 fingerprints fill in here; "Export report" writes the shareable HTML (E18).

use crate::lang::{mark, tr, trf};
use modeldive_core::{obj, Json};
use modeldive_ui::canvas::Rect;
use modeldive_ui::{ButtonKind, Font, Ui};

use super::{empty, error, stat, working, View};
use crate::jobs::{Job, Stream};
use crate::trust;
use crate::util::{arr, s};
use crate::Ctx;

#[derive(Default)]
pub struct Trust {
    tab: usize,
    job: Option<Job<Json>>,
    hashes: Option<Stream<(String, String)>>,
    saved: Option<String>,
    findings: crate::components::table::Table,
    imports: crate::components::table::Table,
    fields: crate::components::table::Table,
    files: crate::components::table::Table,
}

const TABS: [&str; 3] = [mark("Safety"), mark("Provenance and licence"), mark("Fingerprints")];
const TAB_IDS: [&str; 3] = ["safety", "provenance", "fingerprints"];

impl Trust {
    fn start(&mut self, ctx: &Ctx, rescan: bool) {
        let Some(m) = ctx.model.as_ref() else { return };
        let path = m.path.clone();
        let (meta, config, format) = (m.source.metadata(), m.source.config(), m.source.format());
        let ready = if rescan { None } else { trust::on_open_result(&path) };
        self.job = Some(Job::spawn(move |p| {
            p.set(0.1, tr("Reading the files"));
            let safety = match ready {
                Some(j) => j,
                None => trust::safety::scan(&path, Some(&meta), &|| p.cancelled()),
            };
            p.set(0.8, tr("Reading the model card"));
            let card = trust::provenance::card(&path, &meta, &config, &format);
            Ok(obj! { "safety" => safety, "card" => card })
        }).named(&tr("Safety scan")));
    }

    fn result(&self) -> Option<&Json> {
        self.job.as_ref().and_then(|j| j.result.as_ref()).and_then(|r| r.as_ref().ok())
    }

    fn start_hashes(&mut self, ctx: &Ctx) {
        let Some(m) = ctx.model.as_ref() else { return };
        let (root, files) = trust::safety::files_of(&m.path);
        let total: u64 = files.iter().filter_map(|f| std::fs::metadata(f).ok()).map(|m| m.len()).sum::<u64>().max(1);
        self.hashes = Some(Stream::spawn(move |send, p| {
            let mut done_before = 0u64;
            for f in &files {
                let name = trust::safety_rel(&root, f);
                let size = std::fs::metadata(f).map(|m| m.len()).unwrap_or(0);
                let r = trust::hash::file(f, &mut |done| {
                    p.set((done_before + done) as f32 / total as f32, trf("Fingerprinting {}", &[&name]));
                    !p.cancelled()
                });
                done_before += size;
                match r {
                    Ok(Some(h)) => {
                        if !send((name, h)) {
                            return;
                        }
                    }
                    Ok(None) => return,
                    Err(e) => {
                        send((name, format!("({e})")));
                    }
                }
            }
        }).named(&tr("Fingerprints")));
    }

    fn hash_list(&self) -> Vec<(String, String)> {
        self.hashes.as_ref().map(|h| h.items.clone()).unwrap_or_default()
    }

    /// The report; fingerprints computed first when asked and missing.
    fn report_html(&mut self, ctx: &Ctx, fingerprints: bool) -> Result<String, String> {
        let Some(m) = ctx.model.as_ref() else { return Err("no model open".into()) };
        let res = match self.result() {
            Some(r) => r.clone(),
            None => {
                let (meta, config, format) = (m.source.metadata(), m.source.config(), m.source.format());
                obj! { "safety" => trust::safety::scan(&m.path, Some(&meta), &|| false), "card" => trust::provenance::card(&m.path, &meta, &config, &format) }
            }
        };
        let mut hashes = self.hash_list();
        if fingerprints && self.hashes.as_ref().is_none_or(|h| h.open || h.items.is_empty()) {
            let (root, files) = trust::safety::files_of(&m.path);
            hashes = files.iter().filter_map(|f| trust::hash::file(f, &mut |_| true).ok().flatten().map(|h| (trust::safety_rel(&root, f), h))).collect();
        }
        let mut summary = m.summary.clone();
        if s(&summary, "name").is_empty() {
            summary.insert("name", m.path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default());
        }
        Ok(trust::report::html(&summary, res.get("card").unwrap_or(&Json::Null), res.get("safety").unwrap_or(&Json::Null), &hashes, &trust::today()))
    }
}

impl View for Trust {
    fn name(&self) -> &'static str {
        mark("Trust")
    }
    fn group(&self) -> &'static str {
        mark("Model")
    }
    fn hint(&self) -> &'static str {
        mark("Is it safe to load, where it comes from, what the licence allows, file fingerprints, and a report to share")
    }
    fn applies(&self, _kind: crate::ModelKind) -> bool {
        true
    }
    fn reset(&mut self) {
        self.job = None;
        self.hashes = None;
        self.saved = None;
    }
    fn busy(&self) -> bool {
        self.job.as_ref().is_some_and(|j| j.result.is_none()) || self.hashes.as_ref().is_some_and(|h| h.open)
    }
    fn context(&self, _ctx: &Ctx) -> String {
        match self.result() {
            Some(j) => {
                let sf = j.get("safety").cloned().unwrap_or(Json::Null);
                let c = j.get("card").cloned().unwrap_or(Json::Null);
                let lic = c.get("licence").cloned().unwrap_or(Json::Null);
                let findings: Vec<String> = arr(&sf, "findings").iter().filter(|f| s(f, "severity") != "info").take(12).map(|f| format!("[{}] {}: {}", s(f, "severity"), s(f, "file"), s(f, "what"))).collect();
                format!(
                    "Trust view, tab {}. Safety verdict: {} ({} danger, {} review). {} Licence: {} ({}), commercial use: {}. Lineage: {}. Warnings: {}. Fingerprints: {} files hashed.",
                    TAB_IDS[self.tab],
                    s(&sf, "verdict"),
                    sf.get("danger").and_then(Json::as_i64).unwrap_or(0),
                    sf.get("review").and_then(Json::as_i64).unwrap_or(0),
                    findings.join("; "),
                    s(&lic, "id"),
                    s(&lic, "name"),
                    s(&lic, "commercial"),
                    s(&c, "lineage"),
                    arr(&c, "warnings").iter().filter_map(Json::as_str).collect::<Vec<_>>().join("; "),
                    self.hash_list().len()
                )
            }
            None => "Trust view: scanning.".into(),
        }
    }
    fn actions(&self) -> Vec<super::ActionSpec> {
        use super::ActionSpec as A;
        let data = crate::catalog::spec::t("object", "tab, safety {verdict danger|review|clean, files_scanned, pickles, danger, review, info, findings [{severity, file, kind, what}], imports [{file, module, name, count, severity}], notes}, card {fields [{key, value, from}], licence {id, name, commercial yes|no|conditions|unknown, note, file, file_reads_as}, lineage, model_card, warnings, files [{file, bytes, modified}]}, fingerprints [{file, sha256}], fingerprinting (bool), saved (report path).");
        vec![
            A::new("scan", mark("Scan again"), "Run the safety scan again over the model's files (pickles walked opcode by opcode, never executed; Keras Lambda layers; custom code; chat templates; safetensors headers) and re-read the provenance card.").long().returns("data", data.clone()),
            A::new("tab", mark("Choose a tab"), "Show the safety findings, the provenance and licence card, or the file fingerprints.").choice("tab", "Which tab.", &TAB_IDS).req().returns("data", data.clone()),
            A::new("fingerprints", mark("Compute fingerprints"), "Compute the SHA-256 of every model file (streamed; the list fills in as each file finishes). Compare with the Hub's LFS hashes or a publisher's checksums.").long().returns("data", data.clone()),
            A::new("report", mark("Export report"), "Write a shareable, self-contained HTML report (summary, safety scan, provenance and licence, fingerprints) in the app's language; print it to PDF from a browser.").path("file", "Where to write it (.html).").req().bool("fingerprints", "Compute SHA-256 fingerprints first if they are missing (reads every file).").bool("overwrite", "Replace the file when it exists.").returns("data", data.clone()),
            A::new("read", mark("Read the trust card"), "The safety scan, the provenance and licence card and the fingerprints, as data.").read_only().returns("data", data),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        ctx.model.as_ref()?;
        match action {
            "scan" => {
                self.start(ctx, true);
                Some("scanning".into())
            }
            "tab" => {
                self.tab = TAB_IDS.iter().position(|t| Some(*t) == args.get("tab").and_then(Json::as_str))?;
                Some(format!("showing {}", TAB_IDS[self.tab]))
            }
            "fingerprints" => {
                self.tab = 2;
                self.start_hashes(ctx);
                Some("fingerprinting".into())
            }
            "report" => {
                let file = args.get("file").and_then(Json::as_str)?.to_string();
                let fp = args.get("fingerprints").and_then(Json::as_bool).unwrap_or(false);
                let overwrite = args.get("overwrite").and_then(Json::as_bool).unwrap_or(false);
                let written = self.report_html(ctx, fp).and_then(|html| crate::catalog::util::write_file_checked(std::path::Path::new(&file), html.as_bytes(), overwrite).map_err(|e| e.message));
                Some(match written {
                    Ok(()) => {
                        self.saved = Some(file.clone());
                        format!("saved {file}")
                    }
                    Err(e) => format!("could not write the report: {e}"),
                })
            }
            "read" => Some("read".into()),
            _ => None,
        }
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        let r = self.result();
        obj! {
            "tab" => TAB_IDS[self.tab],
            "safety" => r.and_then(|j| j.get("safety").cloned()),
            "card" => r.and_then(|j| j.get("card").cloned()),
            "fingerprints" => Json::Array(self.hash_list().into_iter().map(|(f, h)| obj! { "file" => f, "sha256" => h }).collect()),
            "fingerprinting" => self.hashes.as_ref().is_some_and(|h| h.open),
            "saved" => self.saved.clone(),
        }
    }
    fn save_to(&mut self, ctx: &mut Ctx, path: &str) {
        // The save panel already asked about replacing a file.
        match self.report_html(ctx, false).and_then(|html| std::fs::write(path, html).map_err(|e| e.to_string())) {
            Ok(()) => self.saved = Some(path.to_string()),
            Err(e) => ctx.notice = Some((e, 0.0)),
        }
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        if ctx.model.is_none() {
            return;
        }
        if self.job.is_none() {
            if let Ok(t) = std::env::var("MODELDIVE_TRUST_TAB") {
                self.tab = TAB_IDS.iter().position(|x| *x == t).unwrap_or(0);
            }
            self.start(ctx, false);
            if std::env::var("MODELDIVE_TRUST_HASH").is_ok() {
                self.start_hashes(ctx);
            }
        }
        if let Some(h) = self.hashes.as_mut() {
            h.pump();
        }
        let t = ui.theme.clone();
        let labels = [tr("Export report…"), tr("Scan again")];
        let (body, clicked) = crate::components::header::header_bound(ui, r, &tr("Trust"), &tr("Whether loading this model elsewhere could run code, where it comes from and what its licence allows. Nothing here runs the model's code."), &labels, &["report", "scan"]);
        match clicked {
            Some(0) => modeldive_ui::request_save("model-report.html"),
            Some(1) => self.start(ctx, true),
            _ => {}
        }
        let (tabs_r, rest) = body.take_top(40.0);
        if let Some(k) = super::segmented(ui, ui.at(tabs_r, 0.0, 520.0_f32.min(tabs_r.w), tabs_r.y, 30.0), &TABS, self.tab) {
            self.tab = k;
        }
        if let Some(sv) = &self.saved {
            let w = 360.0_f32.min(tabs_r.w - 530.0).max(0.0);
            if w > 80.0 {
                let lr = ui.at(tabs_r, tabs_r.w - w, w, tabs_r.y + 6.0, 20.0);
                ui.label(lr, &trf("Report saved: {}", &[sv]), 11.5, Font::Mono, t.muted);
            }
        }
        let Some(job) = self.job.as_mut() else { return };
        let j = match job.done() {
            None => {
                let (k, msg) = job.progress.get();
                return working(ui, rest, &if msg.is_empty() { tr("Scanning") } else { msg }, k);
            }
            Some(Err(e)) => return error(ui, rest, &e.clone()),
            Some(Ok(j)) => j.clone(),
        };
        let safety = j.get("safety").cloned().unwrap_or(Json::Null);
        let card = j.get("card").cloned().unwrap_or(Json::Null);
        // The verdict band, always visible.
        let (band, rest) = rest.take_top(102.0);
        let verdict = s(&safety, "verdict");
        let col = match verdict {
            "danger" => t.critical,
            "review" => t.warning,
            _ => t.good,
        };
        let lic = card.get("licence").cloned().unwrap_or(Json::Null);
        let commercial = s(&lic, "commercial");
        let lcol = match commercial {
            "yes" => t.good,
            "no" => t.critical,
            _ => t.warning,
        };
        let halves = band.pad(0.0, 0.0, 0.0, 12.0).columns(2, 12.0);
        for (k, half) in halves.iter().enumerate() {
            ui.card(*half);
            let stripe = ui.at(*half, 0.0, 5.0, half.y + 10.0, half.h - 20.0);
            ui.canvas.fill_round_rect(stripe, 2.5, if k == 0 { col } else { lcol });
            let inner = half.pad(18.0, 10.0, 14.0, 8.0);
            let (title, line) = if k == 0 {
                let (w, expl) = trust::report::verdict_words(verdict);
                (w, expl)
            } else {
                let name = if s(&lic, "id").is_empty() { tr("No licence stated") } else { format!("{} · {}", crate::lang::tr_dyn(s(&lic, "name")), s(&lic, "id")) };
                {
                    let (cw, note) = (trust::report::commercial_words(commercial), crate::lang::tr_dyn(s(&lic, "note")));
                    (name, if note.trim_end_matches('.') == cw { cw } else { format!("{cw}. {note}") })
                }
            };
            let kicker = if k == 0 { tr("Safety scan") } else { tr("Licence") };
            ui.label(Rect::new(inner.x, inner.y, inner.w, 16.0), &kicker.to_uppercase(), 10.5, Font::Bold, t.muted);
            ui.label(Rect::new(inner.x, inner.y + 16.0, inner.w, 24.0), &title, 16.0, Font::Bold, if k == 0 { col } else { t.ink });
            ui.paragraph(Rect::new(inner.x, inner.y + 42.0, inner.w, 34.0), &line, 12.0, Font::Regular, t.ink2);
        }
        use crate::components::table::{Column, Value};
        match self.tab {
            0 => {
                let (cards, rest) = rest.take_top(76.0);
                let cs = cards.pad(0.0, 0.0, 0.0, 12.0).columns(4, 10.0);
                let n = |k: &str| safety.get(k).and_then(Json::as_i64).unwrap_or(0);
                stat(ui, cs[0], &tr("Files read"), &crate::util::thousands(n("files_scanned") as u64));
                stat(ui, cs[1], &tr("Pickles walked"), &n("pickles").to_string());
                stat(ui, cs[2], &tr("Could run code"), &n("danger").to_string());
                stat(ui, cs[3], &tr("To review"), &n("review").to_string());
                let findings: Vec<Json> = arr(&safety, "findings").to_vec();
                let imports: Vec<Json> = arr(&safety, "imports").to_vec();
                if findings.is_empty() {
                    return empty(ui, rest, &tr("Nothing to report"), &tr("No pickles, code, templates or headers were found to check."));
                }
                let (top, bottom) = if imports.is_empty() { (rest, Rect::new(rest.x, rest.bottom(), rest.w, 0.0)) } else { rest.take_top(rest.h * 0.55) };
                ui.card(top);
                let cols = [Column::new(mark("Severity"), 0.12), Column::new(mark("File"), 0.3).mono(), Column::new(mark("Finding"), 0.58)];
                let sev_rank = |s: &str| match s {
                    "danger" => 2.0,
                    "review" => 1.0,
                    _ => 0.0,
                };
                let cell = |r: usize, c: usize| {
                    let f = &findings[r];
                    match c {
                        0 => Value::Num(sev_rank(s(f, "severity")), trust::report::severity_word(s(f, "severity"))),
                        1 => Value::Text(s(f, "file").to_string()),
                        _ => Value::Text(s(f, "what").to_string()),
                    }
                };
                self.findings.draw(ui, ctx, "trust-findings", top.inset(6.0), &cols, findings.len(), 28.0, &cell, None);
                if !imports.is_empty() {
                    let b = bottom.pad(0.0, 12.0, 0.0, 0.0);
                    ui.label(Rect::new(b.x, b.y, b.w, 20.0), &tr("Imports in pickles"), 13.0, Font::Bold, t.ink);
                    let b = b.pad(0.0, 24.0, 0.0, 0.0);
                    ui.card(b);
                    let cols = [Column::new(mark("Severity"), 0.12), Column::new(mark("Import"), 0.46).mono(), Column::new(mark("Times"), 0.1), Column::new(mark("File"), 0.32).mono()];
                    let cell = |r: usize, c: usize| {
                        let i = &imports[r];
                        match c {
                            0 => Value::Num(sev_rank(s(i, "severity")), trust::report::severity_word(s(i, "severity"))),
                            1 => Value::Text(format!("{}.{}", s(i, "module"), s(i, "name"))),
                            2 => {
                                let n = i.get("count").and_then(Json::as_f64).unwrap_or(0.0);
                                Value::Num(n, crate::util::thousands(n as u64))
                            }
                            _ => Value::Text(s(i, "file").to_string()),
                        }
                    };
                    self.imports.draw(ui, ctx, "trust-imports", b.inset(6.0), &cols, imports.len(), 26.0, &cell, None);
                }
            }
            1 => {
                let warnings: Vec<String> = arr(&card, "warnings").iter().filter_map(Json::as_str).map(crate::lang::tr_dyn).collect();
                let lineage = s(&card, "lineage").to_string();
                let mut area = rest;
                if !lineage.is_empty() {
                    let (l, r2) = area.take_top(28.0);
                    ui.label(l, &format!("{}: {}", tr("Lineage"), lineage), 13.5, Font::Medium, t.ink);
                    area = r2;
                }
                for w in &warnings {
                    let (l, r2) = area.take_top(24.0);
                    ui.label(l, &format!("⚠ {w}"), 12.5, Font::Regular, t.warning);
                    area = r2;
                }
                let fields: Vec<Json> = arr(&card, "fields").to_vec();
                if fields.is_empty() {
                    return empty(ui, area.pad(0.0, 8.0, 0.0, 0.0), &tr("No provenance recorded"), &tr("The files carry no model card, licence or format metadata about where they come from."));
                }
                let area = area.pad(0.0, 6.0, 0.0, 0.0);
                ui.card(area);
                let cols = [Column::new(mark("Field"), 0.2), Column::new(mark("Value"), 0.58), Column::new(mark("Read from"), 0.22)];
                let cell = |r: usize, c: usize| {
                    let f = &fields[r];
                    match c {
                        0 => Value::Text(trust::report::field_label(s(f, "key"))),
                        1 => Value::Text(match f.get("value") {
                            Some(Json::Str(v)) => v.clone(),
                            Some(Json::Array(a)) => a.iter().map(|x| x.as_str().map(String::from).unwrap_or_else(|| x.to_compact())).collect::<Vec<_>>().join(", "),
                            Some(v) => v.to_compact(),
                            None => String::new(),
                        }),
                        _ => Value::Text(s(f, "from").to_string()),
                    }
                };
                self.fields.draw(ui, ctx, "trust-fields", area.inset(6.0), &cols, fields.len(), 28.0, &cell, None);
            }
            _ => {
                let files: Vec<Json> = arr(&card, "files").to_vec();
                let hashes = self.hash_list();
                // A small model takes a moment to read: its fingerprints are simply there.
                let size: i64 = files.iter().filter_map(|f| f.get("bytes").and_then(Json::as_i64)).sum();
                if self.hashes.is_none() && !files.is_empty() && size < 300 << 20 {
                    self.start_hashes(ctx);
                }
                let running = self.hashes.as_ref().is_some_and(|h| h.open);
                let (bar, area) = rest.take_top(42.0);
                let label = if running { tr("Stop") } else if hashes.is_empty() { tr("Compute fingerprints") } else { tr("Compute again") };
                let bw = ui.button_width(&label).max(170.0);
                modeldive_ui::audit::bind("fingerprints");
                if ui.button(ui.at(bar, 0.0, bw, bar.y, 30.0), &label, if running { ButtonKind::Normal } else { ButtonKind::Primary }) {
                    if running {
                        if let Some(h) = &self.hashes {
                            h.progress.cancel();
                        }
                    } else {
                        self.start_hashes(ctx);
                    }
                }
                let note = if running {
                    let (k, msg) = self.hashes.as_ref().map(|h| h.progress.get()).unwrap_or_default();
                    format!("{} · {:.0}%", msg, k * 100.0)
                } else {
                    trf("{} of {} files fingerprinted (SHA-256, as sha256sum and the Hugging Face LFS pointers show)", &[&hashes.len(), &files.len()])
                };
                ui.label(ui.at(bar, bw + 14.0, (bar.w - bw - 14.0).max(0.0), bar.y + 6.0, 20.0), &note, 12.0, Font::Regular, t.ink2);
                if running {
                    let k = self.hashes.as_ref().map(|h| h.progress.get().0).unwrap_or(0.0).clamp(0.0, 1.0);
                    let track = Rect::new(bar.x, bar.y + 34.0, bar.w, 3.0);
                    ui.canvas.fill_round_rect(track, 1.5, t.track);
                    ui.canvas.fill_round_rect(ui.at(track, 0.0, track.w * k, track.y, 3.0), 1.5, t.series);
                }
                ui.card(area);
                let cols = [Column::new(mark("File"), 0.3).mono(), Column::new(mark("Size"), 0.1), Column::new(mark("SHA-256"), 0.44).mono(), Column::new(mark("Check"), 0.16)];
                let cell = |r: usize, c: usize| {
                    let f = &files[r];
                    match c {
                        0 => Value::Text(s(f, "file").to_string()),
                        1 => {
                            let b = f.get("bytes").and_then(Json::as_f64).unwrap_or(0.0);
                            Value::Num(b, crate::util::bytes(b))
                        }
                        2 => Value::Text(hashes.iter().find(|(n, _)| n == s(f, "file")).map(|(_, h)| h.clone()).unwrap_or_else(|| if running { "…".into() } else { "—".into() })),
                        _ => {
                            let h = hashes.iter().find(|(n, _)| n == s(f, "file")).map(|(_, h)| h.as_str()).unwrap_or("");
                            Value::Text(trust::report::check_words(h, s(f, "expected_sha256")).1)
                        }
                    }
                };
                self.files.draw(ui, ctx, "trust-files", area.inset(6.0), &cols, files.len(), 28.0, &cell, None);
            }
        }
    }
}
