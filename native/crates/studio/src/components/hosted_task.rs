//! One text sent to Hugging Face's own service, for models that are not chat models: is it
//! positive, which names are in it, what is the missing word, its translation, its summary. The
//! answer is drawn here. Nothing is sent before the button is pressed.

use modeldive_core::{obj, Json};
use modeldive_ui::canvas::Rect;
use modeldive_ui::{id, ButtonKind, Font, Ui};

use crate::jobs::Job;
use crate::lang::{tr, trf};
use crate::ready::Hosted;

#[derive(Debug, Clone, PartialEq)]
pub enum Answer {
    /// Labels or words with how sure the model is.
    Scores(Vec<(String, f32)>),
    Text(String),
}

#[derive(Default)]
pub struct HostedTask {
    text: Option<String>,
    job: Option<Job<Answer>>,
}

fn example(kind: Hosted, repo: &str) -> &'static str {
    match kind {
        _ if repo.contains("-ar-en") => "الشمس مشرقة اليوم.",
        Hosted::Classify if repo.contains("arabic") => "هذا الكتاب رائع.",
        Hosted::Classify => "I loved every minute of this film.",
        Hosted::Tag => "Marie Curie worked in Paris.",
        Hosted::Fill if repo.contains("roberta") => "Paris is the <mask> of France.",
        Hosted::Fill => "Paris is the [MASK] of France.",
        Hosted::Translate => "The sun is shining today.",
        Hosted::Summarise => "The city opened a new bridge on Monday after four years of work. It links the old harbour to the railway station and is reserved for people on foot and on bicycles. The trip between the two districts now takes six minutes instead of twenty.",
    }
}

/// Read the service's answer; its shapes are lists of objects, sometimes one list deeper.
pub fn read(body: &str) -> Result<Answer, String> {
    let j = Json::parse(body).map_err(|e| e.0)?;
    if let Some(e) = j.get("error") {
        return Err(e.as_str().map(str::to_string).unwrap_or_else(|| e.to_compact()));
    }
    let single = [j.clone()];
    let mut list = j.as_array().unwrap_or(&single);
    while let Some(inner) = list.first().and_then(Json::as_array) {
        list = inner;
    }
    let s = |o: &Json, k: &str| o.get(k).and_then(Json::as_str).map(str::to_string);
    if let Some(t) = list.first().and_then(|o| s(o, "translation_text").or_else(|| s(o, "summary_text")).or_else(|| s(o, "generated_text"))) {
        return Ok(Answer::Text(t));
    }
    let rows: Vec<(String, f32)> = list
        .iter()
        .filter_map(|o| {
            let score = o.get("score").and_then(Json::as_f64)? as f32;
            let label = match (s(o, "word"), s(o, "entity_group").or_else(|| s(o, "entity"))) {
                (Some(w), Some(g)) => format!("{} · {g}", w.trim()),
                _ => s(o, "token_str").or_else(|| s(o, "label"))?.trim().to_string(),
            };
            Some((label, score.clamp(0.0, 1.0)))
        })
        .collect();
    if rows.is_empty() && !list.is_empty() {
        return Err(tr("Hugging Face answered in a form ModelDive does not know."));
    }
    Ok(Answer::Scores(rows))
}

/// Send `text` to the model on Hugging Face's service.
pub fn ask(base: &str, token: &str, repo: &str, text: &str) -> Result<Answer, String> {
    let url = format!("{}/hf-inference/models/{repo}", base.trim_end_matches('/').trim_end_matches("/v1"));
    let req = crate::net::Request::post(&url, obj! { "inputs" => text }.to_compact()).header("Authorization", &format!("Bearer {token}")).header("User-Agent", "ModelDive").timeout(120);
    match crate::net::send(&req)? {
        (200..=299, body) => read(&body),
        (401 | 403, _) => Err(tr("Hugging Face refused the token: add one with access to Inference Providers.")),
        (s, body) => Err(trf("Hosted inference failed (HTTP {}): {}", &[&s, &body.chars().take(200).collect::<String>()])),
    }
}

impl HostedTask {
    /// Draw the box, the button and the answer; returns the height used.
    pub fn draw(&mut self, ui: &mut Ui, r: Rect, repo: &str, kind: Hosted) -> f32 {
        let t = ui.theme.clone();
        let text = self.text.get_or_insert_with(|| example(kind, repo).to_string());
        let busy = self.job.as_mut().is_some_and(|j| j.running());
        let run = tr("Run on Hugging Face");
        let bw = ui.button_width(&run).min(r.w * 0.5);
        let enter = ui.text_field(id("hosted-task-text"), ui.at(r, 0.0, (r.w - bw - 10.0).max(60.0), r.y, 34.0), text, &tr("Write a text"));
        let go = ui.button_enabled(ui.at(r, r.w - bw, bw, r.y, 34.0), &run, ButtonKind::Primary, !busy && !text.trim().is_empty());
        if (go || enter) && !busy && !text.trim().is_empty() {
            let (repo, text) = (repo.to_string(), text.clone());
            self.job = Some(
                Job::spawn(move |_| {
                    let token = modeldive_core::remote::token().ok_or_else(|| tr("To run on Hugging Face, add a token below first."))?;
                    ask(&crate::settings::hf_router(), &token, &repo, &text)
                })
                .named(&tr("Asking Hugging Face…")),
            );
        }
        let mut y = r.y + 48.0;
        match self.job.as_mut().map(|j| j.done()) {
            None => {}
            Some(None) => {
                super::working(ui, Rect::new(r.x, y, r.w, 30.0), &tr("Asking Hugging Face…"), 0.0);
                ui.wake_in(0.1);
                y += 40.0;
            }
            Some(Some(Err(e))) => {
                y += ui.paragraph(Rect::new(r.x, y, r.w, 60.0), e, 13.0, Font::Regular, t.critical) + 8.0;
            }
            Some(Some(Ok(Answer::Text(s)))) => {
                y += ui.paragraph(Rect::new(r.x, y, r.w, 200.0), s, 15.0, Font::Medium, t.ink) + 8.0;
            }
            Some(Some(Ok(Answer::Scores(rows)))) => {
                if rows.is_empty() {
                    ui.label(Rect::new(r.x, y, r.w, 22.0), &tr("Nothing found in this text."), 13.0, Font::Regular, t.ink2);
                    y += 28.0;
                }
                for (label, score) in rows.iter().take(8) {
                    let lw = (r.w * 0.36).min(220.0);
                    ui.label(ui.at(r, 0.0, lw - 10.0, y, 22.0), label, 13.0, Font::Medium, t.ink);
                    ui.progress(ui.at(r, lw, (r.w - lw - 60.0).max(20.0), y + 8.0, 6.0), *score);
                    ui.label(ui.at(r, r.w - 50.0, 50.0, y, 22.0), &format!("{:.1}%", score * 100.0), 12.0, Font::Mono, t.ink2);
                    y += 26.0;
                }
            }
        }
        y - r.y
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_every_shape() {
        let scores = |b: &str| match read(b).unwrap() { Answer::Scores(s) => s, a => panic!("{a:?}") };
        assert_eq!(scores(r#"[[{"label":"POSITIVE","score":0.99},{"label":"NEGATIVE","score":0.01}]]"#)[0], ("POSITIVE".into(), 0.99));
        assert_eq!(scores(r#"[{"entity_group":"PER","score":0.5,"word":"Marie Curie","start":0,"end":11}]"#)[0].0, "Marie Curie · PER");
        assert_eq!(scores(r#"[{"sequence":"paris is the capital","score":0.75,"token":3,"token_str":" capital"}]"#)[0].0, "capital");
        assert!(scores("[]").is_empty());
        assert_eq!(read(r#"[{"translation_text":"أهلا"}]"#), Ok(Answer::Text("أهلا".into())));
        assert_eq!(read(r#"{"summary_text":"Short."}"#), Ok(Answer::Text("Short.".into())));
        assert_eq!(read(r#"{"error":"Model is loading"}"#), Err("Model is loading".into()));
        assert!(read(r#"[{"odd":1}]"#).is_err());
    }

    #[test]
    fn asks_the_right_address_with_the_token() {
        use std::io::{Read, Write};
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        let seen = std::thread::spawn(move || {
            let (mut s, _) = l.accept().unwrap();
            let mut got = String::new();
            let mut b = [0u8; 4096];
            while !got.contains("\"inputs\"") {
                let n = s.read(&mut b).unwrap();
                if n == 0 { break; }
                got.push_str(&String::from_utf8_lossy(&b[..n]));
            }
            let body = r#"[{"translation_text":"ok"}]"#;
            write!(s, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
            got
        });
        assert_eq!(ask(&format!("http://127.0.0.1:{port}/v1"), "test-token", "a/b", "hello"), Ok(Answer::Text("ok".into())));
        let got = seen.join().unwrap();
        assert!(got.starts_with("POST /hf-inference/models/a/b "), "{got}");
        assert!(got.to_lowercase().contains("authorization: bearer test-token"));
    }
}
