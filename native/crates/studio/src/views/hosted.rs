//! Chat with a Hugging Face model through hosted inference (Inference Providers, an
//! OpenAI-compatible route), for a model opened from the Hub whose user chose "hosted". Clearly
//! labelled: it runs on Hugging Face servers, needs a token and may cost money.

use modeldive_core::{obj, Json};
use modeldive_ui::canvas::Rect;
use modeldive_ui::{id, ButtonKind, Font, Ui};

use crate::components::header;
use crate::jobs::Stream;
use crate::lang::{tr, trf};
use crate::Ctx;

pub enum Piece {
    Text(String),
    Failed(String),
}

#[derive(Default)]
pub struct HostedChat {
    turns: Vec<(String, String)>,
    input: String,
    stream: Option<Stream<Piece>>,
}

/// One OpenAI-style streaming chat request; each content delta is passed to `send`.
pub fn chat(base: &str, key: &str, model: &str, messages: &[(String, String)], send: &dyn Fn(Piece) -> bool) {
    let body = obj! {
        "model" => model,
        "stream" => true,
        "max_tokens" => 512i64,
        "messages" => Json::Array(messages.iter().map(|(r, c)| obj! { "role" => r.clone(), "content" => c.clone() }).collect()),
    };
    let req = crate::net::Request::post(&format!("{}/chat/completions", base.trim_end_matches('/')), body.to_compact()).header("Authorization", &format!("Bearer {key}")).header("User-Agent", "ModelDive").timeout(300);
    let mut error_body = String::new();
    let mut got = false;
    let r = crate::net::stream(&req, |line| {
        let Some(data) = line.strip_prefix("data:") else {
            error_body.push_str(line);
            return true;
        };
        let data = data.trim();
        if data == "[DONE]" {
            return true;
        }
        let Ok(j) = Json::parse(data) else { return true };
        let piece = j.at(&["choices"]).and_then(Json::as_array).and_then(|c| c.first()).and_then(|c| c.at(&["delta", "content"])).and_then(Json::as_str).unwrap_or("");
        got |= !piece.is_empty();
        piece.is_empty() || send(Piece::Text(piece.to_string()))
    });
    match r {
        Ok(s) if (200..300).contains(&s) => {}
        Ok(0) if got => {}
        Ok(401 | 403) => {
            send(Piece::Failed(tr("Hugging Face refused the token: add one with access to Inference Providers.")));
        }
        Ok(s) => {
            send(Piece::Failed(trf("Hosted inference failed (HTTP {}): {}", &[&s, &error_body.chars().take(200).collect::<String>()])));
        }
        Err(e) => {
            send(Piece::Failed(e));
        }
    }
}

impl HostedChat {
    pub fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        let p = ctx.settings.provider().clone();
        let key = p.key(&ctx.settings);
        if let Some(s) = self.stream.as_mut() {
            s.pump();
            for piece in std::mem::take(&mut s.items) {
                if let Some(last) = self.turns.last_mut() {
                    match piece {
                        Piece::Text(x) => last.1.push_str(&x),
                        Piece::Failed(e) => last.1 = format!("⚠ {e}"),
                    }
                }
            }
            if !s.open {
                self.stream = None;
            } else {
                ui.state.animating = true;
            }
        }
        let body = header(ui, r, &tr("Chat"), &trf("{} runs on Hugging Face servers (hosted inference). It needs a token and may cost money on your Hugging Face account.", &[&p.model]));
        let (compose, log) = body.take_bottom(90.0);
        let mut y = log.y;
        for (role, text) in &self.turns {
            let who = if role == "user" { tr("You") } else { p.model.clone() };
            ui.label(ui.at(log, 0.0, log.w, y, 18.0), &who, 11.5, Font::Bold, t.muted);
            y += 20.0;
            y += ui.paragraph(ui.at(log, 0.0, log.w.min(820.0), y, 40.0), text, 13.5, Font::Regular, t.ink) + 14.0;
        }
        if key.is_empty() {
            ui.label(ui.at(compose, 0.0, compose.w, compose.y, 20.0), &tr("Add a Hugging Face token first (Open from Hugging Face… → Save token)."), 12.5, Font::Regular, t.critical);
        }
        let send_l = tr("Send");
        let sw = ui.button_width(&send_l);
        let enter = ui.text_field(id("hosted-input"), ui.at(compose, 0.0, compose.w - sw - 10.0, compose.y + 30.0, 34.0), &mut self.input, &tr("Message"));
        let go = ui.button_enabled(ui.at(compose, compose.w - sw, sw, compose.y + 30.0, 34.0), &send_l, ButtonKind::Primary, self.stream.is_none() && !key.is_empty());
        if (go || enter && self.stream.is_none() && !key.is_empty()) && !self.input.trim().is_empty() {
            self.turns.push(("user".into(), std::mem::take(&mut self.input)));
            let messages = self.turns.clone();
            self.turns.push(("assistant".into(), String::new()));
            let (base, model) = (p.base_url.clone(), p.model.clone());
            self.stream = Some(Stream::spawn(move |send, _| chat(&base, &key, &model, &messages, send)).named(&tr("Hosted chat")));
        }
    }
}
