//! One token position shared by every view that reads a prompt (Live, Attention, Logit lens,
//! Attribution, Patching, Tokenizer). Positions count the start token when the model adds one, as
//! the probes do. `token_row` shows the chosen token and takes it to the other views.

use modeldive_ui::canvas::Rect;
use modeldive_ui::{Font, Ui};

use crate::components::{open_in_menu, open_in_width, OpenIn};
use crate::lang::{mark, tr, trf};
use crate::workspace::Target;
use crate::Ctx;

/// The views a token position can be taken to.
pub const TOKEN_VIEWS: [&str; 6] = [mark("Live"), mark("Attention"), mark("Logit lens"), mark("Attribution"), mark("Patching"), mark("Tokenizer")];

/// Hand-offs of `token` in `prompt` to every token view except `here`.
pub fn token_choices(prompt: &str, token: usize, here: &str) -> Vec<OpenIn> {
    let target = Target::new().token(token).prompt(prompt);
    TOKEN_VIEWS.iter().filter(|v| **v != here).map(|v| (*v, target.clone())).collect()
}

/// The shared token, if it is a position of `tokens`.
pub fn chosen(ctx: &Ctx, count: usize) -> Option<usize> {
    ctx.ws.token.filter(|&t| t < count)
}

/// A row: the chosen token (or how to choose one) and "Open in…" for it.
pub fn token_row(ui: &mut Ui, ctx: &mut Ctx, r: Rect, tokens: &[String], prompt: &str, here: &'static str) {
    let t = ui.theme.clone();
    let Some(k) = chosen(ctx, tokens.len()) else {
        ui.label(r, &tr("Click a token to choose it; it stays chosen in every view."), 12.0, Font::Regular, t.muted);
        return;
    };
    let ow = open_in_width(ui);
    let (button, text) = ui.trail(r, ow);
    let pw = crate::components::ask::width(ui);
    let (ask, text) = ui.trail(text, pw + 6.0);
    let data = format!("token position {k} of {}: {:?}\nthe text it was cut from: {prompt}\nall tokens: {:?}", tokens.len(), plain(&tokens[k]), tokens.iter().take(200).map(|s| plain(s)).collect::<Vec<_>>());
    crate::components::ask::pill(ui, Rect::new(ask.x, ask.y + (ask.h - 22.0) / 2.0, pw, 22.0), &tr("Explain this token: why was the text cut here, and what does the model do with it?"), &trf("token {}", &[&k]), &data);
    ui.label(text, &trf("Token {}: “{}”", &[&k, &plain(&tokens[k])]), 12.5, Font::Medium, t.ink);
    open_in_menu(ui, ctx, Rect::new(button.x, button.y + (button.h - 22.0) / 2.0, ow, 22.0), None, modeldive_ui::id(&format!("token-open-in:{here}")), &token_choices(prompt, k, here));
}

// ---------------------------------------------------------------------------------------------
// Image tokens (vision-language models): a token text starting with IMAGE_MARK names a small
// picture crop registered here, drawn in place of the `<image>` placeholder.

/// The first character of an image token's text; the rest is its key.
pub const IMAGE_MARK: char = '\u{1}';

type Thumbs = std::collections::HashMap<String, (usize, usize, Vec<u32>)>;

fn thumbs() -> &'static std::sync::Mutex<Thumbs> {
    static T: std::sync::OnceLock<std::sync::Mutex<Thumbs>> = std::sync::OnceLock::new();
    T.get_or_init(Default::default)
}

/// Register a crop for an image token; returns the token text that shows it.
pub fn image_token(key: &str, w: usize, h: usize, px: Vec<u32>) -> String {
    if let Ok(mut t) = thumbs().lock() {
        if t.len() > 4096 {
            t.clear();
        }
        t.insert(key.to_string(), (w, h, px));
    }
    format!("{IMAGE_MARK}{key}")
}

/// A token's text for tooltips and the assistant (image tokens as `<image>`).
pub fn plain(tk: &str) -> &str {
    if tk.starts_with(IMAGE_MARK) { "<image>" } else { tk }
}

/// A token as it is written in a sentence or on a chart: a space on its own needs a mark, or
/// nothing at all would be seen.
pub fn shown(tk: &str) -> &str {
    if tk.is_empty() || tk.chars().any(|c| !c.is_whitespace()) { tk } else { "␣" }
}

/// Draw a token label (centred, or against the trailing edge): image tokens as their crop.
pub fn label(ui: &mut Ui, r: Rect, tk: &str, size: f32, font: Font, color: modeldive_ui::Color, trailing: bool) {
    if let Some(key) = tk.strip_prefix(IMAGE_MARK) {
        let got = thumbs().lock().ok().and_then(|t| t.get(key).cloned());
        if let Some((w, h, px)) = got {
            let side = (r.h - 2.0).max(4.0);
            let s = side / w.max(h) as f32;
            let (dw, dh) = (w as f32 * s, h as f32 * s);
            let x = if trailing { r.right() - dw - 2.0 } else { r.x + (r.w - dw) / 2.0 };
            ui.canvas.draw_image(&px, w, h, Rect::new(x, r.y + (r.h - dh) / 2.0, dw, dh), false);
            return;
        }
        return ui.label_center(r, "▣", size, font, color);
    }
    let tk = shown(tk);
    if trailing {
        ui.label_right(r, tk, size, font, color);
    } else {
        ui.label_center(r, tk, size, font, color);
    }
}
