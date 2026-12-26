//! Start here in the headset: the list of lessons, and any moment of one as a picture. The
//! lesson itself is drawn by the app's own player, so both show the same thing; the hand on the
//! picture (a slider to pull, an answer to pick) works through the same drawing.

use std::sync::Mutex;

use modeldive_core::{obj, Json};
use modeldive_ui::{Canvas, Text, Theme, UiState};

use crate::lang::tr_dyn;
use crate::views::course::lessons::{CHAPTERS, LEVELS};
use crate::views::course::player::{draw_still, Player, Step, Still};
use crate::views::course::{all, find, world_of};

/// The picture's size in points, and how many pixels a point has.
const SIZE: (f32, f32) = (820.0, 500.0);
const SCALE: f32 = 1.2;

/// The course as the headset lists it: chapters, lessons with their steps, and the ideas each
/// view rests on. Words in the app's language.
pub fn list() -> Json {
    let lessons: Vec<Json> = all()
        .map(|l| {
            let p = Player::new(l, None, false);
            // The last step opens a view of the window; the page has its own ways to go.
            let steps: Vec<Json> = p.steps().into_iter().filter(|s| *s != Step::See).map(|s| {
                let kind = match s { Step::Scene(_) => "scene", Step::Try => "try", Step::Quiz => "quiz", _ => "work" };
                obj! { "kind" => kind, "name" => p.step_name(s), "say" => p.words(s), "secs" => p.seconds(s) as f64 }
            }).collect();
            let mut o = obj! { "id" => l.id, "chapter" => l.chapter, "title" => tr_dyn(l.title), "steps" => Json::Array(steps) };
            // The room of the headset where it can be tried, and what to run there.
            if let Some((world, run)) = world_of(l) {
                o.insert("world", world);
                if let Some(r) = run {
                    o.insert("run", r);
                }
            }
            o
        })
        .collect();
    let mut why = Json::object();
    for (view, ids) in crate::components::why::BEHIND {
        why.insert(*view, Json::Array(ids.iter().map(|i| Json::from(*i)).collect()));
    }
    let levels = LEVELS.iter().map(|l| obj! { "name" => tr_dyn(l.0), "chapters" => Json::Array(l.1.iter().map(|c| Json::from(*c)).collect()) }).collect();
    obj! { "levels" => Json::Array(levels), "chapters" => Json::Array(CHAPTERS.iter().map(|c| Json::from(tr_dyn(c))).collect()), "lessons" => Json::Array(lessons), "why" => why }
}

/// Text already shaped, and for each headset what its hand holds, kept from one picture to the
/// next (two people in two lessons do not touch each other's sliders).
struct Desk {
    text: Text,
    hands: Vec<(String, UiState, bool)>,
}
static DESK: Mutex<Option<Desk>> = Mutex::new(None);
const HANDS: usize = 8;

/// What the page asks for: a lesson, a step of it, the second, the hand's values, the answer
/// picked and the beam (0–1 across and down the picture, and whether the trigger is held).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Want {
    pub lesson: String,
    pub step: usize,
    pub t: f32,
    pub hand: Option<[f32; 4]>,
    pub answer: Option<usize>,
    pub at: Option<(f32, f32)>,
    pub down: bool,
}

impl Want {
    /// From the address's parameters; anything unreadable is left out.
    pub fn read(param: impl Fn(&str) -> Option<String>) -> Want {
        let num = |k: &str| param(k).and_then(|v| v.parse::<f32>().ok()).filter(|v| v.is_finite());
        let hand: Vec<f32> = param("hand").map(|h| h.split(',').filter_map(|v| v.parse::<f32>().ok()).filter(|v| v.is_finite()).collect()).unwrap_or_default();
        Want {
            lesson: param("id").unwrap_or_default(),
            step: param("step").and_then(|v| v.parse().ok()).unwrap_or(0),
            t: num("t").unwrap_or(0.0).clamp(0.0, 3600.0),
            hand: hand.try_into().ok(),
            answer: param("answer").and_then(|v| v.parse().ok()).filter(|a| *a < 3),
            at: num("x").zip(num("y")),
            down: param("down").as_deref() == Some("1"),
        }
    }
}

/// The picture (PNG), and the hand's values and the answer after it. None: no such lesson.
pub fn picture(who: &str, w: &Want) -> Option<(Vec<u8>, [f32; 4], Option<usize>)> {
    let lesson = find(&w.lesson)?;
    let mut canvas = Canvas::new((SIZE.0 * SCALE) as usize, (SIZE.1 * SCALE) as usize, SCALE);
    let mut still = Still { step: w.step, t: w.t, hand: w.hand.unwrap_or(lesson.hand), answer: w.answer, input: Default::default() };
    {
        let mut desk = DESK.lock().unwrap_or_else(|e| e.into_inner());
        let Desk { text, hands } = desk.get_or_insert_with(|| Desk { text: Text::new(), hands: Vec::new() });
        // Last used, last in the list; the one not seen for longest makes room.
        let mine = match hands.iter().position(|h| h.0 == who) {
            Some(i) => hands.remove(i),
            None => (who.to_string(), UiState::default(), false),
        };
        if hands.len() >= HANDS {
            hands.remove(0);
        }
        hands.push(mine);
        let (_, state, was) = hands.last_mut()?;
        still.input.mouse = w.at.map_or((-100.0, -100.0), |(x, y)| (x * SIZE.0, y * SIZE.1));
        still.input.down = w.down;
        still.input.pressed = w.down && !*was;
        still.input.released = !w.down && *was;
        *was = w.down;
        state.rtl = crate::lang::rtl();
        text.next_frame();
        draw_still(&mut canvas, text, state, &Theme::dark(), lesson, None, &mut still);
    }
    Some((modeldive_ui::png::encode(&canvas.px, canvas.w, canvas.h), still.hand, still.answer))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_list_and_a_picture_agree() {
        let l = list();
        let lessons = l.get("lessons").and_then(Json::as_array).unwrap();
        assert_eq!(lessons.len(), all().count());
        assert!(lessons.iter().all(|x| x.get("steps").and_then(Json::as_array).is_some_and(|s| s.len() >= 3)));
        let w = Want { lesson: "descent".into(), t: 4.0, ..Default::default() };
        let (png, _, _) = picture("a", &w).unwrap();
        assert!(png.starts_with(&[0x89, b'P', b'N', b'G']) && png.len() > 4000, "{} bytes", png.len());
        assert!(picture("a", &Want { lesson: "nothing".into(), ..w }).is_none());
    }

    #[test]
    fn a_question_is_answered_with_the_beam() {
        // Pressing down the middle of the picture meets the three answers one after the other.
        let l = all().find(|l| l.quiz.is_some()).unwrap();
        let step = Player::new(l, None, false).steps().iter().position(|s| *s == Step::Quiz).unwrap();
        let mut picked = std::collections::BTreeSet::new();
        for k in 0..40 {
            let at = Some((0.5, k as f32 / 40.0));
            let w = Want { lesson: l.id.into(), step, at, ..Default::default() };
            // Up first, while someone else keeps their button down.
            picture("b", &Want { down: true, ..w.clone() });
            picture("a", &w);
            picked.extend(picture("a", &Want { down: true, ..w }).unwrap().2);
        }
        assert_eq!(picked.len(), 3, "{picked:?}");
    }

    #[test]
    fn what_the_page_sends_is_read_carefully() {
        let q = |s: &'static str| move |k: &str| s.split('&').find_map(|p| p.strip_prefix(&format!("{k}="))).map(String::from);
        assert_eq!(Want::read(q("id=a&step=2&t=1.5&hand=1,2,3,4&answer=1&x=0.5&y=0.25&down=1")), Want { lesson: "a".into(), step: 2, t: 1.5, hand: Some([1.0, 2.0, 3.0, 4.0]), answer: Some(1), at: Some((0.5, 0.25)), down: true });
        assert_eq!(Want::read(q("id=a&t=NaN&hand=1,2&answer=9&x=inf&y=0")), Want { lesson: "a".into(), ..Default::default() });
    }
}
