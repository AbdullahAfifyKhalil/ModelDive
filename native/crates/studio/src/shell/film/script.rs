//! What the film says and when: ten chapters, one line of narration per beat, and the timing
//! worked out from how long each line takes to say.

use crate::lang::mark;

/// The chapters, as their dots are named.
pub const CHAPTERS: [&str; 10] = [
    mark("What is inside an AI?"),
    mark("A file full of numbers"),
    mark("How it finds the next word"),
    mark("Step inside"),
    mark("Not only text"),
    mark("Living equations"),
    mark("Make it your own"),
    mark("An assistant that helps"),
    mark("Start from zero"),
    mark("Free and open source"),
];

/// Each beat of the film: a line, and what is on screen while it is said.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Shot {
    Talk,
    Question,
    Unfold,
    Numbers,
    Tokens,
    Attention,
    NextWord,
    World,
    Headset,
    Kinds,
    Equation,
    Change,
    Break,
    Ask,
    Tools,
    Zero,
    Lessons,
    Open,
    Yours,
    Logo,
}

pub struct Line {
    pub shot: Shot,
    pub chapter: usize,
    pub text: &'static str,
    /// Seconds of picture before the line, after it, and the shortest the whole beat may be.
    pub lead: f32,
    pub tail: f32,
    pub min: f32,
}

const fn line(shot: Shot, chapter: usize, lead: f32, tail: f32, min: f32, text: &'static str) -> Line {
    Line { shot, chapter, text, lead, tail, min }
}

pub const LINES: [Line; 20] = [
    line(Shot::Talk, 0, 1.4, 0.3, 3.6, mark("People talk to AI every day.")),
    line(Shot::Question, 0, 0.4, 0.8, 3.6, mark("But what is really inside it?")),
    line(Shot::Unfold, 1, 0.6, 0.3, 4.2, mark("Open a model, and it unfolds, layer after layer.")),
    line(Shot::Numbers, 1, 0.3, 0.6, 4.4, mark("Every layer is made of numbers, learned from examples.")),
    line(Shot::Tokens, 2, 0.5, 0.3, 4.6, mark("Type a sentence. It is cut into small pieces, called tokens.")),
    line(Shot::Attention, 2, 0.3, 0.4, 4.6, mark("Each token looks back at the ones before it. This is attention.")),
    line(Shot::NextWord, 2, 0.3, 0.7, 5.8, mark("Then every possible next word gets a score, and one is chosen.")),
    line(Shot::World, 3, 0.5, 0.3, 4.4, mark("Walk through the same model in 3-D.")),
    line(Shot::Headset, 3, 0.3, 0.7, 4.6, mark("Or put on a headset, and stand inside it.")),
    line(Shot::Kinds, 4, 0.5, 0.6, 9.0, mark("Not only text. Pictures, sound, graphs, biology, and more than a thousand algorithms.")),
    line(Shot::Equation, 5, 0.6, 0.8, 7.4, mark("See the maths move. Real numbers go into the equation, and the answer comes out.")),
    line(Shot::Change, 6, 0.6, 0.7, 9.5, mark("Then change things. Compare two models, edit one, fine-tune it, make it smaller, and measure the result.")),
    line(Shot::Break, 6, 0.6, 0.7, 8.4, mark("Meet Mindbreaker. Take any model apart, move a piece, and see at once how its answers change.")),
    line(Shot::Ask, 7, 0.5, 0.2, 3.0, mark("Need a hand? Ask the assistant.")),
    line(Shot::Tools, 7, 0.2, 0.7, 5.2, mark("It can use the app for you, with your own AI tool or key.")),
    line(Shot::Zero, 8, 0.5, 0.2, 3.0, mark("New to all of this? Start from zero.")),
    line(Shot::Lessons, 8, 0.2, 0.7, 5.0, mark("Short lessons with moving pictures explain one small idea at a time.")),
    line(Shot::Open, 9, 0.5, 0.2, 3.2, mark("ModelDive is free and open source.")),
    line(Shot::Yours, 9, 0.2, 0.6, 5.4, mark("Models run on your own computer, and your work stays there unless you choose to send it.")),
    line(Shot::Logo, 9, 1.5, 3.2, 6.2, mark("Dive in.")),
];

/// The headline shown with a shot, if it has one.
pub fn headline(shot: Shot) -> Option<&'static str> {
    Some(match shot {
        Shot::Talk | Shot::Logo => return None,
        Shot::Question => mark("What is inside?"),
        Shot::Unfold | Shot::Numbers => mark("A file full of numbers"),
        Shot::Tokens => mark("Words become tokens"),
        Shot::Attention => mark("Attention"),
        Shot::NextWord => mark("The next word"),
        Shot::World => mark("Walk through it"),
        Shot::Headset => mark("Stand inside it"),
        Shot::Kinds => mark("Not only text"),
        Shot::Equation => mark("Living equations"),
        Shot::Change => mark("Make it your own"),
        Shot::Break => "Mindbreaker",
        Shot::Ask | Shot::Tools => mark("Ask, and it helps"),
        Shot::Zero | Shot::Lessons => mark("Start from zero"),
        Shot::Open | Shot::Yours => mark("Free and open source"),
    })
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Beat {
    pub start: f32,
    pub end: f32,
    /// When the voice begins, and for how long it speaks.
    pub say: f32,
    pub said: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    pub beats: Vec<Beat>,
    pub total: f32,
}

impl Plan {
    /// Lay the beats out one after another for lines that take `spoken` seconds each.
    pub fn new(spoken: &[f32]) -> Plan {
        let mut at = 0.0;
        let beats = LINES
            .iter()
            .enumerate()
            .map(|(i, l)| {
                let said = spoken.get(i).copied().unwrap_or(2.0).clamp(0.2, 30.0);
                let start = at;
                at += (l.lead + said + l.tail).max(l.min);
                Beat { start, end: at, say: start + l.lead, said }
            })
            .collect();
        Plan { beats, total: at }
    }

    /// For when there is no voice: the time it takes to read each line, in the shown language.
    pub fn silent() -> Plan {
        Plan::new(&LINES.iter().map(|l| said_silently(l, &crate::lang::tr(l.text))).collect::<Vec<_>>())
    }

    /// The beat playing at `t`.
    pub fn beat_at(&self, t: f32) -> usize {
        self.beats.iter().rposition(|b| t >= b.start).unwrap_or(0)
    }

    pub fn chapter_start(&self, chapter: usize) -> f32 {
        LINES.iter().position(|l| l.chapter == chapter).map_or(0.0, |i| self.beats[i].start)
    }

    pub fn chapter_end(&self, chapter: usize) -> f32 {
        LINES.iter().rposition(|l| l.chapter == chapter).map_or(self.total, |i| self.beats[i].end)
    }

    /// The same moment of the story in another plan (the voice arrived later).
    pub fn carry(&self, t: f32, to: &Plan) -> f32 {
        let i = self.beat_at(t);
        let (a, b) = (self.beats[i], to.beats[i]);
        let k = ((t - a.start) / (a.end - a.start)).clamp(0.0, 1.0);
        b.start + (b.end - b.start) * k
    }
}

impl Line {
    /// A list of six things, each with its own picture: said one by one, at even steps.
    pub fn is_list(&self) -> bool {
        matches!(self.shot, Shot::Kinds | Shot::Change)
    }
}
/// The shortest time for one thing of a list, so that its picture can be seen.
pub const LIST_STEP: f32 = 1.5;

/// The seconds between the things of a list that takes `said` seconds: the usual step while only
/// its last thing runs a little longer, else a sixth.
pub fn list_step(said: f32) -> f32 {
    if said < LIST_STEP * 6.0 + 1.0 { LIST_STEP } else { said / 6.0 }
}

/// How long a line gets when nobody says it.
pub fn said_silently(l: &Line, text: &str) -> f32 {
    let t = reading_time(text);
    if l.is_list() { t.max(LIST_STEP * 6.0) } else { t }
}

/// About how long a line takes to read or say: scripts without spaces carry more per letter.
pub fn reading_time(text: &str) -> f32 {
    let units: f32 = text
        .chars()
        .map(|c| match c as u32 {
            0x3040..=0x30FF => 1.9,
            0x3400..=0x9FFF | 0xAC00..=0xD7AF => 2.9,
            0x0E00..=0x0E7F | 0x0900..=0x09FF => 0.95,
            _ => 1.0,
        })
        .sum();
    (0.5 + units / 14.5).clamp(1.0, 14.0)
}

/// The six parts of a list, cut at commas and full stops. None when the line has another number.
pub fn six(text: &str) -> Option<Vec<String>> {
    let mut out = vec![String::new()];
    let mut open = false;
    for c in text.chars() {
        if matches!(c, ',' | '.' | '\u{60c}' | '\u{6d4}' | '\u{3001}' | '\u{ff0c}' | '\u{3002}' | ';' | '\u{61b}' | ':' | '?' | '\u{ff1f}' | '!' | '\u{964}') {
            open = true;
        } else if open && !c.is_whitespace() {
            open = false;
            out.push(String::new());
        }
        if let Some(last) = out.last_mut() {
            last.push(c);
        }
    }
    (out.len() == 6).then(|| out.into_iter().map(|p| p.trim().to_string()).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_film_is_the_right_length_and_in_order() {
        let p = Plan::silent();
        assert!((75.0..=118.0).contains(&p.total), "{} s", p.total);
        assert_eq!(p.beats.len(), LINES.len());
        for w in p.beats.windows(2) {
            assert_eq!(w[0].end, w[1].start);
        }
        for (b, l) in p.beats.iter().zip(&LINES) {
            assert!(b.say + b.said <= b.end + 1e-3, "{}", l.text);
        }
        assert!(LINES.windows(2).all(|w| w[1].chapter == w[0].chapter || w[1].chapter == w[0].chapter + 1));
        assert_eq!(LINES[LINES.len() - 1].chapter + 1, CHAPTERS.len());
    }

    #[test]
    fn a_later_voice_keeps_the_moment() {
        let a = Plan::silent();
        let b = Plan::new(&[3.0; 20]);
        for i in 0..40 {
            let t = a.total * i as f32 / 40.0;
            assert_eq!(a.beat_at(t), b.beat_at(a.carry(t, &b) + 1e-3));
        }
    }

    #[test]
    fn lists_are_cut_at_their_commas() {
        for l in LINES.iter().filter(|l| l.is_list()) {
            assert_eq!(six(l.text).unwrap().join(" "), l.text);
        }
        assert!(six("one, two").is_none());
    }
}
