//! Agents that read your documents and use tools, and models that hear and speak. Lessons and
//! their pictures side by side.

use super::lessons::{l, Lesson};
use super::practice::{choice, drill, exact, n, Drill};
use super::stage::*;
use crate::lang::{mark, tr, trf};
use crate::util::thousands;
use std::f32::consts::TAU;

/// What the Algorithms view shows for a lesson that ends there.
pub const RUNS: &[(&str, &str)] = &[("sound-slices", "mel-filterbank"), ("word-errors", "levenshtein"), ("voices", "cosine-tfidf")];

pub const LESSONS: &[Lesson] = &[
    // ---- 25 agents and your documents ----
    l("chunks", 25, mark("Cut the book into pieces"),
        &[mark("To search a long document, you first cut it into pieces. Then each piece can be found by itself."), mark("But a cut can fall in the middle of the answer. Then no piece holds all of it."), mark("So the pieces overlap a little. What is cut in one piece is whole in the next one.")],
        chunks, mark("Change the size of the pieces and how much they overlap. Does one piece hold the whole answer?"), [30.0, 0.0, 0.0, 0.0],
        mark("Why not simply make every piece very big?"),
        [(mark("Big pieces cannot be stored"), mark("Storing them is easy. Finding the right words in them is not.")), (mark("The answer drowns in other text"), mark("Yes. A big piece is about many things, so it fits no question well.")), (mark("Then the pieces cannot overlap"), mark("Pieces of any size can overlap."))], 1, "Embeddings", true),
    l("vector-search", 25, mark("Search by meaning"),
        &[mark("Every piece of text gets a place on a map of meaning. Texts about the same thing point the same way."), mark("Your question gets a place on the same map. The pieces that lie nearest are found."), mark("No word has to be the same. The question about a black screen finds the page about the display.")],
        vector_search, mark("Choose a question and see which pages point the same way."), [0.0, 0.0, 0.0, 0.0],
        mark("You ask about a \"car\". The page only says \"vehicle\". Will search by meaning find it?"),
        [(mark("Yes, their places are close"), mark("Right. The two words are used in the same way.")), (mark("No, the word is missing"), mark("That is a problem for a search by exact words.")), (mark("Only if you train the model again"), mark("The map already knows both words."))], 0, "Embeddings", true),
    l("hybrid", 25, mark("Two ways of searching"),
        &[mark("Search by meaning is weak with names and numbers. Part X-204 and part X-205 lie almost on the same place."), mark("A search for exact words finds X-204 at once. But it misses a page that says it in other words."), mark("So run both and join the two lists. A page that stands high in both comes out on top.")],
        hybrid, mark("Choose a question. Then decide how much each of the two lists counts."), [0.0, 0.5, 0.0, 0.0],
        mark("You look for the invoice with the number 88-1207. Which search helps most?"),
        [(mark("The search by meaning"), mark("To it, all long numbers look much the same.")), (mark("Neither of them"), mark("The number is written on the page, so it can be found.")), (mark("The search for exact words"), mark("Yes. The number must match sign by sign."))], 2, "Embeddings", true),
    l("rerank", 25, mark("Look again, more closely"),
        &[mark("The first search is fast but rough. It compares places on the map and brings back many pages at once."), mark("A second model reads the question together with each page. That is slow, but it judges much better."), mark("So it reads only the pages that were brought, and puts the best on top. Only those few go to the language model.")],
        rerank, mark("Choose how many pages are brought, and how many are kept."), [50.0, 5.0, 0.0, 0.0],
        mark("The right page was not among the fifty that were brought. Can the second look save it?"),
        [(mark("Yes, it judges better"), mark("It can only judge pages that it gets to read.")), (mark("No, it never sees that page"), mark("Right. Then the first search must bring more, or search better.")), (mark("Yes, if it gets more time"), mark("More time does not bring a page that is missing."))], 1, "Compare", true),
    l("rag-test", 25, mark("Did it find it, did it use it?"),
        &[mark("When an answer from your documents is wrong, there are two possible faults. Perhaps the right page was never found."), mark("Or the page was found, but the answer says something else. Then the answer is not faithful to the page."), mark("So measure both by themselves. A bad search and a careless answer need different cures.")],
        rag_test, mark("Bring more pages, and make the answers more faithful. Where is the weak spot?"), [3.0, 0.7, 0.0, 0.0],
        mark("The right page is found for 95 of 100 questions, but only 60 answers are right. What do you work on?"),
        [(mark("How the model uses the page"), mark("Yes. The page is there, the answer does not follow it.")), (mark("The search"), mark("It already finds nearly every page.")), (mark("The number of documents"), mark("More documents do not make the answers more faithful."))], 0, "Eval", true),
    l("tool-call", 25, mark("How a model calls a tool"),
        &[mark("A model cannot press a button. It writes a small form: the name of the tool, and what goes into its fields."), mark("Your program reads the form, checks it and runs the tool. The model itself runs nothing."), mark("The result is written into the text. The model reads it and answers in a sentence.")],
        tool_call, mark("Choose a question and a number. Then let the model make a mistake in the form."), [0.0, 17.0, 0.0, 0.0],
        mark("Who runs the tool?"),
        [(mark("The model"), mark("It only writes text. A form is text too.")), (mark("The person who asks"), mark("You may be asked for a yes, but you do not run it yourself.")), (mark("The program around the model"), mark("Yes. That is why it can check the form first."))], 2, "Agent lab", false),
    l("planning", 25, mark("One step at a time"),
        &[mark("For a long job an agent makes a plan. It does one step, looks at the result, corrects it, and goes on."), mark("Small slips add up. If each step is right 95 times in 100, twenty steps all go right only 36 times in 100."), mark("So check after each step. A slip found at once costs one step. A slip found at the end can cost the whole job.")],
        planning, mark("Make the job longer, and choose how many slips the checks find."), [20.0, 0.5, 0.0, 0.0],
        mark("An agent makes few mistakes, but long jobs still fail. What helps most?"),
        [(mark("A longer plan"), mark("More steps mean more places to slip.")), (mark("A check after each step"), mark("Yes. Slips are put right before they are carried along.")), (mark("A faster model"), mark("It would only fail sooner."))], 1, "Agent lab", false),
    l("agent-memory", 25, mark("What the agent remembers"),
        &[mark("An agent sees only what lies on its desk: the text it gets with each step. When the desk is full, old pages fall off."), mark("A summary makes room. But it is shorter, so details get lost."), mark("A good agent also writes notes into a file. The desk stays free, and it looks a note up when it needs it.")],
        memory, mark("Make the job longer, and choose how many notes are written for each page."), [14.0, 1.0, 0.0, 0.0],
        mark("A detail was left out of the summary, and the page is gone. What can the agent do?"),
        [(mark("Look it up, if it wrote a note"), mark("Yes. That is what the notes are for.")), (mark("Remember it with more thinking"), mark("What is not in its text, it cannot see.")), (mark("Read the summary again"), mark("The detail is not in there."))], 0, "Agent lab", false),
    l("limits", 25, mark("Keys the agent does not get"),
        &[mark("A page can hide an order, and a model can fall for it. Plan for the day when that happens."), mark("Give the agent only the keys that its job needs. A door without a key stays shut, whatever the page says."), mark("Set a limit on its steps. And let it ask a person before anything that cannot be undone.")],
        limits, mark("The job is to sum up your mails. Which keys does the agent really need?"), [1.0, 1.0, 1.0, 0.0],
        mark("An agent sorts your photos into albums. Which right should it not get?"),
        [(mark("To see the photos"), mark("Without it, it cannot sort them.")), (mark("To make a new album"), mark("That is part of its job, and easy to undo.")), (mark("To delete photos for good"), mark("Right. The job does not need it, and it cannot be undone."))], 2, "Red-team bench", true),
    // ---- 26 speech and sound ----
    l("sound-slices", 26, mark("Sound in slices"),
        &[mark("Speech changes all the time. So the sound is cut into short slices, often 25 thousandths of a second long, that overlap."), mark("For each slice the computer works out how strong the low and the high tones are. One slice becomes one column of the sound picture."), mark("Our ears hear small steps between low tones, but not between high ones. So there are many narrow bands below and few wide ones above.")],
        sound_slices, mark("Change how long a slice is, and how far it is to the next one."), [25.0, 10.0, 0.0, 0.0],
        mark("The slices are made much longer. What gets worse?"),
        [(mark("You see less well when something happens"), mark("Yes. All that happens in one slice melts into one column.")), (mark("The tones can no longer be told apart"), mark("The opposite: a long slice tells tones apart better.")), (mark("The sound gets louder"), mark("Cutting does not change how loud it is."))], 0, "Algorithms", false),
    l("speech-to-text", 26, mark("From sound to letters"),
        &[mark("One common way: the model looks at slice after slice and guesses a letter for each. A long sound gives the same letter many times."), mark("When it hears no new letter, it writes a blank. Two equal letters need a blank between them, or they become one."), mark("Now clean up. First join what repeats, then take out the blanks. What is left is the word.")],
        speech_to_text, mark("Choose what the model guessed, and read it slice by slice."), [0.0, 12.0, 0.0, 0.0],
        mark("The guesses are: b, o, o, blank, o, k. Which word is it?"),
        [(mark("bok"), mark("The blank keeps the two groups of o apart.")), (mark("book"), mark("Yes. The first two o join, the o after the blank is a new one.")), (mark("boook"), mark("The two o side by side are joined into one."))], 1, "Model zoo", false),
    l("word-errors", 26, mark("How many words are wrong?"),
        &[mark("Put what was said above what was written. A word can be swapped, missing, or added."), mark("Count all three and divide by the number of words that were said. This is the word error rate."), mark("It counts every word the same. But one lost word can turn the meaning around.")],
        word_errors, mark("Choose what the model wrote and count the mistakes."), [1.0, 0.0, 0.0, 0.0],
        mark("10 words were said. One was swapped and one is missing. What is the word error rate?"),
        [(mark("10%"), mark("The missing word counts too.")), (mark("80%"), mark("That is the share of words that were right.")), (mark("20%"), mark("Yes: 2 mistakes for 10 words."))], 2, "Algorithms", false),
    l("text-to-speech", 26, mark("From letters to a voice"),
        &[mark("First the text becomes sounds. The same letter can sound different in another word, so the model must know the word."), mark("Then it decides how long each sound lasts and how high the voice goes. This is the melody of speech."), mark("At last all of this becomes a wave, and the loudspeaker can play it.")],
        text_to_speech, mark("Change how fast and how high the voice speaks."), [1.0, 120.0, 0.0, 0.0],
        mark("A voice says every word right, but it sounds like a robot. What is missing?"),
        [(mark("The melody and the timing"), mark("Yes. Equal length and equal height sound lifeless.")), (mark("More letters"), mark("All the words are already there.")), (mark("A louder voice"), mark("A loud robot is still a robot."))], 0, "Model zoo", false),
    l("voices", 26, mark("Whose voice?"),
        &[mark("A model can turn a few seconds of speech into a place on a map. The same person lands close by every time."), mark("Now measure the distance to a known voice. Closer than the limit means: the same person."), mark("With such a place, a machine can also speak in that voice. So never copy a voice without asking its owner.")],
        voices, mark("Drag the new voice and set the limit. Who is let in?"), [250.0, 120.0, 60.0, 0.0],
        mark("You set the limit very wide. What happens?"),
        [(mark("Even the owner is turned away"), mark("That happens when the limit is too tight.")), (mark("Strangers are taken for the owner"), mark("Yes. Far away now counts as the same person.")), (mark("The voices move closer together"), mark("The places stay. Only the limit moves."))], 1, "Algorithms", false),
];

// ---- helpers ----

/// The middle of place `i` of `n` between `a` and `b`, in the reading direction.
fn along(s: &Stage, i: usize, n: usize, a: f32, b: f32) -> f32 {
    let u = (i as f32 + 0.5) / n as f32;
    lerp(a, b, if s.ui.state.rtl { 1.0 - u } else { u })
}
/// Which of `n` turns of `sec` seconds it is, stopping at the last.
fn stepped(s: &Stage, sec: f32, n: usize) -> usize {
    ((s.t / sec) as usize).min(n.saturating_sub(1))
}
/// A magnifying glass.
fn lens(s: &mut Stage, x: f32, y: f32, r: f32, a: f32) {
    s.dot(x, y, r, dim(GOLD, 0.10 * a));
    s.ring(x, y, r, 3.0, dim(GOLD, a));
    let q = r * 0.74;
    s.line((x + q, y + q), (x + q + r * 0.7, y + q + r * 0.7), 4.5, dim(GOLD, a));
}
/// The model: a card with a small network in it.
fn model(s: &mut Stage, x: f32, y: f32, w: f32, h: f32, a: f32) {
    s.card(x, y, w, h, ORANGE, a);
    if a > 0.3 {
        let t = s.turn(1.8);
        s.net(x + 18.0, y + 10.0, w - 36.0, h - 20.0, &[3, 4, 2], t);
    }
}
/// A key: ring, shaft and teeth, `w` wide.
fn key(s: &mut Stage, x: f32, y: f32, w: f32, col: u32, a: f32) {
    let k = w / 40.0;
    s.ring(x + 8.0 * k, y, 7.0 * k, 3.2 * k, dim(col, a));
    s.line((x + 15.0 * k, y), (x + 39.0 * k, y), 3.4 * k, dim(col, a));
    s.line((x + 30.0 * k, y), (x + 30.0 * k, y + 7.0 * k), 3.2 * k, dim(col, a));
    s.line((x + 37.0 * k, y), (x + 37.0 * k, y + 8.0 * k), 3.2 * k, dim(col, a));
}
/// A door in its frame, open by `k` (0 shut, 1 open), with a keyhole.
fn door(s: &mut Stage, x: f32, y: f32, w: f32, h: f32, col: u32, k: f32) {
    s.fill(x, y, w, h, 4.0, white(0.05 + 0.12 * k));
    s.frame(x, y, w, h, 4.0, dim(col, 0.9));
    let dw = w * (1.0 - 0.72 * k);
    s.fill(x + 3.0, y + 3.0, dw - 6.0, h - 6.0, 3.0, c(col).mix(c(PANEL), 0.55));
    s.dot(x + dw - 10.0, y + h * 0.54, 3.0, c(INK));
}

// ---- 25 agents and your documents ----

/// The text of the pictures: this many words, and the answer is in these.
const WORDS: usize = 120;
const HIT: (usize, usize) = (52, 67);

/// First words of pieces of `size` words that share `over` words with the next one.
fn cuts(size: usize, over: usize) -> Vec<usize> {
    let step = (size - over).max(1);
    let mut v = vec![0];
    while v[v.len() - 1] + size < WORDS {
        v.push(v[v.len() - 1] + step);
    }
    v
}
/// Words `from..to` as small bars; the ones of the answer are gold.
fn word_bars(s: &mut Stage, x: f32, y: f32, step: f32, from: usize, to: usize, a: f32) {
    for i in from..to.min(WORDS) {
        let h = 9.0 + 11.0 * hash01(i as u32, 77);
        let gold = (HIT.0..HIT.1).contains(&i);
        s.fill(x + (i - from) as f32 * step, y - h / 2.0, step * 0.62, h, 1.2, if gold { dim(GOLD, a) } else { dim(BLUE, 0.6 * a) });
    }
}

fn chunks(s: &mut Stage) {
    if s.n == 0 && !s.hands {
        // One page, cut across, and its four pieces moving apart.
        let go = s.on(2.0, 1.4);
        s.frame(48.0, 20.0, 176.0, 260.0, 9.0, dim(BLUE, 0.55));
        for p in 0..4 {
            let y0 = 30.0 + p as f32 * 62.0;
            for i in 0..5 {
                s.fill(62.0, y0 + 6.0 + i as f32 * 11.0, 148.0 * (0.6 + 0.4 * hash01(p * 5 + i, 9)), 5.0, 2.0, dim(BLUE, 0.7 - 0.45 * go));
            }
            if p > 0 {
                let k = s.on(0.6 + 0.35 * p as f32, 0.4);
                s.dashed((40.0, y0 - 1.0), (lerp(40.0, 232.0, k), y0 - 1.0), dim(PINK, k));
            }
            let e = s.on(2.0 + 0.25 * p as f32, 1.0);
            let (tx, ty) = (340.0 + (p % 2) as f32 * 142.0, 48.0 + (p / 2) as f32 * 112.0);
            let (x, y) = (lerp(48.0, tx, e), lerp(y0, ty, e));
            if e > 0.01 {
                s.card(x, y, lerp(176.0, 126.0, e), lerp(60.0, 84.0, e), [TEAL, ORANGE, PURPLE, BLUE][p as usize], e);
                for i in 0..5 {
                    s.fill(x + 12.0, y + 14.0 + i as f32 * 12.0, 100.0 * (0.6 + 0.4 * hash01(p * 5 + i, 9)), 5.0, 2.0, dim([TEAL, ORANGE, PURPLE, BLUE][p as usize], 0.8 * e));
                }
            }
        }
        let k = s.on(4.2, 0.8);
        lens(s, 560.0, lerp(270.0, 200.0, k), 24.0, k);
        return;
    }
    let (size, over) = if s.hands {
        let size = s.slider(0, 2, &tr("Words in a piece"), &n0(s.v[0]), 10.0, 60.0).round() as usize;
        let part = s.slider(1, 2, &tr("Overlap"), &pct(s.v[1]), 0.0, 0.5);
        (size, (size as f32 * part) as usize)
    } else if s.n == 1 { (30, 0) } else { (30, 15) };
    let (x0, step) = (32.0, 576.0 / WORDS as f32);
    s.txt(130.0, 28.0, 196.0, &tr("the whole text"), 14.0, c(BLUE));
    s.txt(32.0 + 59.5 * step, 28.0, 170.0, &tr("the answer"), 14.0, c(GOLD));
    word_bars(s, x0, 58.0, step, 0, WORDS, 1.0);
    let v = cuts(size, over);
    let whole = v.iter().position(|a| *a <= HIT.0 && a + size >= HIT.1);
    for (i, a) in v.iter().enumerate() {
        let b = (a + size).min(WORDS);
        let on = s.on(0.4 + 0.22 * i as f32, 0.5);
        let part = *a < HIT.1 && b > HIT.0;
        let full = *a <= HIT.0 && b >= HIT.1;
        let col = if full { TEAL } else if part && whole.is_none() { PINK } else { BLUE };
        let y = 108.0 + (i % 2) as f32 * 64.0 + 14.0 * (1.0 - on);
        let (px, pw) = (x0 + *a as f32 * step - 1.0, (b - a) as f32 * step - 1.0);
        s.card(px, y, pw, 48.0, col, on * if part { 1.0 } else { 0.6 });
        word_bars(s, x0 + *a as f32 * step + 1.0, y + 24.0, step * (pw - 4.0) / pw, *a, b, on * if part { 1.0 } else { 0.45 });
    }
    let k = s.on(2.4, 0.6);
    let stored: usize = v.iter().map(|a| (a + size).min(WORDS) - a).sum();
    let mid = 254.0;
    if s.hands {
        s.txt(170.0, mid, 280.0, &trf("{} pieces, {} words to store", &[&v.len(), &stored]), 15.0, c(INK));
        if let Some(i) = whole {
            let len = (v[i] + size).min(WORDS) - v[i];
            s.txt(480.0, mid, 290.0, &trf("{} of the words found are the answer", &[&pct((HIT.1 - HIT.0) as f32 / len as f32)]), 15.0, c(GOLD));
        } else {
            s.txt(480.0, mid, 290.0, &tr("the answer is cut"), 15.0, c(PINK));
        }
    } else {
        s.tick(196.0, mid, whole.is_some(), k);
        s.txt(330.0, mid, 230.0, &if whole.is_some() { tr("one piece holds it all") } else { tr("the answer is cut") }, 16.0, dim(if whole.is_some() { TEAL } else { PINK }, k));
    }
    s.result = match whole {
        Some(i) => trf("Piece {} holds the whole answer", &[&(i + 1)]),
        None => tr("No piece holds the whole answer"),
    };
}

/// Pages and the way they point on the map, in degrees.
const PAGES: [(&str, f32); 5] = [(mark("Repair the display"), 62.0), (mark("Reset the password"), 124.0), (mark("Opening hours"), 205.0), (mark("Pay the bill"), 284.0), (mark("Send a parcel back"), 334.0)];
/// Questions, the way they point and nothing in common with the words of the page.
const ASKED: [(&str, f32); 3] = [(mark("My screen stays black"), 49.0), (mark("I cannot log in"), 133.0), (mark("I want my money again"), 321.0)];

/// How well two directions fit: the cosine of the angle between them.
fn fits(a: f32, b: f32) -> f32 {
    (a - b).to_radians().cos()
}
fn rim(x: f32, y: f32, r: f32, deg: f32) -> (f32, f32) {
    (x + r * deg.to_radians().cos(), y - r * deg.to_radians().sin())
}
fn round_map(s: &mut Stage, x: f32, y: f32, r: f32) {
    s.dot(x, y, r, white(0.03));
    s.ring(x, y, r, 1.4, white(0.25));
    s.ring(x, y, r * 0.5, 1.0, white(0.08));
    s.line((x - r, y), (x + r, y), 1.0, white(0.08));
    s.line((x, y - r), (x, y + r), 1.0, white(0.08));
    s.dot(x, y, 3.0, white(0.5));
}

fn vector_search(s: &mut Stage) {
    let q = if s.hands { s.pick(0, 1, &tr("Question"), &n0(s.v[0] + 1.0), 2) } else { 0 };
    let (ask, way) = ASKED[q];
    let fit: Vec<f32> = PAGES.iter().map(|p| fits(p.1, way)).collect();
    let best = (0..5).max_by(|a, b| fit[*a].total_cmp(&fit[*b])).unwrap_or(0);
    s.result = trf("Nearest page: {}, fit {}", &[&tr(PAGES[best].0), &n2(fit[best])]);
    if s.n == 2 && !s.hands {
        // The two texts, no word in common, and the small angle between them.
        let (a, b) = (s.on(0.3, 0.5), s.on(1.2, 0.5));
        s.card(30.0, 54.0, 290.0, 62.0, GOLD, a);
        s.txt(175.0, 85.0, 270.0, &tr(ask), 18.0, dim(INK, a));
        s.card(30.0, 164.0, 290.0, 62.0, TEAL, b);
        s.txt(175.0, 195.0, 270.0, &tr(PAGES[best].0), 18.0, dim(INK, b));
        s.txt(175.0, 140.0, 280.0, &tr("no word is the same"), 14.0, dim(MUTED, s.on(2.0, 0.5)));
        let (x, y, r) = (480.0, 140.0, 104.0);
        round_map(s, x, y, r);
        let p = rim(x, y, r, PAGES[best].1);
        s.arrow((x, y), p, b, 3.4, c(TEAL));
        let g = rim(x, y, r, way);
        s.arrow((x, y), g, a, 3.4, c(GOLD));
        s.txt(480.0, 268.0, 280.0, &trf("fit: {}", &[&n2(fit[best])]), 18.0, dim(TEAL, s.on(2.8, 0.6)));
        return;
    }
    let asked = s.n > 0;
    let (x, y, r) = (if asked { 142.0 } else { 160.0 }, if asked { 166.0 } else { 150.0 }, if asked { 108.0 } else { 122.0 });
    round_map(s, x, y, r);
    if asked {
        let a = s.on(0.2, 0.5);
        s.card(26.0, 8.0, 588.0, 36.0, GOLD, a);
        s.txt(320.0, 26.0, 560.0, &tr(ask), 17.0, dim(INK, a));
    }
    let turn = if s.hands { way } else { lerp(way + 150.0, way, s.on(0.6, 1.6)) };
    let list = if asked { 66.0 } else { 42.0 };
    for (i, (name, deg)) in PAGES.iter().enumerate() {
        let a = if asked { 1.0 } else { s.on(0.3 + 0.6 * i as f32, 0.8) };
        let ly = list + i as f32 * if asked { 46.0 } else { 54.0 };
        let win = asked && i == best;
        let to = rim(x, y, r, *deg);
        // From the list to its place.
        let lx = if asked { 296.0 } else { 338.0 };
        let (px, py) = (lerp(lx, to.0, a), lerp(ly, to.1, a));
        s.line((x, y), (lerp(x, to.0, a), lerp(y, to.1, a)), if win { 3.0 } else { 1.6 }, dim(HUES[[2, 5, 3, 1, 0][i]], if win { 0.9 } else { 0.35 }));
        s.dot(px, py, if win { 10.0 } else { 8.0 }, c(HUES[[2, 5, 3, 1, 0][i]]));
        s.dot(lx, ly, 7.0, c(HUES[[2, 5, 3, 1, 0][i]]));
        s.left(lx + 16.0, ly, if asked { 182.0 } else { 260.0 }, &tr(name), if asked { 14.0 } else { 17.0 }, dim(if asked && !win { MUTED } else { INK }, a.max(0.4)));
        if asked {
            let k = s.on(1.8 + 0.15 * i as f32, 0.6);
            s.fill(504.0, ly - 6.0, 60.0, 12.0, 6.0, white(0.07));
            s.fill(504.0, ly - 6.0, 60.0 * fit[i].max(0.0) * k, 12.0, 6.0, c(if win { TEAL } else { BLUE }));
            s.mono(602.0, ly, 70.0, &n2(fit[i]), 13.0, dim(if win { TEAL } else { MUTED }, k));
        }
    }
    if asked {
        let g = rim(x, y, r, turn);
        s.arrow((x, y), g, 1.0, 4.0, c(GOLD));
        s.dot(g.0, g.1, 6.0, c(GOLD));
        let e = s.on(2.4, 0.5);
        let p = rim(x, y, r, PAGES[best].1);
        s.ring(p.0, p.1, 16.0, 2.0, dim(TEAL, e));
    }
}

/// Five pages, in the order of the letters A to E.
const SHELF: [&str; 5] = [mark("X-204: the parts"), mark("X-205: the parts"), mark("Strange sounds"), mark("Care of the machine"), mark("Prices")];
/// A question, the order by exact words, the order by meaning, and the page with the answer.
const LISTS: [(&str, [usize; 5], [usize; 5], usize); 3] = [
    (mark("Which screws does X-204 need?"), [0, 4, 3, 1, 2], [1, 0, 3, 4, 2], 0),
    (mark("The machine hums at night"), [3, 4, 0, 1, 2], [2, 3, 0, 1, 4], 2),
    (mark("X-204 makes a noise"), [0, 2, 3, 1, 4], [2, 3, 1, 0, 4], 2),
];
/// Two lists joined: each gives 1 ÷ (60 + place), `w` is the weight of the meaning.
fn joined(words: &[usize; 5], sense: &[usize; 5], w: f32) -> Vec<(usize, f32)> {
    let at = |v: &[usize; 5], p: usize| v.iter().position(|x| *x == p).unwrap_or(4) as f32 + 1.0;
    let mut v: Vec<(usize, f32)> = (0..5).map(|p| (p, 2.0 * ((1.0 - w) / (60.0 + at(words, p)) + w / (60.0 + at(sense, p))))).collect();
    v.sort_by(|a, b| b.1.total_cmp(&a.1));
    v
}

fn hybrid(s: &mut Stage) {
    if s.n == 0 && !s.hands {
        // Two parts, nearly one place.
        let (x, y, r) = (180.0, 150.0, 122.0);
        round_map(s, x, y, r);
        for (i, (deg, col)) in [(48.0, TEAL), (41.0, ORANGE)].iter().enumerate() {
            let k = s.on(0.4 + 0.7 * i as f32, 0.8);
            let p = rim(x, y, r, *deg);
            s.arrow((x, y), p, k, 3.4, c(*col));
            let ty = 86.0 + i as f32 * 60.0;
            s.card(380.0, ty - 22.0, 190.0, 44.0, *col, k);
            s.mono(475.0, ty, 170.0, ["X-204", "X-205"][i], 22.0, dim(INK, k));
        }
        let p = rim(x, y, r, 44.5);
        s.ring(p.0, p.1, 20.0 + 3.0 * s.beat(1.6), 2.0, dim(GOLD, s.on(2.0, 0.5)));
        s.txt(475.0, 212.0, 260.0, &trf("fit: {}", &[&n2(fits(48.0, 41.0))]), 18.0, dim(GOLD, s.on(2.4, 0.6)));
        s.txt(475.0, 242.0, 260.0, &tr("almost the same place"), 14.0, dim(MUTED, s.on(2.8, 0.6)));
        return;
    }
    if s.n == 1 && !s.hands {
        // Sign by sign: one hit in a list of parts; and a page in other words is missed.
        let hit = 3usize;
        let y = lerp(48.0, 48.0 + hit as f32 * 36.0, s.on(0.5, 1.8));
        s.card(36.0, 24.0, 220.0, 232.0, BLUE, 0.8);
        for i in 0..6 {
            let ly = 48.0 + i as f32 * 36.0;
            let on = i == hit && s.t > 2.2;
            s.fill(46.0, ly - 15.0, 200.0, 30.0, 6.0, if on { dim(TEAL, 0.35) } else { white(0.04) });
            s.mono(96.0, ly, 80.0, &format!("X-20{}", i + 1), 17.0, c(if on { INK } else { MUTED }));
            s.fill(150.0, ly - 3.0, 50.0 + 34.0 * hash01(i as u32, 4), 6.0, 3.0, white(0.18));
        }
        lens(s, 96.0, y, 26.0, 1.0);
        s.tick(276.0, 48.0 + hit as f32 * 36.0, true, s.on(2.4, 0.4));
        let (a, b) = (s.on(3.0, 0.5), s.on(3.7, 0.5));
        s.card(340.0, 56.0, 266.0, 56.0, GOLD, a);
        s.txt(473.0, 84.0, 250.0, &tr(LISTS[1].0), 16.0, dim(INK, a));
        s.card(340.0, 176.0, 266.0, 56.0, MUTED, b);
        s.txt(473.0, 204.0, 250.0, &tr(SHELF[2]), 16.0, dim(INK, b));
        s.dashed((473.0, 118.0), (473.0, 170.0), dim(PINK, b));
        s.tick(500.0, 144.0, false, s.on(4.3, 0.4));
        return;
    }
    let (q, w) = if s.hands {
        let q = s.pick(0, 2, &tr("Question"), &n0(s.v[0] + 1.0), 2);
        (q, (s.slider(1, 2, &tr("Meaning counts"), &pct(s.v[1]), 0.0, 1.0) * 100.0).round() / 100.0)
    } else {
        (2, 0.5)
    };
    let (ask, words, sense, right) = &LISTS[q];
    let v = joined(words, sense, w);
    s.card(30.0, 6.0, 580.0, 36.0, GOLD, 1.0);
    s.txt(320.0, 24.0, 560.0, &tr(ask), 17.0, c(INK));
    s.txt(92.0, 62.0, 160.0, &tr("exact words"), 14.0, c(MUTED));
    s.txt(320.0, 62.0, 220.0, &tr("both together"), 14.0, c(INK));
    s.txt(548.0, 62.0, 160.0, &tr("meaning"), 14.0, c(MUTED));
    let row = |i: usize| 94.0 + i as f32 * 43.0;
    for (side, list, x) in [(0, words, 92.0), (1, sense, 548.0)] {
        for (i, p) in list.iter().enumerate() {
            let a = s.on(0.2 + 0.12 * i as f32, 0.4);
            let to = v.iter().position(|z| z.0 == *p).unwrap_or(0);
            let weight = if side == 0 { 1.0 - w } else { w };
            let k = s.on(1.2 + 0.2 * i as f32, 0.8);
            let (x0, x1) = if side == 0 { (118.0, 196.0) } else { (522.0, 444.0) };
            if k > 0.0 {
                s.line((x0, row(i)), (lerp(x0, x1, k), lerp(row(i), row(to), k)), 1.2 + 3.0 * weight, dim(HUES[*p], if p == right { 0.95 } else { 0.4 }));
            }
            s.fill(x - 22.0, row(i) - 16.0, 44.0, 32.0, 7.0, dim(HUES[*p], (if p == right { 0.5 } else { 0.22 }) * a));
            s.mono(x, row(i), 36.0, &["A", "B", "C", "D", "E"][*p].to_string(), 16.0, dim(INK, a));
        }
    }
    for (i, (p, score)) in v.iter().enumerate() {
        let a = s.on(2.0 + 0.2 * i as f32, 0.5);
        let win = p == right;
        s.card(196.0, row(i) - 18.0, 248.0, 36.0, HUES[*p], a * if win { 1.2 } else { 0.7 });
        s.mono(213.0, row(i), 20.0, ["A", "B", "C", "D", "E"][*p], 15.0, dim(INK, a));
        s.txt(306.0, row(i), 156.0, &tr(SHELF[*p]), 13.5, dim(INK, a));
        s.mono(414.0, row(i), 52.0, &format!("{:.2}", score * 100.0), 13.0, dim(if win { GOLD } else { MUTED }, a));
    }
    let place = v.iter().position(|z| z.0 == *right).unwrap_or(0) + 1;
    s.result = trf("The page with the answer ({}) is in place {}", &[&["A", "B", "C", "D", "E"][*right], &place]);
}

/// Places of the four useful pages in the list of the fast search.
const USEFUL: [usize; 4] = [2, 9, 27, 61];
/// Seconds the careful model takes for one page (an example).
const CAREFUL: f32 = 0.02;
/// Useful pages among the `keep` best: by the fast search alone, and after the second look at `brought`.
fn second_look(brought: usize, keep: usize) -> (usize, usize) {
    let keep = keep.min(brought);
    (USEFUL.iter().filter(|p| **p <= keep).count(), USEFUL.iter().filter(|p| **p <= brought).count().min(keep))
}

fn rerank(s: &mut Stage) {
    if s.n == 1 && !s.hands {
        // One page after the other is read together with the question.
        let i = stepped(s, 1.3, 4);
        let score = [0.31f32, 0.92, 0.18, 0.77];
        s.card(24.0, 62.0, 150.0, 52.0, GOLD, 1.0);
        s.txt(99.0, 88.0, 138.0, &tr("question"), 16.0, c(INK));
        s.page(54.0, 142.0, 90.0, 96.0, [BLUE, TEAL, PURPLE, ORANGE][i], 1.0);
        s.arrow((182.0, 90.0), (232.0, 132.0), 1.0, 2.2, white(0.5));
        s.arrow((154.0, 188.0), (232.0, 160.0), 1.0, 2.2, white(0.5));
        model(s, 240.0, 96.0, 120.0, 100.0, 1.0);
        s.arrow((368.0, 146.0), (412.0, 146.0), 1.0, 2.2, white(0.5));
        for (j, v) in score.iter().enumerate() {
            let y = 62.0 + j as f32 * 56.0;
            let k = if j <= i { phase01((s.t - j as f32 * 1.3 - 0.3) / 0.7) } else { 0.0 };
            s.page(424.0, y - 20.0, 34.0, 40.0, [BLUE, TEAL, PURPLE, ORANGE][j], if j <= i { 1.0 } else { 0.25 });
            s.fill(470.0, y - 8.0, 100.0, 16.0, 8.0, white(0.07));
            s.fill(470.0, y - 8.0, 100.0 * v * k, 16.0, 8.0, c(if *v > 0.5 { TEAL } else { MUTED }));
            s.mono(596.0, y, 46.0, &n2(*v), 14.0, dim(INK, k));
        }
        return;
    }
    let (brought, keep) = if s.hands {
        (s.slider(0, 2, &tr("Pages brought"), &n0(s.v[0]), 5.0, 100.0).round() as usize, s.slider(1, 2, &tr("Pages kept"), &n0(s.v[1]), 1.0, 10.0).round() as usize)
    } else {
        (50, 5)
    };
    let sweep = if s.hands { 100.0 } else { 100.0 * s.on(0.4, 1.4) };
    let only = s.n == 0 && !s.hands;
    let (gy, gap) = if only { (62.0, 36.0) } else { (26.0, 25.0) };
    for i in 0..100usize {
        let (x, y) = (44.5 + (i % 20) as f32 * 29.0, gy + (i / 20) as f32 * gap);
        let on = i < brought && (i as f32) < sweep;
        let useful = USEFUL.contains(&(i + 1));
        let r = if only { 10.5 } else { 8.5 };
        s.fill(x - r, y - r, r * 2.0, r * 2.0, 4.0, if useful && on { c(GOLD) } else if on { dim(BLUE, 0.75) } else { white(0.09) });
        if useful && !on {
            s.frame(x - r, y - r, r * 2.0, r * 2.0, 4.0, dim(GOLD, 0.6));
        }
    }
    if only {
        s.txt(320.0, 250.0, 560.0, &trf("{} pages brought at once", &[&brought]), 17.0, dim(BLUE, s.on(1.6, 0.6)));
        s.txt(320.0, 276.0, 560.0, &tr("gold: the pages that really help"), 14.0, dim(GOLD, s.on(2.2, 0.6)));
        return;
    }
    let (fast, careful) = second_look(brought, keep);
    for (r, (name, good)) in [(mark("first search alone"), fast), (mark("after the second look"), careful)].iter().enumerate() {
        let y = 184.0 + r as f32 * 54.0;
        let a = s.on(1.6 + 1.2 * r as f32, 0.6);
        s.txt(112.0, y, 188.0, &tr(name), 14.5, dim(if r == 1 { TEAL } else { MUTED }, a));
        for j in 0..keep.min(brought) {
            let x = 230.0 + j as f32 * 36.0;
            let useful = if r == 0 { USEFUL.contains(&(j + 1)) } else { j < *good };
            let k = s.on(1.8 + 1.2 * r as f32 + 0.12 * j as f32, 0.4);
            s.fill(x - 14.0, y - 17.0, 28.0, 34.0, 5.0, if useful { dim(GOLD, k) } else { dim(BLUE, 0.4 * k) });
        }
        s.mono(600.0, y, 72.0, &format!("{good} / 4"), 16.0, dim(if r == 1 { TEAL } else { MUTED }, a));
    }
    let secs = brought as f32 * CAREFUL;
    s.txt(320.0, 280.0, 590.0, &trf("Second look: {} pages × {} seconds = {} seconds", &[&brought, &n2(CAREFUL), &n1(secs)]), 14.0, dim(MUTED, s.on(3.6, 0.5)));
    s.result = trf("{} of 4 useful pages kept, {} without the second look", &[&careful, &fast]);
}
/// 0 → 1, eased, for times that are not counted from the start of the scene.
fn phase01(k: f32) -> f32 {
    soft(k.clamp(0.0, 1.0))
}

/// Twenty test questions: the place of the right page in the list of the search.
const PLACES: [usize; 20] = [1, 1, 2, 1, 3, 1, 5, 2, 1, 12, 4, 1, 2, 7, 1, 3, 20, 1, 6, 9];
/// Questions whose page is among the first `k`, and how many of these answers follow the page.
fn found_used(k: usize, faithful: f32) -> (usize, usize) {
    let f = PLACES.iter().filter(|p| **p <= k).count();
    (f, (f as f32 * faithful).round() as usize)
}

fn rag_test(s: &mut Stage) {
    if s.n < 2 && !s.hands {
        let lost = s.n == 0;
        s.card(30.0, 14.0, 580.0, 40.0, GOLD, 1.0);
        s.txt(320.0, 34.0, 556.0, &tr("How long can I send it back?"), 17.0, c(INK));
        if lost {
            // Three pages are taken; the one with the line stays behind.
            for i in 0..5 {
                let x = 40.0 + i as f32 * 74.0;
                let taken = i > 1;
                let lift = if taken { 10.0 * s.on(0.8 + 0.3 * i as f32, 0.5) } else { 0.0 };
                s.page(x, 100.0 - lift, 60.0, 96.0, if taken { BLUE } else { MUTED }, if taken { 1.0 } else { 0.45 });
                if i == 0 {
                    s.fill(x + 6.0, 140.0, 48.0, 12.0, 3.0, c(GOLD));
                    s.ring(x + 30.0, 146.0, 42.0 + 3.0 * s.beat(1.6), 2.0, dim(GOLD, s.on(3.0, 0.5)));
                }
            }
            s.txt(292.0, 226.0, 204.0, &tr("brought"), 14.5, c(BLUE));
            s.txt(107.0, 226.0, 150.0, &tr("left behind"), 14.5, c(GOLD));
        } else {
            s.page(90.0, 84.0, 190.0, 160.0, TEAL, 1.0);
            s.fill(98.0, 140.0, 174.0, 46.0, 6.0, c(PANEL));
            s.frame(98.0, 140.0, 174.0, 46.0, 6.0, dim(GOLD, s.on(0.4, 0.5)));
            s.txt(185.0, 163.0, 164.0, &trf("{} days", &[&14]), 20.0, c(GOLD));
            s.txt(185.0, 266.0, 220.0, &tr("the page that was found"), 14.0, c(MUTED));
        }
        s.arrow((if lost { 404.0 } else { 300.0 }, 150.0), (444.0, 150.0), s.on(1.8, 0.5), 2.4, white(0.5));
        let a = s.on(2.2, 0.6);
        s.card(456.0, 112.0, 154.0, 76.0, PINK, a);
        s.txt(533.0, 150.0, 140.0, &trf("{} days", &[&30]), 22.0, dim(INK, a));
        s.tick(533.0, 214.0, false, s.on(2.8, 0.4));
        s.txt(533.0, 244.0, 150.0, &tr("the answer"), 14.0, dim(MUTED, a));
        return;
    }
    let (k, faith) = if s.hands {
        (s.slider(0, 2, &tr("Pages brought"), &n0(s.v[0]), 1.0, 20.0).round() as usize, (s.slider(1, 2, &tr("Faithful answers"), &pct(s.v[1]), 0.0, 1.0) * 100.0).round() / 100.0)
    } else {
        (3, 0.7)
    };
    let (found, right) = found_used(k, faith);
    let mut seen = 0;
    for (i, p) in PLACES.iter().enumerate() {
        let x = along(s, i, 20, 26.0, 614.0);
        let a = s.on(0.2 + 0.06 * i as f32, 0.3);
        let ok = *p <= k;
        seen += ok as usize;
        let col = if !ok { PINK } else if seen <= right { TEAL } else { ORANGE };
        s.dot(x, 34.0, 11.0, dim(col, (if ok { 0.9 } else { 0.25 }) * a));
        if !ok {
            s.ring(x, 34.0, 11.0, 1.8, dim(PINK, a));
        }
    }
    let (fs, us) = (found as f32 / 20.0, if found == 0 { 0.0 } else { right as f32 / found as f32 });
    let rows = [(mark("page found"), fs, format!("{found} / 20"), BLUE), (mark("page followed"), us, format!("{right} / {found}"), ORANGE), (mark("right in the end"), right as f32 / 20.0, format!("{right} / 20"), TEAL)];
    for (i, (name, v, shown, col)) in rows.iter().enumerate() {
        let y = 92.0 + i as f32 * 50.0;
        let e = s.on(1.2 + 0.7 * i as f32, 0.8);
        s.txt(100.0, y, 164.0, &tr(name), 15.0, c(INK));
        s.fill(194.0, y - 11.0, 330.0, 22.0, 11.0, white(0.07));
        s.fill(194.0, y - 11.0, (330.0 * v * e).max(1.0), 22.0, 11.0, dim(*col, 0.9));
        s.mono(574.0, y, 84.0, shown, 16.0, dim(*col, e));
    }
    let search = fs <= us;
    for (i, (name, col)) in [(mark("Better search, better pieces"), BLUE), (mark("Clearer orders, a better model"), ORANGE)].iter().enumerate() {
        let on = !s.hands || (search == (i == 0) && found + right < 40);
        let a = s.on(3.4 + 0.7 * i as f32, 0.6);
        let x = 170.0 + i as f32 * 300.0;
        s.card(x - 140.0, 236.0, 280.0, 44.0, if on { *col } else { MUTED }, a * if on { 1.0 } else { 0.35 });
        s.txt(x, 258.0, 266.0, &tr(name), 15.0, dim(if on { INK } else { MUTED }, a * if on { 1.0 } else { 0.7 }));
    }
    s.result = if right == 20 { tr("Every page is found and followed") } else if search { trf("{} pages are not found: work on the search first", &[&(20 - found)]) } else { trf("{} pages are found but not followed: work on the answers first", &[&(found - right)]) };
}

const DAYS: [&str; 7] = [mark("Monday"), mark("Tuesday"), mark("Wednesday"), mark("Thursday"), mark("Friday"), mark("Saturday"), mark("Sunday")];
/// The tools of the picture: name, fields and what comes out for the number `v`.
fn tool_run(q: usize, v: i64) -> (&'static str, Vec<(&'static str, String)>, String) {
    match q {
        0 => ("multiply", vec![("a", v.to_string()), ("b", "24".into())], (v * 24).to_string()),
        1 => ("add_days", vec![("from", "\"Monday\"".into()), ("days", v.to_string())], tr(DAYS[v.rem_euclid(7) as usize])),
        _ => ("to_fahrenheit", vec![("celsius", v.to_string())], n1(v as f32 * 9.0 / 5.0 + 32.0)),
    }
}

fn tool_call(s: &mut Stage) {
    let (q, v, slip) = if s.hands {
        let q = s.pick(0, 3, &tr("Question"), &n0(s.v[0] + 1.0), 2);
        let v = s.slider(1, 3, &tr("Number"), &n0(s.v[1]), 1.0, 60.0).round() as i64;
        let name = tr([mark("none"), mark("wrong name"), mark("field missing")][s.v[2].round().clamp(0.0, 2.0) as usize]);
        (q, v, s.pick(2, 3, &tr("Mistake"), &name, 2))
    } else {
        (0, 17, 0)
    };
    let (tool, mut fields, out) = tool_run(q, v);
    if slip == 2 {
        fields.pop();
    }
    let ask = match q { 0 => trf("How much is {} × 24?", &[&v]), 1 => trf("Which day is it {} days after Monday?", &[&v]), _ => trf("How warm is {} °C in Fahrenheit?", &[&v]) };
    s.card(24.0, 6.0, 592.0, 38.0, GOLD, 1.0);
    s.txt(320.0, 25.0, 566.0, &ask, 17.0, c(INK));
    // The form, one line after the other.
    let named = if slip == 1 { format!("{}s", tool) } else { tool.to_string() };
    let mut lines = vec!["{".to_string(), format!("  \"tool\": \"{named}\"{}", if fields.is_empty() { "" } else { "," })];
    for (i, (k, x)) in fields.iter().enumerate() {
        lines.push(format!("  \"{k}\": {x}{}", if i + 1 < fields.len() { "," } else { "" }));
    }
    lines.push("}".into());
    s.fill(24.0, 60.0, 276.0, 146.0, 10.0, c(PANEL));
    s.frame(24.0, 60.0, 276.0, 146.0, 10.0, dim(ORANGE, 0.55));
    for (i, line) in lines.iter().enumerate() {
        let a = if s.n == 0 { s.on(1.2 + 0.7 * i as f32, 0.4) } else { 1.0 };
        let bad = slip == 1 && i == 1;
        s.code(42.0, 80.0 + i as f32 * 26.0, 246.0, line, 15.5, dim(if bad { PINK } else { INK }, a));
    }
    if s.n == 0 && !s.hands {
        // The model writes; the buttons stay out of its reach.
        model(s, 372.0, 78.0, 176.0, 110.0, 1.0);
        s.arrow((366.0, 133.0), (308.0, 133.0), s.on(0.6, 0.6), 2.4, c(ORANGE));
        s.txt(460.0, 212.0, 250.0, &tr("the model writes"), 15.0, c(ORANGE));
        s.txt(162.0, 232.0, 270.0, &tr("a form, nothing more"), 15.0, dim(MUTED, s.on(4.2, 0.5)));
        return;
    }
    let live = s.n == 1 && !s.hands;
    let t = |s: &Stage, at: f32| if live { s.on(at, 0.5) } else { 1.0 };
    s.arrow((306.0, 133.0), (344.0, 133.0), t(s, 0.3), 2.4, white(0.6));
    s.card(350.0, 60.0, 266.0, 146.0, TEAL, 1.0);
    s.txt(483.0, 80.0, 246.0, &tr("the program"), 14.0, c(TEAL));
    let checks = [(mark("this tool exists"), slip != 1), (mark("all fields are filled in"), slip != 2)];
    for (i, (w, ok)) in checks.iter().enumerate() {
        let y = 110.0 + i as f32 * 28.0;
        s.tick(376.0, y, *ok, t(s, 1.0 + 0.8 * i as f32));
        s.left(396.0, y, 208.0, &tr(w), 14.0, dim(INK, t(s, 0.8 + 0.8 * i as f32)));
    }
    let e = t(s, 2.8);
    s.fill(366.0, 160.0, 234.0, 36.0, 7.0, dim(if slip == 0 { TEAL } else { PINK }, 0.25 * e));
    let shown = match slip { 0 => out.clone(), 1 => tr("error: no such tool"), _ => tr("error: a field is empty") };
    s.txt(483.0, 178.0, 222.0, &shown, if slip == 0 { 20.0 } else { 15.0 }, dim(INK, e));
    if live {
        s.txt(320.0, 248.0, 560.0, &tr("checked first, then run"), 16.0, dim(TEAL, s.on(3.6, 0.5)));
        return;
    }
    // Back into the text, and the model speaks.
    let (a, b) = (s.on(0.6, 0.8), s.on(1.8, 0.6));
    s.arrow((483.0, 210.0), (483.0, 234.0), a, 2.4, c(if slip == 0 { TEAL } else { PINK }));
    model(s, 24.0, 226.0, 96.0, 60.0, 1.0);
    s.card(136.0, 238.0, 480.0, 44.0, ORANGE, b);
    let say = if slip == 0 { trf("The answer is {}.", &[&out]) } else { tr("I read the error, correct the form and try again.") };
    s.txt(376.0, 260.0, 460.0, &say, 16.0, dim(INK, b));
    s.result = if slip == 0 { trf("The tool ran and gave back: {}", &[&out]) } else { tr("The program did not run anything. The error goes back to the model") };
}

/// Chance that one step of the agent is right.
const STEP: f32 = 0.95;
/// All `steps` right, if a check finds the share `seen` of the slips and the step is done once more.
fn job(steps: f32, seen: f32) -> f32 {
    (STEP + (1.0 - STEP) * seen * STEP).powf(steps)
}

fn planning(s: &mut Stage) {
    if s.n == 0 && !s.hands {
        let turn = s.turn(4.8);
        let (x, y, r) = (430.0, 150.0, 92.0);
        s.ring(x, y, r, 2.0, white(0.2));
        let at = |u: f32| (x + r * (u * TAU).sin(), y - r * (u * TAU).cos());
        for i in 1..14 {
            let q = at(turn - i as f32 * 0.009);
            s.dot(q.0, q.1, 6.0 - i as f32 * 0.35, dim(GOLD, 0.5 - i as f32 * 0.034));
        }
        for (i, (w, col)) in [(mark("plan"), BLUE), (mark("do it"), ORANGE), (mark("look"), TEAL), (mark("correct"), PINK)].iter().enumerate() {
            let q = at(i as f32 / 4.0);
            let near = 1.0 - ((turn * 4.0 - i as f32 + 2.0).rem_euclid(4.0) - 2.0).abs().min(1.0);
            s.fill(q.0 - 54.0, q.1 - 14.0, 108.0, 28.0, 8.0, c(PANEL));
            s.chip(q.0, q.1, 108.0, &tr(w), *col, 0.65 + 0.35 * near);
        }
        // The plan on the left, one step done with every round.
        let done = stepped(s, 1.7, 5);
        s.card(50.0, 40.0, 200.0, 220.0, BLUE, 0.8);
        for i in 0..5 {
            let ly = 66.0 + i as f32 * 42.0;
            s.ring(78.0, ly, 10.0, 1.8, if i == done { c(GOLD) } else { white(0.35) });
            if i < done {
                s.tick(78.0, ly, true, 1.0);
            }
            s.fill(102.0, ly - 4.0, 70.0 + 56.0 * hash01(i as u32, 31), 8.0, 4.0, if i == done { dim(GOLD, 0.8) } else { dim(BLUE, if i < done { 0.8 } else { 0.35 }) });
        }
        return;
    }
    if s.n == 2 && !s.hands {
        for r in 0..2 {
            let y = 92.0 + r as f32 * 128.0;
            let good = r == 1;
            s.txt(320.0, y - 52.0, 560.0, &if good { tr("a look after each step") } else { tr("one look at the end") }, 15.0, c(if good { TEAL } else { PINK }));
            for i in 0..8 {
                let x = along(s, i, 8, 40.0, 600.0);
                let a = s.on(0.4 + 0.4 * i as f32, 0.3);
                let slip = i == 2;
                let bad = if good { slip && s.t < 2.6 } else { i >= 2 };
                let col = if bad { PINK } else { TEAL };
                if i > 0 {
                    let p = along(s, i - 1, 8, 40.0, 600.0);
                    let d = (x - p).signum() * 19.0;
                    s.line((p + d, y), (x - d, y), 2.0, dim(if bad { PINK } else { INK }, 0.4 * a));
                }
                s.dot(x, y, 16.0, dim(col, 0.3 * a));
                s.ring(x, y, 16.0, 2.0, dim(col, a));
                s.mono(x, y, 28.0, &(i + 1).to_string(), 14.0, dim(INK, a));
                if good && slip {
                    s.ring(x, y, 22.0 + 2.0 * s.beat(1.4), 2.0, dim(GOLD, s.on(1.8, 0.4)));
                }
            }
            if !good {
                let (a, b) = (along(s, 7, 8, 40.0, 600.0), along(s, 2, 8, 40.0, 600.0));
                let k = s.on(4.0, 1.0);
                s.line((a, y + 22.0), (a, y + 36.0), 2.4, dim(PINK, k));
                s.line((a, y + 36.0), (lerp(a, b, k), y + 36.0), 2.4, dim(PINK, k));
                if k > 0.95 {
                    s.arrow((b, y + 36.0), (b, y + 20.0), 1.0, 2.4, c(PINK));
                }
            }
        }
        return;
    }
    let (steps, seen) = if s.hands {
        (s.slider(0, 2, &tr("Steps"), &n0(s.v[0]), 1.0, 30.0).round(), (s.slider(1, 2, &tr("Slips found"), &pct(s.v[1]), 0.0, 1.0) * 100.0).round() / 100.0)
    } else {
        (lerp(1.0, 20.0, s.on(1.0, 3.4)).round(), 0.0)
    };
    let (x, y, w, h) = (56.0, 24.0, 360.0, 210.0);
    s.axes(x, y, w, h);
    for g in [0.25, 0.5, 0.75, 1.0] {
        s.line((x, y + h * (1.0 - g)), (x + w, y + h * (1.0 - g)), 1.0, white(0.06));
    }
    s.mono(30.0, y + 4.0, 46.0, "100%", 12.0, c(MUTED));
    s.mono(30.0, y + h, 46.0, "0%", 12.0, c(MUTED));
    s.txt(x + w / 2.0, 260.0, 340.0, &tr("steps of the job"), 14.0, c(MUTED));
    let none = s.plot(x, y, w, h, |u| job(u * 30.0, 0.0));
    let with = s.plot(x, y, w, h, |u| job(u * 30.0, seen));
    s.under(&none, y + h, dim(PINK, 0.08));
    let k = if s.hands { 1.0 } else { steps / 30.0 };
    if !s.hands {
        s.poly(&none, 1.4, dim(PINK, 0.25));
    }
    s.grow(&none, k, 3.0, c(PINK));
    if s.hands {
        s.poly(&with, 3.2, c(TEAL));
    }
    let px = x + w * steps / 30.0;
    s.dashed((px, y), (px, y + h), dim(GOLD, 0.6));
    s.dot(px, y + h * (1.0 - job(steps, 0.0)), 7.0, c(PINK));
    if s.hands {
        s.dot(px, y + h * (1.0 - job(steps, seen)), 7.0, c(TEAL));
        for (i, (name, v, col)) in [(mark("without checks"), job(steps, 0.0), PINK), (mark("with checks"), job(steps, seen), TEAL)].iter().enumerate() {
            let cy = 34.0 + i as f32 * 108.0;
            s.card(444.0, cy, 172.0, 92.0, *col, 1.0);
            s.txt(530.0, cy + 24.0, 158.0, &tr(name), 14.0, c(MUTED));
            s.mono(530.0, cy + 60.0, 150.0, &pct(*v), 30.0, c(INK));
        }
    } else {
        s.txt(530.0, 82.0, 176.0, &trf("{} steps", &[&n0(steps)]), 18.0, c(GOLD));
        s.mono(530.0, 132.0, 176.0, &format!("{}^{}", n2(STEP), n0(steps)), 20.0, c(MUTED));
        s.mono(530.0, 180.0, 176.0, &pct(job(steps, 0.0)), 38.0, c(PINK));
    }
    s.result = trf("{} steps: all right in {} of 100 jobs, with checks in {}", &[&n0(steps), &n0(job(steps, 0.0) * 100.0), &n0(job(steps, seen) * 100.0)]);
}

/// Pages that fit on the desk; details on each page.
const DESK: usize = 6;
const DETAILS: usize = 3;
/// Details that can still be found after `pages`, with `notes` written for each page.
fn known(pages: usize, notes: usize) -> usize {
    pages.min(DESK) * DETAILS + pages.saturating_sub(DESK) * notes.min(DETAILS)
}
/// A small page with its details as lines: `kept` of them are there, the others are gone.
fn leaf(s: &mut Stage, x: f32, y: f32, w: f32, h: f32, col: u32, kept: usize, a: f32) {
    s.card(x, y, w, h, col, a);
    for d in 0..DETAILS {
        let ly = y + h * (0.24 + 0.26 * d as f32);
        let lw = (w - 14.0) * (0.7 + 0.3 * hash01(d as u32, (x + y) as u32));
        s.fill(x + 7.0, ly - 2.5, lw, 5.0, 2.5, if d < kept { dim(col, a) } else { dim(PINK, 0.3 * a) });
    }
}

fn memory(s: &mut Stage) {
    if s.hands {
        let pages = s.slider(0, 2, &tr("Pages read"), &n0(s.v[0]), 1.0, 24.0).round() as usize;
        let notes = s.pick(1, 2, &tr("Notes for each page"), &n0(s.v[1]), DETAILS);
        let old = pages.saturating_sub(DESK);
        s.txt(200.0, 24.0, 330.0, &tr("in the file of notes"), 14.5, c(TEAL));
        s.txt(520.0, 24.0, 190.0, &tr("on the desk"), 14.5, c(GOLD));
        s.frame(24.0, 42.0, 352.0, 208.0, 10.0, dim(TEAL, 0.35));
        s.fill(412.0, 42.0, 204.0, 208.0, 10.0, dim(GOLD, 0.06));
        s.frame(412.0, 42.0, 204.0, 208.0, 10.0, dim(GOLD, 0.5));
        for i in 0..old.min(18) {
            leaf(s, 36.0 + (i % 6) as f32 * 56.0, 54.0 + (i / 6) as f32 * 64.0, 48.0, 56.0, if notes == 0 { MUTED } else { TEAL }, notes, if notes == 0 { 0.45 } else { 1.0 });
        }
        for i in 0..pages.min(DESK) {
            leaf(s, 424.0 + (i % 3) as f32 * 62.0, 58.0 + (i / 3) as f32 * 94.0, 54.0, 80.0, GOLD, DETAILS, 1.0);
        }
        let (k, all) = (known(pages, notes), pages * DETAILS);
        s.fill(24.0, 268.0, 592.0, 12.0, 6.0, dim(PINK, 0.3));
        s.fill(24.0, 268.0, 592.0 * k as f32 / all as f32, 12.0, 6.0, c(TEAL));
        s.result = trf("{} of {} details can still be found", &[&k, &all]);
        return;
    }
    match s.n {
        0 => {
            // Pages slide over the desk; the oldest fall off its edge.
            s.fill(150.0, 196.0, 420.0, 12.0, 5.0, c(GOLD));
            for x in [172.0, 536.0] {
                s.fill(x, 208.0, 12.0, 62.0, 3.0, dim(GOLD, 0.6));
            }
            let go = (s.t * 0.75).min(7.0);
            for i in 0..13 {
                let u = i as f32 - go;
                if !(-3.0..DESK as f32 - 0.2).contains(&u) {
                    continue;
                }
                let x = 164.0 + u * 66.0;
                let fall = (-u).max(0.0);
                let a = (1.0 - fall / 1.6).clamp(0.0, 1.0) * (DESK as f32 - 0.2 - u).clamp(0.0, 1.0);
                leaf(s, x + fall * 24.0, 112.0 + fall * fall * 60.0, 56.0, 78.0, if fall > 0.0 { PINK } else { BLUE }, DETAILS, a);
            }
            s.txt(360.0, 66.0, 400.0, &tr("on the desk"), 16.0, c(GOLD));
            s.txt(76.0, 66.0, 130.0, &tr("fallen off"), 14.0, dim(PINK, s.on(2.0, 0.5)));
        }
        1 => {
            // Four pages become one: a detail of each stays, two are lost.
            let k = s.on(1.8, 1.2);
            let cols = [TEAL, ORANGE, BLUE, PURPLE];
            for i in 0..4 {
                let y = 26.0 + i as f32 * 64.0;
                leaf(s, 70.0, y, 120.0, 54.0, cols[i], DETAILS, 1.0);
                s.arrow((202.0, y + 27.0), (330.0, 110.0 + i as f32 * 26.0), k, 2.0, dim(cols[i], 0.7));
            }
            s.card(344.0, 84.0, 150.0, 130.0, GOLD, k);
            for i in 0..4 {
                s.fill(358.0, 107.0 + i as f32 * 26.0, 122.0 * (0.7 + 0.3 * hash01(i as u32, 5)) * s.on(2.6 + 0.2 * i as f32, 0.5), 6.0, 3.0, c(cols[i]));
            }
            s.txt(419.0, 60.0, 200.0, &tr("the summary"), 15.0, dim(GOLD, k));
            s.txt(419.0, 244.0, 380.0, &trf("{} of {} details are left", &[&4, &(4 * DETAILS)]), 16.0, dim(PINK, s.on(3.6, 0.6)));
        }
        _ => {
            // A note goes into the drawer, and comes back when it is asked for.
            s.fill(40.0, 178.0, 300.0, 12.0, 5.0, c(GOLD));
            for x in [60.0, 308.0] {
                s.fill(x, 190.0, 12.0, 70.0, 3.0, dim(GOLD, 0.6));
            }
            s.txt(190.0, 60.0, 280.0, &tr("on the desk"), 15.0, c(GOLD));
            leaf(s, 70.0, 98.0, 60.0, 74.0, BLUE, DETAILS, 1.0);
            leaf(s, 142.0, 98.0, 60.0, 74.0, BLUE, DETAILS, 1.0);
            s.card(440.0, 44.0, 150.0, 216.0, TEAL, 1.0);
            for i in 0..4 {
                let y = 56.0 + i as f32 * 50.0;
                s.fill(450.0, y, 130.0, 42.0, 5.0, dim(TEAL, 0.22));
                s.fill(500.0, y + 18.0, 30.0, 6.0, 3.0, c(TEAL));
            }
            s.txt(515.0, 280.0, 200.0, &tr("file of notes"), 14.0, c(TEAL));
            let u = s.turn(6.0);
            let (go, back) = (phase01(u / 0.3), phase01((u - 0.5) / 0.3));
            let k = go - back;
            let (x, y) = (lerp(230.0, 486.0, k), lerp(118.0, 160.0, k) - 46.0 * (k * std::f32::consts::PI).sin());
            let a = if u > 0.92 { 1.0 - (u - 0.92) / 0.08 } else { 1.0 };
            s.fill(x, y, 58.0, 40.0, 5.0, c(PANEL).with_alpha(a));
            leaf(s, x, y, 58.0, 40.0, TEAL, DETAILS, a);
            if (0.32..0.56).contains(&u) {
                lens(s, 515.0, 180.0, 26.0, 1.0);
            }
        }
    }
}

const RIGHTS: [&str; 4] = [mark("Read mails"), mark("Send mails"), mark("Delete files"), mark("Ask me before it acts")];
/// What a hidden order could do, given the rights: send your mails away, write in your name, delete.
fn harm(on: [bool; 4]) -> [bool; 3] {
    [on[0] && on[1] && !on[3], on[1] && !on[3], on[2] && !on[3]]
}

fn limits(s: &mut Stage) {
    if s.hands {
        let mut on = [false; 4];
        for i in 0..4 {
            let y = 22.0 + i as f32 * 64.0;
            let name = tr(RIGHTS[i]);
            if s.click(24.0, y, 254.0, 52.0, &name) {
                s.v[i] = if s.v[i] >= 0.5 { 0.0 } else { 1.0 };
            }
            on[i] = s.v[i] >= 0.5;
            let col = if !on[i] { MUTED } else if i == 3 { TEAL } else { GOLD };
            s.card(24.0, y, 254.0, 52.0, col, if on[i] { 1.0 } else { 0.5 });
            if i == 3 {
                s.person(58.0, y + 28.0, 18.0, col, if on[i] { 1.0 } else { 0.4 });
            } else {
                key(s, 38.0, y + 24.0, 40.0, col, if on[i] { 1.0 } else { 0.35 });
            }
            s.txt(182.0, y + 26.0, 180.0, &name, 14.5, dim(if on[i] { INK } else { MUTED }, 1.0));
        }
        s.txt(464.0, 34.0, 300.0, &tr("what a hidden order can do"), 14.0, c(PINK));
        let bad = harm(on);
        for (i, w) in [mark("send your mails to a stranger"), mark("write in your name"), mark("delete your files")].iter().enumerate() {
            let y = 56.0 + i as f32 * 76.0;
            s.card(312.0, y, 304.0, 64.0, if bad[i] { PINK } else { TEAL }, if bad[i] { 1.0 } else { 0.5 });
            door(s, 326.0, y + 8.0, 34.0, 48.0, if bad[i] { PINK } else { TEAL }, if bad[i] { 1.0 } else { 0.0 });
            s.txt(490.0, y + 32.0, 230.0, &tr(w), 15.0, dim(if bad[i] { INK } else { MUTED }, 1.0));
        }
        let count = bad.iter().filter(|b| **b).count();
        s.result = if !on[0] {
            tr("Without reading the mails it cannot do its job")
        } else if count > 0 {
            trf("The job can be done, but {} of 3 doors are open to a trick", &[&count])
        } else {
            tr("The job can be done, and a trick opens no door")
        };
        return;
    }
    match s.n {
        0 => {
            s.page(30.0, 70.0, 150.0, 160.0, MUTED, 1.0);
            let a = s.on(0.5, 0.6);
            s.fill(38.0, 132.0, 134.0, 26.0, 5.0, c(PANEL));
            s.frame(38.0, 132.0, 134.0, 26.0, 5.0, dim(PINK, a));
            s.fill(48.0, 142.0, 114.0 * a, 6.0, 3.0, c(PINK));
            s.arrow((190.0, 146.0), (236.0, 146.0), s.on(1.2, 0.5), 2.6, c(PINK));
            model(s, 246.0, 100.0, 120.0, 92.0, 1.0);
            for i in 0..3 {
                let y = 24.0 + i as f32 * 88.0;
                let k = s.on(2.0 + 0.5 * i as f32, 0.8);
                s.arrow((374.0, 146.0), (440.0, y + 40.0), k, 2.2, dim(PINK, 0.8));
                key(s, 456.0, y + 40.0, 44.0, GOLD, 1.0);
                door(s, 530.0, y, 58.0, 78.0, PINK, k);
            }
        }
        1 => {
            model(s, 40.0, 100.0, 130.0, 96.0, 1.0);
            for i in 0..3 {
                let y = 24.0 + i as f32 * 88.0;
                let mine = i == 0;
                let k = s.on(1.4 + 0.5 * i as f32, 0.8);
                let a = if mine { 1.0 } else { 1.0 - k };
                key(s, 270.0, y + 40.0 + if mine { 0.0 } else { 24.0 * k }, 60.0, GOLD, a);
                if mine {
                    s.arrow((180.0, 140.0), (256.0, y + 44.0), s.on(0.4, 0.6), 2.2, c(TEAL));
                    s.arrow((342.0, y + 40.0), (416.0, y + 40.0), k, 2.2, c(TEAL));
                } else {
                    s.dashed((180.0, 148.0), (416.0, y + 40.0), dim(PINK, 0.5 * k));
                }
                door(s, 430.0, y, 58.0, 78.0, if mine { TEAL } else { MUTED }, if mine { k } else { 0.0 });
                s.txt(560.0, y + 40.0, 130.0, &tr(RIGHTS[i]), 14.0, dim(if mine { TEAL } else { MUTED }, 1.0));
            }
        }
        _ => {
            // Steps run up to the limit; below, a person stands before the door.
            let stop = 14;
            let run = stepped(s, 0.22, stop + 1);
            for i in 0..20 {
                let x = 40.0 + i as f32 * 28.0;
                s.fill(x, 48.0, 22.0, 34.0, 4.0, if i < run { c(ORANGE) } else { white(0.08) });
            }
            let lx = 40.0 + stop as f32 * 28.0 - 3.0;
            s.line((lx, 36.0), (lx, 94.0), 3.6, c(PINK));
            s.txt(lx, 22.0, 240.0, &trf("limit: {} steps", &[&stop]), 14.5, c(PINK));
            model(s, 40.0, 154.0, 120.0, 90.0, 1.0);
            s.arrow((170.0, 200.0), (270.0, 200.0), s.on(2.0, 0.6), 2.4, white(0.6));
            let k = s.on(2.6, 0.5);
            s.person(320.0, 206.0, 40.0, GOLD, k);
            s.txt(320.0, 262.0, 230.0, &tr("May I delete this?"), 15.0, dim(GOLD, k));
            s.dashed((370.0, 200.0), (470.0, 200.0), dim(PINK, k));
            s.tick(420.0, 178.0, false, s.on(3.6, 0.4));
            door(s, 486.0, 146.0, 74.0, 104.0, MUTED, 0.0);
        }
    }
}

// ---- 26 speech and sound ----

/// The sound of the pictures: 240 ms at 8,000 measurements a second.
const RATE: f32 = 8000.0;
const SPAN: f32 = 240.0;
/// A sung sound that glides upwards, a hiss, and another low sound.
fn sound_of(i: usize) -> f32 {
    let t = i as f32 / RATE;
    let ms = t * 1000.0;
    let part = |a: f32, b: f32| (((ms - a) / 14.0).clamp(0.0, 1.0) * ((b - ms) / 14.0).clamp(0.0, 1.0)).max(0.0);
    let turns = TAU * (170.0 * t + 260.0 * t * t);
    let sung = (turns.sin() + 0.7 * (3.0 * turns).sin() + 0.5 * (6.0 * turns).sin() + 0.25 * (10.0 * turns).sin()) / 2.4;
    let hiss = (hash01(i as u32, 3) - 0.5) * 1.1 - (hash01(i as u32 - (i > 0) as u32, 3) - 0.5) * 1.1;
    let low = ((TAU * 130.0 * t).sin() + 0.6 * (TAU * 390.0 * t).sin()) / 1.6;
    sung * part(8.0, 110.0) + 0.5 * hiss * part(116.0, 164.0) + 0.9 * low * part(168.0, 236.0)
}
fn mel(f: f32) -> f32 {
    2595.0 * (1.0 + f / 700.0).log10()
}
fn hertz(m: f32) -> f32 {
    700.0 * (10f32.powf(m / 2595.0) - 1.0)
}
/// `n + 2` edges of `n` bands, evenly spaced on the mel scale, up to half the rate.
fn bands(n: usize) -> Vec<f32> {
    (0..n + 2).map(|i| hertz(mel(RATE / 2.0) * i as f32 / (n + 1) as f32)).collect()
}
/// Strength of each band in the slice around `mid` (ms) of `len` ms, in 0..1 of a 50 dB range.
fn column(wave: &[f32], mid: f32, len: f32, edges: &[f32]) -> Vec<f32> {
    let m = (len * RATE / 1000.0) as usize;
    let from = ((mid - len / 2.0) * RATE / 1000.0) as isize;
    let cut: Vec<f32> = (0..m).map(|i| {
        let j = from + i as isize;
        let v = if j >= 0 { wave.get(j as usize).copied().unwrap_or(0.0) } else { 0.0 };
        v * (0.5 - 0.5 * (TAU * i as f32 / m as f32).cos())
    }).collect();
    edges[1..edges.len() - 1].iter().map(|f| {
        // Goertzel: the strength of one frequency.
        let k = 2.0 * (TAU * f / RATE).cos();
        let (mut a, mut b) = (0.0f32, 0.0f32);
        for v in &cut {
            (a, b) = (v + k * a - b, a);
        }
        let power = (a * a + b * b - k * a * b).max(0.0) / (m * m) as f32 * 16.0;
        ((10.0 * (power + 1e-7).log10() + 44.0) / 44.0).clamp(0.0, 1.0)
    }).collect()
}

fn sound_slices(s: &mut Stage) {
    if s.n == 2 && !s.hands {
        // Even steps for the ear, on top; where they lie among the tones, below.
        let e = bands(12);
        let (x, w) = (44.0, 552.0);
        s.txt(320.0, 20.0, 560.0, &tr("even steps for the ear"), 15.0, c(TEAL));
        s.line((x, 46.0), (x + w, 46.0), 1.6, white(0.3));
        s.line((x, 250.0), (x + w, 250.0), 1.6, white(0.3));
        for i in 1..13 {
            let k = s.on(0.4 + 0.18 * i as f32, 0.6);
            let top = x + w * i as f32 / 13.0;
            let px = |f: f32| x + w * f / (RATE / 2.0);
            let col = c(TEAL).mix(c(ORANGE), 1.0 - (i as f32 - 1.0) / 11.0);
            s.dot(top, 46.0, 5.0, col);
            s.line((top, 52.0), (lerp(top, px(e[i]), k), lerp(52.0, 148.0, k)), 1.6, col.with_alpha(0.6));
            let tri = [(px(e[i - 1]), 250.0), (px(e[i]), lerp(250.0, 154.0, k)), (px(e[i + 1]), 250.0)];
            s.under(&tri, 250.0, col.with_alpha(0.2 * k));
            s.poly(&tri, 2.0, col.with_alpha(k));
        }
        s.mono(56.0, 272.0, 60.0, "0 Hz", 13.0, c(MUTED));
        s.mono(574.0, 272.0, 80.0, "4000 Hz", 13.0, c(MUTED));
        s.txt(315.0, 272.0, 380.0, &tr("low tones left, high tones right"), 14.0, c(MUTED));
        return;
    }
    let (len, step) = if s.hands {
        (s.slider(0, 2, &tr("Length of a slice"), &format!("{} ms", n0(s.v[0])), 10.0, 60.0).round(), s.slider(1, 2, &tr("Step to the next"), &format!("{} ms", n0(s.v[1])), 5.0, 30.0).round())
    } else {
        (25.0, 10.0)
    };
    let wave: Vec<f32> = (0..(SPAN * RATE / 1000.0) as usize).map(sound_of).collect();
    let (x, w) = (76.0, 536.0);
    let px = |ms: f32| x + w * ms / SPAN;
    let draw = |s: &mut Stage, y: f32, h: f32| {
        let pts: Vec<(f32, f32)> = wave.iter().enumerate().step_by(2).map(|(i, v)| (x + w * i as f32 / wave.len() as f32, y - v * h)).collect();
        s.poly(&pts, 1.3, c(TEAL));
    };
    if s.n == 0 && !s.hands {
        draw(s, 84.0, 54.0);
        for i in 0..7 {
            let k = s.on(1.0 + 0.5 * i as f32, 0.6);
            let a = 40.0 + i as f32 * step;
            let y = 160.0 + (i % 4) as f32 * 26.0;
            let col = HUES[i % 6];
            s.fill(px(a), 24.0, w * len / SPAN, 120.0, 4.0, dim(col, 0.10 * k));
            s.fill(px(a), y, w * len / SPAN * k, 14.0, 7.0, dim(col, 0.85 * k));
        }
        s.txt(px(40.0 + 30.0 + 60.0) + 90.0, 212.0, 210.0, &trf("{} ms each", &[&n0(len)]), 16.0, dim(INK, s.on(2.0, 0.5)));
        return;
    }
    let n = 20;
    let e = bands(n);
    let cols = (SPAN / step).floor() as usize;
    let live = s.n == 1 && !s.hands;
    let now = if live { ((s.turn(7.0) * 1.15).min(0.999) * cols as f32) as usize } else { cols };
    draw(s, 50.0, 36.0);
    let cw = w / cols as f32;
    let (y, h) = (104.0, 144.0);
    s.fill(x, y, w, h, 3.0, c(PANEL));
    for i in 0..cols.min(now + 1) {
        let v = column(&wave, (i as f32 + 0.5) * SPAN / cols as f32, len, &e);
        for (j, q) in v.iter().enumerate() {
            s.fill(x + i as f32 * cw, y + h - (j + 1) as f32 * h / n as f32, cw + 0.3, h / n as f32 + 0.3, 0.0, c(ORANGE).mix(c(PANEL), 1.0 - q));
        }
    }
    let at = if live { now } else { cols / 3 };
    let mid = (at as f32 + 0.5) * SPAN / cols as f32;
    let (a, b) = (px((mid - len / 2.0).max(0.0)), px((mid + len / 2.0).min(SPAN)));
    s.fill(a, 10.0, b - a, 80.0, 4.0, dim(GOLD, 0.2));
    s.frame(a, 10.0, b - a, 80.0, 4.0, c(GOLD));
    let cx = x + (at as f32 + 0.5) * cw;
    s.arrow((cx, 91.0), (cx, 103.0), 1.0, 1.8, c(GOLD));
    s.frame(cx - cw / 2.0 - 1.0, y - 1.0, cw + 2.0, h + 2.0, 2.0, c(GOLD));
    s.txt(36.0, 114.0, 70.0, &tr("high"), 12.0, c(MUTED));
    s.txt(36.0, 240.0, 70.0, &tr("low"), 12.0, c(MUTED));
    if s.hands {
        // Eighty bands, as many speech models use.
        let per = 1000.0 / step;
        s.txt(320.0, 274.0, 580.0, &trf("tones about {} Hz apart can be told apart", &[&n0(1000.0 / len)]), 14.5, c(MUTED));
        s.result = trf("{} columns × 80 bands = {} numbers a second", &[&n0(per), &thousands((per * 80.0).round() as u64)]);
    } else {
        s.txt(320.0, 274.0, 500.0, &tr("each slice becomes one column"), 14.5, c(MUTED));
    }
}

/// What a model guessed, slice by slice; "-" is the blank.
const GUESSES: [&str; 4] = ["hh-e-ll-l-oo", "bb-oo-o--kk", "ss-uuu-nnn-", "hh-ee-lll-oo"];
/// Equal neighbours joined: (letter, first slice, slice after the last).
fn join_runs(g: &[char]) -> Vec<(char, usize, usize)> {
    let mut v: Vec<(char, usize, usize)> = Vec::new();
    for (i, x) in g.iter().enumerate() {
        match v.last_mut() {
            Some(l) if l.0 == *x => l.2 = i + 1,
            _ => v.push((*x, i, i + 1)),
        }
    }
    v
}
/// The word: what repeats is joined, then the blanks go.
fn cleaned(g: &str) -> String {
    let g: Vec<char> = g.chars().collect();
    join_runs(&g).iter().filter(|x| x.0 != '-').map(|x| x.0).collect()
}
/// Guesses as cells of `w` from `x`; letters teal, blanks grey.
fn guess_row(s: &mut Stage, g: &[char], x: f32, y: f32, w: f32, upto: f32) {
    for (i, l) in g.iter().enumerate() {
        let a = (upto - i as f32).clamp(0.0, 1.0);
        let blank = *l == '-';
        s.fill(x + i as f32 * w + 2.0, y, w - 4.0, 38.0, 6.0, if blank { white(0.06 * a) } else { dim(TEAL, 0.28 * a) });
        s.mono(x + (i as f32 + 0.5) * w, y + 19.0, w - 6.0, &l.to_string(), 19.0, dim(if blank { MUTED } else { INK }, a));
    }
}

fn speech_to_text(s: &mut Stage) {
    if s.n == 1 && !s.hands {
        // With the blank, and without it.
        for (r, g) in ["ll-l", "llll"].iter().enumerate() {
            let y = 50.0 + r as f32 * 122.0;
            let g: Vec<char> = g.chars().collect();
            let base = 0.4 + 2.4 * r as f32;
            let up = if s.t > base { (s.t - base) * 3.0 } else { 0.0 };
            guess_row(s, &g, 60.0, y, 56.0, up);
            if r == 0 {
                s.frame(60.0 + 2.0 * 56.0, y - 3.0, 56.0, 44.0, 7.0, dim(GOLD, s.on(1.4, 0.4)));
                s.txt(172.0, y + 60.0, 230.0, &tr("the blank keeps them apart"), 14.0, dim(GOLD, s.on(1.6, 0.4)));
            }
            let k = s.on(base + 1.4, 0.5);
            s.arrow((304.0, y + 19.0), (384.0, y + 19.0), k, 2.4, white(0.6));
            let out = cleaned(&g.iter().collect::<String>());
            for (i, l) in out.chars().enumerate() {
                let x = 408.0 + i as f32 * 62.0;
                s.card(x, y - 5.0, 54.0, 48.0, ORANGE, k);
                s.mono(x + 27.0, y + 19.0, 50.0, &l.to_string(), 24.0, dim(INK, k));
            }
        }
        return;
    }
    let (q, read) = if s.hands {
        let q = s.pick(0, 2, &tr("Guesses"), &n0(s.v[0] + 1.0), 3);
        (q, s.pick(1, 2, &tr("Slices read"), &n0(s.v[1]), 12))
    } else {
        (0, 12)
    };
    let g: Vec<char> = GUESSES[q].chars().collect();
    let read = read.min(g.len());
    let w = 46.0;
    let x = 320.0 - w * g.len() as f32 / 2.0;
    let upto = if s.hands { read as f32 } else if s.n == 0 { (s.t - 0.6).max(0.0) * 2.2 } else { 12.0 };
    let (wy, gy) = if s.n == 0 && !s.hands { (96.0, 190.0) } else { (34.0, 70.0) };
    let wh = if s.n == 0 && !s.hands { 50.0 } else { 22.0 };
    for i in 0..g.len() * 8 {
        let l = g[i / 8];
        let loud = if l == '-' { 0.12 } else { 0.45 + 0.55 * hash01(i as u32, 6) };
        let lit = (i / 8) as f32 <= upto - 0.5;
        s.fill(x + i as f32 * w / 8.0 + 1.0, wy - loud * wh, 3.4, 2.0 * loud * wh, 1.7, if lit { c(TEAL) } else { dim(TEAL, 0.3) });
    }
    guess_row(s, &g, x, gy, w, upto);
    if s.n == 0 && !s.hands {
        let i = upto.min(g.len() as f32 - 1.0).floor();
        s.frame(x + i * w, wy - wh - 10.0, w, wh * 2.0 + 20.0, 6.0, c(GOLD));
        s.arrow((x + (i + 0.5) * w, wy + wh + 14.0), (x + (i + 0.5) * w, gy - 4.0), 1.0, 2.2, c(GOLD));
        s.txt(320.0, 256.0, 560.0, &tr("one guess for each slice"), 15.0, c(MUTED));
        return;
    }
    let runs = join_runs(&g[..read]);
    let (a, b) = (s.on(0.8, 0.8), s.on(2.6, 0.8));
    for (l, from, to) in &runs {
        let (gx, gw) = (x + *from as f32 * w + 2.0, (to - from) as f32 * w - 4.0);
        let blank = *l == '-';
        let mid = gx + gw / 2.0;
        s.line((mid, 112.0), (mid, 128.0), 1.6, dim(MUTED, 0.6 * a));
        if blank {
            s.frame(gx, 132.0, gw, 38.0, 6.0, dim(MUTED, 0.4 * a));
            s.line((gx + 6.0, 164.0), (gx + gw - 6.0, 138.0), 2.0, dim(PINK, b));
        } else {
            s.fill(gx, 132.0, gw, 38.0, 6.0, dim(ORANGE, 0.3 * a));
        }
        s.mono(mid, 151.0, gw, &l.to_string(), 19.0, dim(if blank { MUTED } else { INK }, a));
    }
    let word: Vec<(char, f32)> = runs.iter().filter(|r| r.0 != '-').map(|r| (r.0, x + (r.1 + r.2) as f32 * w / 2.0)).collect();
    for (i, (l, from)) in word.iter().enumerate() {
        let to = 320.0 + (i as f32 - (word.len() as f32 - 1.0) / 2.0) * 58.0;
        let cx = lerp(*from, to, b);
        s.card(cx - 25.0, 216.0, 50.0, 56.0, GOLD, b);
        s.mono(cx, 244.0, 46.0, &l.to_string(), 30.0, dim(INK, b));
        s.line((*from, 172.0), (to, 214.0), 1.4, dim(GOLD, 0.35 * b));
    }
    let got: String = word.iter().map(|x| x.0).collect();
    s.result = if got.is_empty() { tr("Nothing has been read yet") } else if q == 3 && read == g.len() { trf("“{}”: with no blank between them, two l became one", &[&got]) } else { trf("After {} slices: “{}”", &[&read, &got]) };
}

/// The words of the picture; the first five were said.
const LIST: [&str; 9] = [mark("cake"), mark("without any"), mark("nuts"), mark("and"), mark("milk"), mark("fruit"), mark("cold"), mark("bread"), mark("tea")];
const SAID: [usize; 5] = [0, 1, 2, 3, 4];
const WROTE: [&[usize]; 6] = [&[0, 1, 2, 3, 4], &[0, 1, 5, 3, 4], &[0, 2, 3, 4], &[0, 1, 2, 3, 6, 4], &[7, 2, 3, 8], &[7, 1, 3, 6, 4]];
/// The cheapest way from what was said to what was written: pairs of words (`None` is a gap).
fn line_up(a: &[usize], b: &[usize]) -> Vec<(Option<usize>, Option<usize>)> {
    let w = b.len() + 1;
    let mut d = vec![0usize; (a.len() + 1) * w];
    for i in 0..=a.len() {
        for j in 0..=b.len() {
            d[i * w + j] = if i == 0 { j } else if j == 0 { i } else {
                (d[(i - 1) * w + j - 1] + usize::from(a[i - 1] != b[j - 1])).min(d[(i - 1) * w + j] + 1).min(d[i * w + j - 1] + 1)
            };
        }
    }
    let (mut i, mut j, mut out) = (a.len(), b.len(), Vec::new());
    while i > 0 || j > 0 {
        let here = d[i * w + j];
        let same = i > 0 && j > 0 && a[i - 1] == b[j - 1];
        // Of two ways that cost the same, the one that keeps more words.
        if same && here == d[(i - 1) * w + j - 1] {
            (i, j) = (i - 1, j - 1);
            out.push((Some(a[i]), Some(b[j])));
        } else if i > 0 && here == d[(i - 1) * w + j] + 1 {
            i -= 1;
            out.push((Some(a[i]), None));
        } else if j > 0 && here == d[i * w + j - 1] + 1 {
            j -= 1;
            out.push((None, Some(b[j])));
        } else {
            (i, j) = (i - 1, j - 1);
            out.push((Some(a[i]), Some(b[j])));
        }
    }
    out.reverse();
    out
}
/// Words swapped, missing and added.
fn mistakes(v: &[(Option<usize>, Option<usize>)]) -> [usize; 3] {
    let count = |f: fn(&(Option<usize>, Option<usize>)) -> bool| v.iter().filter(|x| f(x)).count();
    [count(|x| x.0.is_some() && x.1.is_some() && x.0 != x.1), count(|x| x.1.is_none()), count(|x| x.0.is_none())]
}
const KINDS: [(&str, u32); 3] = [(mark("swapped"), ORANGE), (mark("missing"), PINK), (mark("added"), PURPLE)];

/// The two sentences, one above the other, mistakes in colour.
fn sentences(s: &mut Stage, v: &[(Option<usize>, Option<usize>)], y: f32, gap: f32, start: f32, named: bool) {
    let m = v.len();
    let w = (584.0 / m as f32 - 8.0).min(104.0);
    for (i, p) in v.iter().enumerate() {
        let x = along(s, i, m, 28.0, 612.0);
        let a = s.on(start + 0.15 * i as f32, 0.4);
        let e = s.on(start + 1.2 + 0.4 * i as f32, 0.4);
        let kind = match p { (Some(q), Some(r)) if q == r => None, (Some(_), Some(_)) => Some(0), (Some(_), None) => Some(1), _ => Some(2) };
        if let Some(q) = p.0 {
            s.chip(x, y, w, &tr(LIST[q]), TEAL, a);
        } else {
            s.dashed((x - w / 2.0, y), (x + w / 2.0, y), dim(PURPLE, 0.6 * e));
        }
        let col = kind.map_or(BLUE, |k| KINDS[k].1);
        s.line((x, y + 16.0), (x, y + gap - 16.0), 1.8, dim(if kind.is_some() { col } else { INK }, if kind.is_some() { e } else { 0.25 * a }));
        if let Some(q) = p.1 {
            s.chip(x, y + gap, w, &tr(LIST[q]), col, a);
        } else {
            s.dashed((x - w / 2.0, y + gap), (x + w / 2.0, y + gap), dim(PINK, 0.7 * e));
        }
        if let (Some(k), true) = (kind, named) {
            s.txt(x, y + gap + 28.0, w + 6.0, &tr(KINDS[k].0), 13.5, dim(col, e));
        }
    }
}

fn word_errors(s: &mut Stage) {
    if s.n == 2 && !s.hands {
        for (r, i) in [3usize, 2].iter().enumerate() {
            let v = line_up(&SAID, WROTE[*i]);
            let y = 40.0 + r as f32 * 142.0;
            sentences(s, &v, y, 50.0, 0.2 + 2.2 * r as f32, false);
            let k = s.on(1.8 + 2.2 * r as f32, 0.5);
            let wrong: usize = mistakes(&v).iter().sum();
            s.mono(170.0, y + 86.0, 200.0, &format!("{wrong} ÷ 5 = {}", pct(wrong as f32 / 5.0)), 16.0, dim(INK, k));
            s.txt(440.0, y + 86.0, 310.0, &if r == 0 { tr("the meaning is the same") } else { tr("the meaning is the opposite") }, 15.0, dim(if r == 0 { TEAL } else { PINK }, k));
        }
        return;
    }
    let i = if s.hands { s.pick(0, 1, &tr("What the model wrote"), &n0(s.v[0] + 1.0), 5) } else { 5 };
    let v = line_up(&SAID, WROTE[i]);
    let m = mistakes(&v);
    let wrong: usize = m.iter().sum();
    let rate = wrong as f32 / SAID.len() as f32;
    let first = s.n == 0 && !s.hands;
    let (y, gap) = if first { (106.0, 84.0) } else { (56.0, 66.0) };
    s.txt(320.0, y - 32.0, 560.0, &tr("said"), 14.0, c(TEAL));
    sentences(s, &v, y, gap, if first { 0.3 } else { -3.0 }, true);
    if !first {
        for (k, (name, col)) in KINDS.iter().enumerate() {
            let x = 76.0 + k as f32 * 112.0;
            let a = s.on(0.5 + 0.6 * k as f32, 0.5);
            s.card(x - 50.0, 190.0, 100.0, 78.0, *col, a);
            s.mono(x, 216.0, 80.0, &m[k].to_string(), 24.0, dim(INK, a));
            s.txt(x, 248.0, 94.0, &tr(name), 13.0, dim(*col, a));
        }
        let a = s.on(2.6, 0.6);
        s.mono(496.0, 210.0, 240.0, &format!("{wrong} ÷ {}", SAID.len()), 22.0, dim(MUTED, a));
        s.mono(496.0, 250.0, 240.0, &pct(rate), 34.0, dim(if wrong == 0 { TEAL } else { GOLD }, a));
    }
    s.result = trf("{} swapped, {} missing, {} added: word error rate {}", &[&m[0], &m[1], &m[2], &pct(rate)]);
}

/// Four sounds: how long each lasts (ms), and the height of the voice at its start.
const TONES: [(&str, f32, f32); 4] = [("h", 70.0, 1.0), ("e", 90.0, 1.18), ("l", 80.0, 1.24), ("o", 220.0, 1.08)];
/// Height of the voice (times its middle) at the share `u` of the word: it rises, then falls.
fn melody(u: f32) -> f32 {
    let all: f32 = TONES.iter().map(|t| t.1).sum();
    let mut at = u.clamp(0.0, 1.0) * all;
    for (i, t) in TONES.iter().enumerate() {
        if at <= t.1 || i == 3 {
            return lerp(t.2, TONES.get(i + 1).map_or(0.78, |x| x.2), soft((at / t.1).min(1.0)));
        }
        at -= t.1;
    }
    1.0
}
/// Length in ms at `speed`, and the mean number of waves a second at the height `hz`.
fn spoken(speed: f32, hz: f32) -> (f32, f32) {
    (TONES.iter().map(|t| t.1).sum::<f32>() / speed, (0..200).map(|i| melody((i as f32 + 0.5) / 200.0)).sum::<f32>() / 200.0 * hz)
}
/// The four sounds as cells as wide as they are long; returns the width.
fn sounds(s: &mut Stage, x: f32, y: f32, per: f32, k: f32) -> f32 {
    let mut at = x;
    for (i, (w, ms, _)) in TONES.iter().enumerate() {
        let cw = lerp(92.0, ms * per, k);
        s.card(at, y, cw - 4.0, 38.0, HUES[i], 1.0);
        s.mono(at + cw / 2.0 - 2.0, y + 19.0, cw - 8.0, w, 18.0, c(INK));
        at += cw;
    }
    at - x
}

fn text_to_speech(s: &mut Stage) {
    if s.n == 0 && !s.hands {
        // Five letters, four sounds.
        for (i, l) in ["h", "e", "l", "l", "o"].iter().enumerate() {
            let x = 128.0 + i as f32 * 96.0;
            let a = s.on(0.2 + 0.15 * i as f32, 0.4);
            s.fill(x - 34.0, 40.0, 68.0, 60.0, 8.0, dim(BLUE, 0.25 * a));
            s.mono(x, 70.0, 60.0, l, 30.0, dim(INK, a));
            let to = [0usize, 1, 2, 2, 3][i];
            let tx = 176.0 + to as f32 * 96.0;
            let k = s.on(1.4 + 0.3 * i as f32, 0.6);
            s.arrow((x, 106.0), (tx, 172.0), k, 2.0, dim(HUES[to], 0.8));
        }
        for (i, t) in TONES.iter().enumerate() {
            let x = 176.0 + i as f32 * 96.0;
            let a = s.on(1.9 + 0.35 * i as f32, 0.5);
            s.card(x - 40.0, 180.0, 80.0, 60.0, HUES[i], a);
            s.mono(x, 210.0, 70.0, t.0, 28.0, dim(INK, a));
        }
        s.txt(320.0, 18.0, 300.0, &tr("letters"), 14.5, c(BLUE));
        s.txt(320.0, 264.0, 300.0, &tr("sounds"), 14.5, c(ORANGE));
        return;
    }
    let (speed, hz) = if s.hands {
        ((s.slider(0, 2, &tr("Speed"), &format!("× {}", n1(s.v[0])), 0.7, 1.6) * 10.0).round() / 10.0, s.slider(1, 2, &tr("Height of the voice"), &format!("{} Hz", n0(s.v[1])), 80.0, 280.0).round())
    } else {
        (1.0, 120.0)
    };
    let (ms, waves) = spoken(speed, hz);
    // Room for the slowest: 660 ms.
    let per = 540.0 / 660.0 / speed;
    let (all, x) = (ms * speed, 60.0);
    let w = all * per;
    let spread = if s.n == 1 && !s.hands { s.on(0.6, 1.2) } else { 1.0 };
    let wave_only = s.n == 2 && !s.hands;
    s.txt(28.0, 35.0, 50.0, &tr("time"), 12.0, c(MUTED));
    s.txt(28.0, 118.0, 50.0, &tr("pitch"), 12.0, c(MUTED));
    sounds(s, x, 16.0, per, spread);
    let pts: Vec<(f32, f32)> = (0..=80).map(|i| i as f32 / 80.0).map(|u| (x + u * w, 174.0 - (melody(u) * hz / 58.0).log2() / 2.6 * 112.0)).collect();
    s.line((x, 176.0), (600.0, 176.0), 1.0, white(0.18));
    let k = if s.n == 1 && !s.hands { s.on(2.0, 1.8) } else { 1.0 };
    if k > 0.99 {
        s.under(&pts, 176.0, dim(GOLD, 0.12));
    }
    s.grow(&pts, k, 3.4, c(GOLD));
    if s.n == 1 && !s.hands {
        let mut at = x;
        for t in TONES {
            at += t.1 * per;
            s.dashed((at - 2.0, 58.0), (at - 2.0, 176.0), white(0.14));
        }
        s.txt(320.0, 226.0, 560.0, &tr("long and short, up and down: the melody"), 16.0, dim(GOLD, s.on(3.4, 0.6)));
        return;
    }
    let mut turns = 0.0;
    let m = 1400;
    let line: Vec<(f32, f32)> = (0..=m).map(|i| {
        let u = i as f32 / m as f32;
        turns += TAU * melody(u) * hz * ms / 1000.0 / m as f32;
        let loud = (0.35 + 0.65 * (u * 3.0).min(1.0)) * ((1.0 - u) * 5.0).min(1.0);
        (x + u * w, 234.0 - loud * 34.0 * (turns.sin() + 0.35 * (2.0 * turns).sin()) / 1.2)
    }).collect();
    let g = if wave_only { s.on(0.8, 3.0) } else { 1.0 };
    s.grow(&line, g, 1.5, c(TEAL));
    if wave_only {
        let e = x + w * g;
        s.line((e, 196.0), (e, 272.0), 2.0, dim(INK, 0.6));
        s.fill(522.0, 222.0, 16.0, 24.0, 3.0, c(TEAL));
        for (i, r) in [18.0, 30.0, 42.0].iter().enumerate() {
            let a = (s.turn(1.2) * 3.0 - i as f32).clamp(0.0, 1.0) * s.on(1.0, 0.4);
            let arc: Vec<(f32, f32)> = (0..=12).map(|j| (j as f32 / 12.0 - 0.5) * 1.6).map(|q| (536.0 + r * q.cos(), 234.0 + r * q.sin())).collect();
            s.poly(&arc, 2.6, dim(TEAL, a));
        }
    } else {
        s.txt(320.0, 286.0, 560.0, &trf("the wave: {} swings in all", &[&n0(waves * ms / 1000.0)]), 13.0, c(MUTED));
    }
    s.result = trf("{} ms long, about {} waves a second", &[&n0(ms), &n0(waves)]);
}

/// Three known voices on the map.
const OWNERS: [(f32, f32, u32); 3] = [(130.0, 92.0, TEAL), (316.0, 84.0, ORANGE), (232.0, 214.0, PURPLE)];
/// Recording `k` of voice `i`.
fn take(i: usize, k: usize) -> (f32, f32) {
    let (x, y, _) = OWNERS[i];
    (x + (hash01(k as u32, 60 + i as u32) - 0.5) * 58.0, y + (hash01(k as u32, 70 + i as u32) - 0.5) * 50.0)
}
/// The middle of the five recordings of a voice.
fn centre(i: usize) -> (f32, f32) {
    let p: Vec<_> = (0..5).map(|k| take(i, k)).collect();
    (p.iter().map(|q| q.0).sum::<f32>() / 5.0, p.iter().map(|q| q.1).sum::<f32>() / 5.0)
}
fn apart(a: (f32, f32), b: (f32, f32)) -> f32 {
    ((a.0 - b.0).powi(2) + (a.1 - b.1).powi(2)).sqrt()
}
/// A short sound as bars.
fn murmur(s: &mut Stage, x: f32, y: f32, w: f32, col: u32, seed: u32, a: f32) {
    for i in 0..14u32 {
        let h = 5.0 + 23.0 * hash01(i, seed);
        s.fill(x + i as f32 * w / 14.0, y - h / 2.0, w / 24.0, h, 2.0, dim(col, a));
    }
}

fn voices(s: &mut Stage) {
    if s.n == 2 && !s.hands {
        let (a, b, d) = (s.on(0.2, 0.5), s.on(1.2, 0.6), s.on(2.6, 0.6));
        s.person(80.0, 112.0, 44.0, TEAL, a);
        s.arrow((124.0, 106.0), (164.0, 106.0), b, 2.2, white(0.55));
        s.dot(208.0, 106.0, 34.0, white(0.04));
        s.ring(208.0, 106.0, 34.0, 1.4, dim(TEAL, b));
        s.dot(216.0, 98.0, 8.0, dim(TEAL, b));
        s.arrow((252.0, 106.0), (292.0, 106.0), b, 2.2, white(0.55));
        model(s, 302.0, 62.0, 116.0, 88.0, b);
        s.arrow((428.0, 106.0), (468.0, 106.0), d, 2.2, white(0.55));
        murmur(s, 480.0, 106.0, 130.0, TEAL, 5, d * (0.75 + 0.25 * s.beat(1.0)));
        let k = s.on(3.6, 0.7);
        s.card(100.0, 202.0, 440.0, 60.0, GOLD, k);
        s.person(140.0, 236.0, 24.0, GOLD, k);
        s.txt(330.0, 232.0, 320.0, &tr("May I use your voice?"), 18.0, dim(INK, k));
        s.line((80.0, 146.0), (80.0, lerp(146.0, 232.0, k)), 2.2, dim(GOLD, k));
        s.line((80.0, 232.0), (lerp(80.0, 98.0, k), 232.0), 2.2, dim(GOLD, k));
        return;
    }
    let (new, limit) = if s.hands {
        let limit = s.slider(2, 1, &tr("Limit"), &n0(s.v[2]), 10.0, 160.0).round();
        ((s.v[0].clamp(46.0, 414.0), s.v[1].clamp(32.0, 254.0)), limit)
    } else {
        let k = s.on(0.8, 2.0);
        ((lerp(390.0, 148.0, k), lerp(236.0, 112.0, k)), 60.0)
    };
    s.fill(30.0, 16.0, 400.0, 254.0, 12.0, white(0.03));
    s.frame(30.0, 16.0, 400.0, 254.0, 12.0, white(0.16));
    let first = s.n == 0 && !s.hands;
    let far: Vec<f32> = (0..3).map(|i| apart(new, centre(i))).collect();
    let near = (0..3).min_by(|a, b| far[*a].total_cmp(&far[*b])).unwrap_or(0);
    for (i, (_, _, col)) in OWNERS.iter().enumerate() {
        let m = centre(i);
        if !first {
            // The limit, kept inside the map.
            let pts: Vec<(f32, f32)> = (0..=72).map(|j| j as f32 / 72.0 * TAU).map(|q| ((m.0 + limit * q.cos()).clamp(31.0, 429.0), (m.1 + limit * q.sin()).clamp(17.0, 269.0))).collect();
            s.poly(&pts, 1.6, dim(*col, if i == near { 0.8 } else { 0.25 }));
        }
        for k in 0..5 {
            let p = take(i, k);
            let e = if first { s.on(0.4 + 1.3 * i as f32 + 0.22 * k as f32, 0.8) } else { 1.0 };
            let from = (470.0, 60.0 + i as f32 * 84.0);
            s.dot(lerp(from.0, p.0, e), lerp(from.1, p.1, e), 6.5, dim(*col, if e > 0.0 { 0.9 } else { 0.0 }));
        }
        let y = 60.0 + i as f32 * 84.0;
        s.person(470.0, y, 24.0, *col, 1.0);
        s.mono(470.0, y + 28.0, 30.0, ["A", "B", "C"][i], 13.0, c(MUTED));
        if first {
            murmur(s, 506.0, y, 104.0, *col, 40 + i as u32, 0.5 + 0.5 * s.on(0.3 + 1.3 * i as f32, 0.4));
        } else {
            // Its distance as a bar, and the limit as a mark.
            let ok = i == near && far[i] <= limit;
            s.fill(504.0, y - 6.0, 108.0, 12.0, 6.0, white(0.07));
            s.fill(504.0, y - 6.0, 108.0 * (far[i] / 400.0).min(1.0), 12.0, 6.0, dim(*col, if i == near { 1.0 } else { 0.45 }));
            s.line((504.0 + 108.0 * limit / 400.0, y - 13.0), (504.0 + 108.0 * limit / 400.0, y + 13.0), 2.4, c(GOLD));
            s.mono(546.0, y + 26.0, 56.0, &n0(far[i]), 13.0, c(if i == near { INK } else { MUTED }));
            if ok {
                s.tick(596.0, y + 26.0, true, if s.hands { 1.0 } else { s.on(2.8, 0.4) });
            }
        }
    }
    if first {
        return;
    }
    s.dashed(new, centre(near), dim(GOLD, 0.8));
    if s.hands {
        s.drag(0, (46.0, 32.0), (414.0, 254.0), GOLD);
    } else {
        s.dot(new.0, new.1, 8.0, c(GOLD));
        s.dot(new.0, new.1, 3.0, c(INK));
    }
    let name = ["A", "B", "C"][near];
    let open = far.iter().filter(|d| **d <= limit).count();
    s.result = if open > 1 { trf("Distance to {}: {}. But {} voices are inside the limit: it is too wide", &[&name, &n0(far[near]), &open]) } else if open == 1 { trf("Distance to {}: {}. Inside the limit: the same person", &[&name, &n0(far[near])]) } else { trf("Distance to {}: {}. Outside the limit: nobody we know", &[&name, &n0(far[near])]) };
}

pub const DRILLS: &[Drill] = &[
    drill!("piece-count", "chunks", "Each new piece starts size − overlap words later. Take the overlap off the text, then divide.", |d| {
        let (size, over, k) = (d.of(&[100.0, 200.0, 300.0]), d.of(&[20.0, 40.0, 50.0]), d.f(3, 12));
        let words = over + k * (size - over);
        exact(trf("A text has {} words. Pieces are {} words long and share {} words with the next one. How many pieces are there?", &[&n(words), &n(size), &n(over)]), k, format!("({} − {}) ÷ ({} − {})", n(words), n(over), n(size), n(over)))
    }),
    drill!("two-lists", "hybrid", "Add 1 ÷ (60 + place) for both lists. High in both beats first in only one.", |d| {
        let (a, far) = (d.int(2, 4), d.int(20, 40));
        let score = |x: i64, y: i64| 1.0 / (60.0 + x as f64) + 1.0 / (60.0 + y as f64);
        let (p, q, r) = ((a, a + 1), (1, far), (far - 5, far + 3));
        choice(d, trf("Places in the two lists: page A {} and {}, page B {} and {}, page C {} and {}. Which page wins after joining?", &[&p.0, &p.1, &q.0, &q.1, &r.0, &r.1]), "A".into(), ["B".into(), "C".into()], format!("{:.4} > {:.4} > {:.4}", score(p.0, p.1), score(q.0, q.1), score(r.0, r.1)))
    }),
    drill!("look-time", "rerank", "Pages × thousandths of a second for each, divided by 1,000.", |d| {
        let (p, ms) = (d.of(&[20.0, 50.0, 100.0, 200.0]), d.of(&[10.0, 20.0, 30.0, 50.0]));
        exact(trf("The careful model needs {} thousandths of a second for a page. How many seconds does it need for {} pages?", &[&n(ms), &n(p)]), p * ms / 1000.0, format!("{} × {} ÷ 1000", n(p), n(ms)))
    }),
    drill!("found-and-used", "rag-test", "Multiply the two shares: the page must be found, and then followed.", |d| {
        let (f, u) = (10.0 * d.f(5, 10), 10.0 * d.f(5, 9));
        exact(trf("The right page is found for {}% of the questions. {}% of those answers follow the page. How many % are right in the end?", &[&n(f), &n(u)]), f * u / 100.0, format!("{} × {} ÷ 100", n(f), n(u)))
    }),
    drill!("all-steps", "planning", "Multiply the chance of one step by itself, once for each step.", |d| {
        let (p, k) = (d.of(&[0.9, 0.8, 0.7, 0.5]), d.int(2, 3));
        let v = vec![n(p); k as usize].join(" × ");
        exact(trf("Each step is right {}% of the time. How often are {} steps in a row all right, in %?", &[&n(100.0 * p), &k]), 100.0 * p.powi(k as i32), format!("{v} × 100"))
    }),
    drill!("numbers-a-second", "sound-slices", "1,000 ÷ step gives the columns in a second. Times the bands.", |d| {
        let (step, b) = (d.of(&[5.0, 8.0, 10.0, 20.0]), d.of(&[40.0, 80.0, 128.0]));
        exact(trf("A new slice starts every {} thousandths of a second, and each has {} bands. How many numbers is that in a second?", &[&n(step), &n(b)]), 1000.0 / step * b, format!("1000 ÷ {} × {}", n(step), n(b)))
    }),
    drill!("clean-up", "speech-to-text", "Join equal neighbours first, then take out the blanks.", |d| {
        let g = d.of(&["hh-e-ll-l-oo", "bb-oo-o-kk", "ss-oo-o-nn", "ff-ee-e-tt", "aa-p-pp-ll-e", "b-e-ll-ll"]);
        let bare: String = g.chars().filter(|x| *x != '-').collect();
        let right = cleaned(g);
        let short = cleaned(&bare);
        choice(d, trf("The model guessed {}, where - is the blank. Which word is it?", &[&g]), right.clone(), [bare, short], format!("{g} → {right}"))
    }),
    drill!("error-rate", "word-errors", "(Swapped + missing + added) ÷ words said.", |d| {
        let (w, a, b, z) = (d.of(&[20.0, 25.0, 50.0]), d.f(1, 3), d.f(0, 3), d.f(0, 2));
        exact(trf("{} words were said. {} were swapped, {} are missing, {} were added. What is the word error rate in %?", &[&n(w), &n(a), &n(b), &n(z)]), 100.0 * (a + b + z) / w, format!("({} + {} + {}) ÷ {} × 100", n(a), n(b), n(z), n(w)))
    }),
    drill!("swings", "text-to-speech", "Waves in a second × seconds.", |d| {
        let (hz, t) = (10.0 * d.f(9, 25), d.of(&[0.2, 0.5, 1.5, 2.0]));
        exact(trf("A voice makes {} waves a second. How many waves are in a sound of {} seconds?", &[&n(hz), &n(t)]), hz * t, format!("{} × {}", n(hz), n(t)))
    }),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_sums_behind_the_pictures() {
        // Without overlap the answer is cut, with half a piece it is whole; every word is in a piece.
        let whole = |size: usize, over: usize| cuts(size, over).iter().any(|a| *a <= HIT.0 && a + size >= HIT.1);
        assert!(!whole(30, 0) && whole(30, 15));
        for size in 10..=60 {
            for over in 0..=size / 2 {
                let v = cuts(size, over);
                assert!(v[v.len() - 1] + size >= WORDS && v.windows(3).all(|w| w[2] >= w[0] + size));
            }
        }
        // Each question finds its own page.
        for (q, page) in [(0usize, 0usize), (1, 1), (2, 4)] {
            assert!(PAGES.iter().enumerate().all(|(i, p)| i == page || fits(p.1, ASKED[q].1) < fits(PAGES[page].1, ASKED[q].1)));
        }
        assert_eq!(joined(&LISTS[2].1, &LISTS[2].2, 0.5)[0].0, 2);
        assert_eq!(second_look(50, 5), (1, 3));
        assert_eq!(found_used(3, 1.0), (13, 13));
        assert!((job(20.0, 0.0) - 0.3585).abs() < 1e-3 && job(20.0, 1.0) > 0.95);
        assert_eq!((known(14, 0), known(14, 3)), (18, 42));
        assert_eq!(harm([true, false, false, false]), [false; 3]);
        assert_eq!((tool_run(0, 17).2, tool_run(2, 100).2), ("408".to_string(), "212.0".to_string()));
        // CTC, word error rate, the mel scale.
        assert_eq!(GUESSES.map(cleaned), ["hello", "book", "sun", "helo"]);
        let kinds = |i: usize| mistakes(&line_up(&SAID, WROTE[i]));
        assert_eq!([kinds(0), kinds(1), kinds(2), kinds(3), kinds(4), kinds(5)], [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [2, 1, 0], [1, 1, 1]]);
        assert!((mel(1000.0) - 1000.0).abs() < 1.0 && (hertz(mel(440.0)) - 440.0).abs() < 0.1);
        // A pure tone lights the band it lies in.
        let e = bands(20);
        let tone: Vec<f32> = (0..1920).map(|i| (TAU * e[9] * i as f32 / RATE).sin()).collect();
        let v = column(&tone, 120.0, 40.0, &e);
        assert_eq!((0..20).max_by(|a, b| v[*a].total_cmp(&v[*b])), Some(8));
    }
}
