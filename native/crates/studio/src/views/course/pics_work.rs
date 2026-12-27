//! Likes and links, and working like a professional. Lessons, their pictures and their exercises
//! side by side.

use super::calc::{dot, mean_sd};
use super::lessons::{l, Lesson};
use super::practice::{choice, drill, exact, n, Drill};
use super::stage::*;
use crate::lang::{mark, tr, trf};
use crate::util::thousands;
use std::f32::consts::TAU;

/// What the Algorithms view shows for a lesson that ends there.
pub const RUNS: &[(&str, &str)] = &[("factors", "nmf-mult"), ("cold-start", "tf-idf"), ("rank-test", "bm25-ranking"), ("two-towers", "kd-tree"), ("node-map", "spectral-clustering"), ("missing-links", "sorensen-dice"), ("molecules", "pagerank")];

pub const LESSONS: &[Lesson] = &[
    // ---- 28 likes and links ----
    l("factors", 28, mark("Taste as two short lists"),
        &[mark("Five people gave stars to five films. Many cells are empty, because nobody has seen everything."), mark("Give each person two numbers, and each film two numbers. Multiply them in pairs and add up. That should give the stars."), mark("Nobody types these numbers in. Training moves them until the known stars fit. Then the empty cells can be filled too.")],
        factors, mark("Find this person's two numbers, so that the known stars fit."), [1.0, 1.0, 0.0, 0.0],
        mark("Where do a film's two numbers come from?"),
        [(mark("From an expert who has seen it"), mark("Nobody has to watch it for that.")), (mark("From the length of the film"), mark("The model does not even know the length.")), (mark("From the stars people gave"), mark("Yes. They are moved until the known stars fit."))], 2, "Algorithms", false),
    l("cold-start", 28, mark("New here"),
        &[mark("A new person arrives. Their row in the table is empty, so there is nothing to learn from yet."), mark("Start with what you do have: what most people like, what the person tells you, and what each film is about."), mark("Every click says a little more. Step by step, the person's own taste counts more and the crowd counts less.")],
        cold_start, mark("Let the clicks come in. When does the order change?"), [0.0, 5.0, 0.0, 0.0],
        mark("A film came out today and nobody has clicked it. How can it still be suggested?"),
        [(mark("By its description"), mark("Yes. It is shown to people who like similar films.")), (mark("By its stars"), mark("It has none yet.")), (mark("Not at all, it must wait"), mark("Then nobody would ever find it."))], 0, "Algorithms", false),
    l("rank-test", 28, mark("Is the list good?"),
        &[mark("Hide a film that the person really chose, and let the model make its list. Is the film among the first five?"), mark("The top counts most, because people look there first. So a hit on place 1 is worth 1, and on place 3 only half."), mark("Add up the hits and divide by the best possible order. One number is left, and 1 is perfect. It is called NDCG.")],
        rank_test, mark("Move the two hits through the list."), [2.0, 6.0, 0.0, 0.0],
        mark("Both lists have one hit in the first five. Which list is better?"),
        [(mark("The one with the hit on place 5"), mark("Few people look that far.")), (mark("The one with the hit on place 1"), mark("Yes. It is seen at once.")), (mark("They are equally good"), mark("Only if you ignore the places."))], 1, "Algorithms", false),
    l("two-towers", 28, mark("A million things in a moment"),
        &[mark("A shop has a million things. If a big network looks at each of them for you, you wait for many minutes."), mark("So use two small networks: one for people, one for things. Both give a place on the same map. The places of the things are stored."), mark("When you come in, only your own place is new. The nearest things are picked, and the big network sorts just those few.")],
        two_towers, mark("Change the number of things, and how many are picked for a closer look."), [6.0, 100.0, 0.0, 0.0],
        mark("Why can the places of the things be stored?"),
        [(mark("They do not depend on who is asking"), mark("Yes. Compute them once, use them for everybody.")), (mark("They are smaller than a picture"), mark("They are small, but that is not the reason.")), (mark("They change with every visitor"), mark("Then storing them would be useless."))], 0, "Algorithms", false),
    l("node-map", 28, mark("A place for every dot"),
        &[mark("A graph only says who is joined to whom. Draw it this way or that way, it is the same graph. But a model wants numbers."), mark("So take walks. From each dot, follow the lines by chance and note which dots you meet."), mark("Now give every dot a place. Dots that meet on walks are pulled together, the others are pushed apart. Groups appear by themselves.")],
        node_map, mark("Change the length of the walks and how many there are."), [3.0, 6.0, 0.0, 0.0],
        mark("What brings two dots close together on the map?"),
        [(mark("They were drawn side by side"), mark("The drawing does not matter.")), (mark("They have similar names"), mark("The names are never read.")), (mark("They often meet on the same walks"), mark("Yes. Meeting often means belonging together."))], 2, "Algorithms", false),
    l("missing-links", 28, mark("Who will meet next?"),
        &[mark("Which two people will meet next? To test a method, hide some lines that you know. A good method finds them again."), mark("A simple clue is friends in common. Two people who share three friends may well meet one day."), mark("But someone who knows everybody shares friends with all. So divide by the number of all friends that the two have.")],
        missing_links, mark("Click two people. Which pair fits best?"), [0.0, 5.0, 0.0, 0.0],
        mark("Ana and Ben share 3 of 4 friends. Ana and Cem share 3 of 30. Which two are more likely to meet?"),
        [(mark("Ana and Cem"), mark("Cem knows so many people that 3 says little.")), (mark("Ana and Ben"), mark("Yes. 3 of 4 is much more than 3 of 30.")), (mark("Both the same, it is 3 each time"), mark("Look at how many friends there are in all."))], 1, "Algorithms", false),
    l("molecules", 28, mark("Atoms are dots too"),
        &[mark("A molecule is a graph. The atoms are the dots, the bonds are the lines. This one is alcohol."), mark("At first each atom only knows itself. In each round it hears from its neighbours, so news travels one bond further."), mark("At the end all atoms are added up to one short list. From this list the model guesses: does it dissolve in water?")],
        molecules, mark("Click an atom and change the rounds."), [2.0, 0.0, 0.0, 0.0],
        mark("Why add up the atoms at the end?"),
        [(mark("To make the molecule heavier"), mark("The molecule stays as it is.")), (mark("To hide which atoms are in it"), mark("Hiding is not the aim.")), (mark("To get one list, for any size and any order"), mark("Yes. A sum does not care who comes first."))], 2, "Algorithms", false),
    // ---- 30 work like a professional ----
    l("seeds", 30, mark("The same again"),
        &[mark("Train the same model twice on the same data, and the scores differ. Chance picks the first weights and the order of the examples."), mark("A computer's chance is a fixed list of numbers. The seed says where it begins. Same seed, same list."), mark("One run may just be lucky. Train with several seeds, and tell the mean and the spread.")],
        seeds, mark("Use more seeds, and change how much the runs differ."), [3.0, 2.0, 0.0, 0.0],
        mark("Your new idea scores 1 point more, with one seed each. What now?"),
        [(mark("Celebrate, it is better"), mark("One point may be luck.")), (mark("Run both with several seeds"), mark("Yes. Then you see if the lead is bigger than the spread.")), (mark("Look for a seed that scores higher"), mark("That is picking luck, not a better model."))], 1, "Training runs", false),
    l("run-log", 30, mark("Write down every run"),
        &[mark("On Monday a run reaches 91%. On Friday you want it again. But which of the many runs was it?"), mark("Note four things for each run: the data, the settings, the version of the code, and the result."), mark("With all four, anybody can repeat it. If one is missing, you have to guess again.")],
        run_log, mark("Switch the notes on and off. How much is left to guess?"), [5.0, 0.0, 0.0, 0.0],
        mark("Where does the seed belong?"),
        [(mark("In the settings of the run"), mark("Yes. Without it the run cannot be repeated exactly.")), (mark("Nowhere, it is only chance"), mark("It is chance that you can repeat, if you know the seed.")), (mark("In the result"), mark("The result is what comes out. The seed goes in."))], 0, "Training runs", false),
    l("data-versions", 30, mark("Which data was it?"),
        &[mark("The file is still called data.csv, but someone has corrected a price. Same name, other data."), mark("A checksum works like a fingerprint. It reads the whole file and makes one short code out of it."), mark("Change a single digit, and the code is a different one. Write it in your log, and you will always know which data it was.")],
        data_versions, mark("Choose a row and change its price. Then put it back."), [1.0, 5.0, 0.0, 0.0],
        mark("Two files have the same name, but different checksums. What do you know?"),
        [(mark("One file is damaged"), mark("Perhaps, but a wanted change does the same.")), (mark("The data is the same"), mark("Then the checksums would be equal.")), (mark("Something in them is different"), mark("Yes. Even one letter is enough."))], 2, "Dataset link", false),
    l("labelling", 30, mark("Two people, one answer"),
        &[mark("Is this review friendly? People must write the answers that a model learns from. So let two people judge the same 20 texts."), mark("They agree on 16 of 20. That sounds good. But both say yes most of the time, so they would often agree by pure chance."), mark("Kappa takes this chance away: 0 is no better than chance, 1 is perfect. Is it low? Then write clearer rules and try again.")],
        labelling, mark("Change how often both say yes, and how often they agree."), [70.0, 80.0, 0.0, 0.0],
        mark("Two people agree on 90 of 100 texts, but kappa is close to 0. How can that be?"),
        [(mark("Nearly all texts get the same answer"), mark("Yes. Then agreeing is easy, even without reading.")), (mark("They copied from each other"), mark("Then kappa would be high.")), (mark("There were too few texts"), mark("The number of texts does not push kappa to 0."))], 0, "Data prep", false),
    l("one-change", 30, mark("One change at a time"),
        &[mark("You try three ideas at once, and the score goes up by 5. Which idea was it? You cannot know."), mark("So change one thing, measure, and put it back. Now each idea has its own number. One of them even did harm."), mark("With a finished model, go the other way: take one part out and measure again. If the score does not fall, you do not need that part.")],
        one_change, mark("Switch on one idea at a time. Then find the best mix."), [7.0, 0.0, 0.0, 0.0],
        mark("You changed the data and the model size. The score fell. What do you do?"),
        [(mark("Drop both ideas"), mark("One of them may be good.")), (mark("Test each change on its own"), mark("Yes. Then you see which one did it.")), (mark("Add a third change"), mark("Then you know even less."))], 1, "Compare", true),
    l("half-numbers", 30, mark("Half the bits while training"),
        &[mark("In training, a number usually takes 32 bits. With 16 bits it needs half the memory, and most sums run faster."), mark("There are two ways to spend 16 bits. One keeps more digits. The other, called bf16, keeps the range, so huge and tiny numbers still fit."), mark("But a tiny step can get lost when it is added to a big weight. So the weights are also kept in 32 bits, and the steps are added there.")],
        half_numbers, mark("Choose the kind of number and the size of one step."), [2.0, 1.0, 0.0, 0.0],
        mark("Why are the weights also kept in 32 bits?"),
        [(mark("The file must be large"), mark("Nobody wants that. The saved file can use 16 bits.")), (mark("Graphics cards cannot add 16 bits"), mark("They can, and very fast.")), (mark("Tiny steps would be rounded away"), mark("Yes. A thousand tiny steps could add up to nothing."))], 2, "Hardware", false),
    l("more-batches", 30, mark("A big batch on a small machine"),
        &[mark("You want batches of 64 examples, because they give calm steps. But only 16 fit into the memory."), mark("Then take 16 four times, one after the other. Keep adding up the gradients, and do not move the weights yet."), mark("Now divide by four and take one step. It is the same step as with all 64 at once. It only took more passes.")],
        more_batches, mark("Cut the batch into more parts until it fits."), [0.0, 16.0, 0.0, 0.0],
        mark("8 examples fit. You want a batch of 32. How many passes come before one step?"),
        [(mark("4 passes"), mark("Yes. 4 × 8 is 32.")), (mark("8 passes"), mark("That would be a batch of 64.")), (mark("32 passes"), mark("Only if one example fits at a time."))], 0, "Train", false),
    l("many-machines", 30, mark("Work shared by many"),
        &[mark("Four machines hold the same model. The batch is shared out, and each machine works on its own part."), mark("Then they talk. They take the mean of their gradients, and all make the same step. So the four copies stay equal."), mark("Talking takes time. With twice as many machines the work halves, but the talking does not. So the gain gets smaller and smaller.")],
        many_machines, mark("Add machines. Then make the talking cheaper."), [4.0, 5.0, 0.0, 0.0],
        mark("You double the machines, but training is hardly faster. Why?"),
        [(mark("The model has forgotten something"), mark("More machines do not make it forget.")), (mark("Most of the time goes into talking"), mark("Yes. A faster cable helps more than another machine.")), (mark("The batch has become too easy"), mark("The examples are the same."))], 1, "Hardware", false),
    l("split-model", 30, mark("Too big for one"),
        &[mark("This model needs 140 GB, and one card has 24 GB. No single card can hold it, so it must be cut."), mark("One way is by layers. Each card holds a few floors and hands its numbers to the next. That needs little talking."), mark("The other way cuts every table into strips. All cards work on each layer together. They wait less, but need very fast cables.")],
        split_model, mark("Change the size of the model and the bits. How many cards does it take?"), [70.0, 2.0, 0.0, 0.0],
        mark("Your machines are joined by a slow cable. How do you cut the model?"),
        [(mark("By layers"), mark("Yes. Only the numbers between two floors must travel.")), (mark("Every table into strips"), mark("Then the cable is needed in every layer.")), (mark("Not at all, use one card"), mark("It does not fit in one."))], 0, "Hardware", false),
];

pub const DRILLS: &[Drill] = &[
    drill!("taste-stars", "factors", "Multiply the numbers in pairs, then add up.", |d| {
        let v: Vec<f64> = (0..4).map(|_| d.f(0, 4) / 2.0).collect();
        exact(trf("A person has the numbers {} and {}. A film has {} and {}. How many stars does the model expect?", &[&n(v[0]), &n(v[1]), &n(v[2]), &n(v[3])]), v[0] * v[2] + v[1] * v[3], format!("{} × {} + {} × {}", n(v[0]), n(v[2]), n(v[1]), n(v[3])))
    }),
    drill!("own-share", "cold-start", "Clicks ÷ (clicks + the weight of the crowd).", |d| {
        let (c, k) = d.of(&[(5.0, 5.0), (10.0, 10.0), (15.0, 5.0), (30.0, 10.0), (5.0, 20.0), (20.0, 5.0), (40.0, 10.0), (10.0, 40.0)]);
        exact(trf("A person has made {} clicks. The crowd weighs as much as {} clicks. What is the share of the person's own taste, from 0 to 1?", &[&n(c), &n(k)]), c / (c + k), format!("{} ÷ ({} + {})", n(c), n(c), n(k)))
    }),
    drill!("hit-share", "rank-test", "People whose film was in the first five ÷ all people.", |d| {
        let (p, h) = (d.of(&[20.0, 40.0, 50.0, 100.0]), d.f(1, 19));
        exact(trf("The hidden film was in the first five for {} of {} people. Which share is that, from 0 to 1?", &[&n(h), &n(p)]), h / p, format!("{} ÷ {}", n(h), n(p)))
    }),
    drill!("friends-shared", "missing-links", "Friends in common ÷ all friends of the two, each counted once.", |d| {
        let (c, u) = d.of(&[(1.0, 2.0), (1.0, 4.0), (1.0, 5.0), (2.0, 5.0), (3.0, 4.0), (3.0, 5.0), (2.0, 8.0), (3.0, 10.0), (4.0, 5.0), (6.0, 8.0)]);
        // The friends that only one of the two has.
        let a = d.f(0, (u - c) as i64);
        exact(trf("Two people have {} friends in common. The first has {} more, the second {} more. How well do they fit, from 0 to 1?", &[&n(c), &n(a), &n(u - c - a)]), c / u, format!("{} ÷ ({} + {} + {})", n(c), n(c), n(a), n(u - c - a)))
    }),
    drill!("rounds-needed", "molecules", "News travels one bond in each round.", |d| {
        let k = d.int(2, 6);
        choice(d, trf("Two atoms are {} bonds apart. After how many rounds has one heard of the other?", &[&k]), format!("{k}"), [format!("{}", k - 1), format!("{}", 2 * k)], format!("{k} ÷ 1 = {k}"))
    }),
    drill!("left-to-guess", "run-log", "Multiply the possibilities of everything that was not noted.", |d| {
        let (a, z) = (d.f(2, 9), d.f(2, 12));
        exact(trf("Nobody noted the data or the settings. There were {} versions of the data and {} settings. How many runs could it have been?", &[&n(a), &n(z)]), a * z, format!("{} × {}", n(a), n(z)))
    }),
    drill!("by-chance", "labelling", "Both yes by chance, plus both no by chance.", |d| {
        let p = d.f(5, 9) / 10.0;
        exact(trf("Two people each say yes to {}% of the texts, without reading them. How often do they agree, from 0 to 1?", &[&n(p * 100.0)]), p * p + (1.0 - p) * (1.0 - p), format!("{} × {} + {} × {}", n(p), n(p), n(1.0 - p), n(1.0 - p)))
    }),
    drill!("half-memory", "half-numbers", "Billions of numbers × bits ÷ 8 = gigabytes.", |d| {
        let p = d.f(1, 40);
        exact(trf("{} billion numbers change from 32 bits to 16 bits. How many gigabytes are saved?", &[&n(p)]), 2.0 * p, format!("{} × (32 − 16) ÷ 8", n(p)))
    }),
    drill!("passes", "more-batches", "The batch you want ÷ the examples that fit.", |d| {
        let (f, k) = (d.of(&[2.0, 4.0, 8.0, 16.0]), d.f(2, 16));
        exact(trf("You want batches of {}. Only {} examples fit in the memory. How many passes are added up before one step?", &[&n(f * k), &n(f)]), k, format!("{} ÷ {}", n(f * k), n(f)))
    }),
    drill!("step-time", "many-machines", "Work ÷ machines, plus the time for talking.", |d| {
        let (m, k, t) = (d.of(&[2.0, 4.0, 5.0, 8.0]), d.f(2, 12), d.f(1, 9));
        exact(trf("One machine needs {} seconds for a step. Now {} machines share the work, and talking takes {} seconds. How long is a step?", &[&n(m * k), &n(m), &n(t)]), k + t, format!("{} ÷ {} + {}", n(m * k), n(m), n(t)))
    }),
];

// ---- helpers ----

/// Switches kept as bits in one value.
fn bits(v: f32, n: u32) -> usize {
    (v.round().max(0.0) as usize) & ((1 << n) - 1)
}
/// A switch: a pill with a knob.
fn switch(s: &mut Stage, x: f32, y: f32, on: bool) {
    s.fill(x, y - 9.0, 34.0, 18.0, 9.0, if on { dim(TEAL, 0.8) } else { white(0.18) });
    s.dot(if on { x + 25.0 } else { x + 9.0 }, y, 6.5, c(INK));
}
fn meter(s: &mut Stage, x: f32, y: f32, w: f32, h: f32, v: f32, col: u32, a: f32) {
    s.fill(x, y, w, h, h * 0.4, white(0.07 * a));
    s.fill(x, y, (w * v.clamp(0.0, 1.0)).max(2.0), h, h * 0.4, dim(col, 0.9 * a));
}
/// The normal curve, drawn by chance.
fn gauss(i: u32, j: u32) -> f32 {
    (-2.0 * hash01(i, j).max(1e-6).ln()).sqrt() * (TAU * hash01(i, j + 5000)).cos()
}
/// A closed line around a middle point: `f` gives the distance for a turn 0..1.
fn round(s: &mut Stage, x: f32, y: f32, n: usize, w: f32, col: modeldive_ui::canvas::Color, f: impl Fn(f32) -> f32) {
    let v: Vec<(f32, f32)> = (0..=n).map(|i| i as f32 / n as f32).map(|u| (x + f(u) * (TAU * u).sin(), y - f(u) * (TAU * u).cos())).collect();
    s.poly(&v, w, col);
}
fn star(s: &mut Stage, x: f32, y: f32, r: f32, full: bool, a: f32) {
    if full {
        // Spokes as wide as the star's arms fill it.
        for i in 0..5 {
            let q = TAU * i as f32 / 5.0;
            s.line((x, y), (x + r * 0.62 * q.sin(), y - r * 0.62 * q.cos()), r * 0.42, dim(GOLD, a));
        }
        s.dot(x, y, r * 0.42, dim(GOLD, a));
    }
    round(s, x, y, 10, 1.3, if full { dim(GOLD, a) } else { white(0.3 * a) }, |u| if ((u * 10.0).round() as usize).is_multiple_of(2) { r } else { r * 0.45 });
}
/// A film: a small poster with a picture on it and no words.
fn poster(s: &mut Stage, x: f32, y: f32, w: f32, h: f32, i: usize, a: f32) {
    let col = [ORANGE, BLUE, PINK, TEAL, PURPLE][i % 5];
    s.fill(x - w / 2.0, y - h / 2.0, w, h, 5.0, dim(col, 0.2 * a));
    s.frame(x - w / 2.0, y - h / 2.0, w, h, 5.0, dim(col, 0.6 * a));
    let (r, k) = (w.min(h) * 0.3, dim(col, a));
    let lw = (r * 0.16).max(1.4);
    match i % 5 {
        // A rocket.
        0 => {
            s.poly(&[(x - r * 0.4, y + r * 0.5), (x - r * 0.4, y - r * 0.3), (x, y - r), (x + r * 0.4, y - r * 0.3), (x + r * 0.4, y + r * 0.5), (x - r * 0.4, y + r * 0.5)], lw, k);
            s.line((x, y + r * 0.65), (x, y + r * 1.05), lw, k);
        }
        // Mountains and a sun.
        1 => {
            s.poly(&[(x - r, y + r * 0.7), (x - r * 0.3, y - r * 0.4), (x + r * 0.1, y + r * 0.2), (x + r * 0.4, y - r * 0.1), (x + r, y + r * 0.7), (x - r, y + r * 0.7)], lw, k);
            s.dot(x + r * 0.55, y - r * 0.65, r * 0.22, k);
        }
        // A heart.
        2 => {
            let v: Vec<(f32, f32)> = (0..=36).map(|j| TAU * j as f32 / 36.0).map(|t| (x + r * t.sin().powi(3), y - r * (0.81 * t.cos() - 0.31 * (2.0 * t).cos() - 0.125 * (3.0 * t).cos() - 0.06 * (4.0 * t).cos()))).collect();
            s.poly(&v, lw, k);
        }
        // A flower.
        3 => {
            round(s, x, y, 60, lw, k, |u| r * (0.72 + 0.28 * (TAU * u * 5.0).cos()));
            s.dot(x, y, r * 0.22, k);
        }
        // A moon.
        _ => {
            let arc = |mx: f32, rr: f32, from: f32, to: f32| (0..=20).map(move |j| lerp(from, to, j as f32 / 20.0).to_radians()).map(move |q| (x + r * (mx + rr * q.cos()), y - r * rr * q.sin()));
            let v: Vec<(f32, f32)> = arc(0.0, 0.95, 50.0, 310.0).chain(arc(0.6 * 0.95, 0.767 * 0.95, 273.2, 86.8)).collect();
            s.poly(&v, lw, k);
            s.dot(x + r * 0.65, y - r * 0.2, r * 0.13, k);
        }
    }
}
/// A length of time in words.
fn span(ms: f32) -> String {
    match ms {
        t if t < 999.5 => format!("{} ms", n0(t)),
        t if t < 90_000.0 => trf("about {} seconds", &[&n0(t / 1e3)]),
        t if t < 5_400_000.0 => trf("about {} minutes", &[&n0(t / 6e4)]),
        t => trf("about {} hours", &[&n0(t / 3.6e6)]),
    }
}

// ---- 28 likes and links ----

/// The two numbers of five people and of five films; the stars are their products, rounded.
const PEOPLE: [[f32; 2]; 5] = [[2.2, 0.4], [1.9, 1.0], [0.5, 2.2], [0.9, 1.9], [1.5, 1.4]];
const FILMS: [[f32; 2]; 5] = [[1.9, 0.3], [1.7, 0.8], [0.4, 1.9], [0.2, 1.6], [1.2, 1.3]];
/// Who has seen what.
const SEEN: [[u8; 5]; 5] = [[1, 1, 0, 0, 1], [1, 0, 1, 0, 1], [0, 1, 1, 1, 0], [1, 0, 1, 1, 0], [0, 1, 0, 1, 1]];
fn stars(p: usize, f: usize) -> f32 {
    dot(&PEOPLE[p], &FILMS[f]).round()
}
/// Both lists learned from the known stars alone: `steps` of descent from numbers near 1.
fn learn_lists(steps: usize) -> ([[f32; 2]; 5], [[f32; 2]; 5], f32) {
    let start = |i: usize, j: usize, k: u32| 0.7 + 0.7 * hash01((i * 2 + j) as u32, k);
    let mut p: [[f32; 2]; 5] = std::array::from_fn(|i| std::array::from_fn(|j| start(i, j, 311)));
    let mut f: [[f32; 2]; 5] = std::array::from_fn(|i| std::array::from_fn(|j| start(i, j, 317)));
    let mut err = 0.0;
    for step in 0..=steps {
        let (p0, f0) = (p, f);
        err = 0.0;
        for i in 0..5 {
            for j in (0..5).filter(|j| SEEN[i][*j] == 1) {
                let e = dot(&p0[i], &f0[j]) - stars(i, j);
                err += e * e / 15.0;
                for k in 0..2 {
                    if step < steps {
                        p[i][k] -= 0.03 * e * f0[j][k];
                        f[j][k] -= 0.03 * e * p0[i][k];
                    }
                }
            }
        }
    }
    (p, f, err.sqrt())
}
const TWO: [u32; 2] = [ORANGE, PINK];

fn factors(s: &mut Stage) {
    if s.hands {
        let me = [s.slider(0, 2, &tr("First number"), &n1(s.v[0]), 0.0, 3.0), s.slider(1, 2, &tr("Second number"), &n1(s.v[1]), 0.0, 3.0)].map(|v| (v * 10.0).round() / 10.0);
        const WHO: usize = 1;
        s.person(56.0, 58.0, 40.0, TEAL, 1.0);
        for k in 0..2 {
            meter(s, 24.0, 104.0 + 20.0 * k as f32, 66.0, 12.0, me[k] / 3.0, TWO[k], 1.0);
        }
        let mut err = 0.0;
        let mut new = Vec::new();
        for (j, f) in FILMS.iter().enumerate() {
            let x = 166.0 + 102.0 * j as f32;
            poster(s, x, 38.0, 62.0, 52.0, j, 1.0);
            for k in 0..2 {
                meter(s, x - 31.0, 72.0 + 14.0 * k as f32, 62.0, 9.0, f[k] / 2.2, TWO[k], 1.0);
            }
            let v = dot(&me, f);
            // The guess as a bar, the known stars as a mark across it.
            let (base, tall) = (250.0, 128.0);
            let known = SEEN[WHO][j] == 1;
            let h = |v: f32| (v / 7.0).clamp(0.0, 1.0) * tall;
            s.fill(x - 22.0, base - h(v).max(2.0), 44.0, h(v).max(2.0), 5.0, dim(if known { TEAL } else { BLUE }, 0.55));
            s.line((x - 34.0, base), (x + 34.0, base), 1.2, white(0.25));
            s.mono(x, 268.0, 80.0, &n1(v), 16.0, c(if known { TEAL } else { BLUE }));
            if known {
                let t = stars(WHO, j);
                err += (v - t).powi(2) / 3.0;
                s.line((x - 34.0, base - h(t)), (x + 34.0, base - h(t)), 3.0, c(GOLD));
                star(s, x + 43.0, base - h(t), 8.0, true, 1.0);
            } else {
                new.push(n1(v));
            }
        }
        s.txt(56.0, 164.0, 104.0, &tr("known stars"), 13.0, c(GOLD));
        s.txt(56.0, 268.0, 104.0, &tr("the guess"), 13.0, c(TEAL));
        s.result = trf("Off by about {} stars. Unseen films: {} and {}", &[&n1(err.sqrt()), &new[0], &new[1]]);
        return;
    }
    if s.n == 1 {
        let (p, f) = (PEOPLE[0], FILMS[0]);
        s.person(88.0, 72.0, 44.0, TEAL, s.on(0.2, 0.5));
        poster(s, 88.0, 158.0, 64.0, 56.0, 0, s.on(0.8, 0.5));
        for k in 0..2 {
            let x = 200.0 + 120.0 * k as f32;
            for (y, v, t) in [(66.0, p[k], 0.4), (158.0, f[k], 1.0)] {
                let a = s.on(t, 0.5);
                s.card(x - 42.0, y - 24.0, 84.0, 48.0, TWO[k], a);
                s.mono(x, y, 76.0, &n1(v), 21.0, dim(INK, a));
            }
            let a = s.on(1.8 + 0.5 * k as f32, 0.5);
            s.mono(x, 112.0, 30.0, "×", 20.0, dim(MUTED, a));
            s.arrow((x, 188.0), (x, 216.0), a, 2.0, white(0.5));
            s.mono(x, 240.0, 90.0, &n2(p[k] * f[k]), 20.0, dim(TWO[k], a));
        }
        let a = s.on(2.8, 0.5);
        s.mono(260.0, 240.0, 30.0, "+", 20.0, dim(MUTED, a));
        s.arrow((374.0, 240.0), (420.0, 240.0), a, 2.0, white(0.5));
        let sum = dot(&p, &f);
        s.mono(480.0, 240.0, 90.0, &n1(sum), 27.0, dim(TEAL, a));
        for i in 0..5 {
            star(s, 412.0 + 36.0 * i as f32, 158.0, 15.0, (i as f32) < stars(0, 0), s.on(3.4 + 0.12 * i as f32, 0.4));
        }
        s.txt(484.0, 118.0, 230.0, &tr("known stars"), 15.0, dim(GOLD, s.on(3.4, 0.5)));
        return;
    }
    let steps = if s.n == 2 { ((s.t - 0.6).max(0.0) * 90.0) as usize } else { 0 };
    let (p, f, err) = learn_lists(steps.min(700));
    let lists = s.n == 2;
    for j in 0..5 {
        let x = 226.0 + 78.0 * j as f32;
        poster(s, x, 27.0, 52.0, 42.0, j, s.on(0.1 * j as f32, 0.4));
        for k in 0..2 {
            if lists {
                meter(s, x - 27.0, 54.0 + 9.0 * k as f32, 54.0, 6.0, f[j][k] / 2.6, TWO[k], 1.0);
            }
        }
    }
    for i in 0..5 {
        let y = 96.0 + 42.0 * i as f32;
        s.person(98.0, y + 1.0, 19.0, TEAL, s.on(0.1 * i as f32, 0.4));
        for k in 0..2 {
            if lists {
                meter(s, 122.0, y - 9.0 + 10.0 * k as f32, 54.0, 7.0, p[i][k] / 2.6, TWO[k], 1.0);
            }
        }
        for j in 0..5 {
            let x = 226.0 + 78.0 * j as f32;
            let a = if lists { 1.0 } else { s.on(0.6 + 0.07 * (i * 5 + j * 3) as f32, 0.4) };
            if SEEN[i][j] == 1 {
                s.fill(x - 36.0, y - 18.0, 72.0, 36.0, 6.0, dim(GOLD, 0.16 * a));
                s.mono(x - 9.0, y, 30.0, &n0(stars(i, j)), 17.0, dim(INK, a));
                star(s, x + 13.0, y, 7.5, true, a);
            } else {
                s.frame(x - 36.0, y - 18.0, 72.0, 36.0, 6.0, white(0.13 * a));
                if lists {
                    let k = s.on(3.6 + 0.12 * (i + j) as f32, 0.5);
                    s.fill(x - 36.0, y - 18.0, 72.0, 36.0, 6.0, dim(BLUE, 0.22 * k));
                    s.mono(x, y, 62.0, &n1(dot(&p[i], &f[j])), 17.0, dim(BLUE, k));
                }
            }
        }
    }
    if lists {
        s.txt(80.0, 22.0, 140.0, &tr("error"), 13.5, c(MUTED));
        s.mono(80.0, 46.0, 120.0, &n2(err), 19.0, c(PINK));
    }
}

/// How much the crowd likes four films, and how much the new person will.
const CROWD: [f32; 4] = [0.9, 0.7, 0.4, 0.2];
const OWN: [f32; 4] = [0.1, 0.35, 0.95, 0.6];
const FOUR: [usize; 4] = [0, 1, 2, 3];

fn cold_start(s: &mut Stage) {
    match (s.hands, s.n) {
        (false, 0) => {
            for i in 0..5 {
                poster(s, 214.0 + 82.0 * i as f32, 34.0, 56.0, 46.0, i, 1.0);
            }
            for r in 0..4 {
                let y = 88.0 + 46.0 * r as f32 + if r == 3 { 18.0 } else { 0.0 };
                let new = r == 3;
                let a = if new { s.on(1.0, 0.6) } else { 1.0 };
                s.person(lerp(if new { 40.0 } else { 116.0 }, 116.0, a), y + 2.0, 21.0, if new { GOLD } else { TEAL }, if new { a } else { 0.75 });
                for i in 0..5 {
                    let x = 214.0 + 82.0 * i as f32;
                    if new {
                        s.frame(x - 35.0, y - 19.0, 70.0, 38.0, 6.0, dim(GOLD, 0.6 * a));
                        s.txt(x, y, 40.0, "?", 19.0, dim(GOLD, a * (0.55 + 0.45 * s.beat(2.0))));
                    } else if SEEN[r][i] == 1 {
                        s.fill(x - 35.0, y - 19.0, 70.0, 38.0, 6.0, dim(GOLD, 0.14));
                        s.mono(x - 9.0, y, 30.0, &n0(stars(r, i)), 17.0, c(INK));
                        star(s, x + 13.0, y, 7.5, true, 1.0);
                    } else {
                        s.frame(x - 35.0, y - 19.0, 70.0, 38.0, 6.0, white(0.12));
                    }
                }
            }
        }
        (false, 1) => {
            for (i, (w, col)) in [(mark("the crowd"), BLUE), (mark("the new person"), TEAL), (mark("the film"), PURPLE)].iter().enumerate() {
                let x = 116.0 + 204.0 * i as f32;
                let a = s.on(0.4 + 1.2 * i as f32, 0.6);
                s.card(x - 90.0, 40.0, 180.0, 170.0, *col, 0.7 * a);
                match i {
                    0 => {
                        for j in 0..9 {
                            s.person(x - 56.0 + (j % 3) as f32 * 56.0, 82.0 + (j / 3) as f32 * 46.0, 25.0, BLUE, a * if j == 4 { 1.0 } else { 0.65 });
                        }
                    }
                    1 => {
                        s.person(x - 38.0, 150.0, 52.0, TEAL, a);
                        s.fill(x + 0.0, 62.0, 74.0, 56.0, 12.0, dim(TEAL, 0.3 * a));
                        s.line((x + 10.0, 114.0), (x - 6.0, 128.0), 4.0, dim(TEAL, 0.3 * a));
                        poster(s, x + 37.0, 90.0, 46.0, 40.0, 2, a);
                    }
                    _ => {
                        poster(s, x - 40.0, 124.0, 66.0, 92.0, 4, a);
                        for j in 0..6 {
                            let k = s.on(3.2 + 0.2 * j as f32, 0.4);
                            s.fill(x + 8.0, 84.0 + 14.0 * j as f32, 66.0 * (0.6 + 0.4 * hash01(j, 5)) * k, 5.0, 2.5, dim(PURPLE, 0.8 * k));
                        }
                    }
                }
                s.txt(x, 238.0, 184.0, &tr(w), 15.5, dim(*col, a));
            }
        }
        _ => {
            let (clicks, k) = if s.hands {
                (s.slider(0, 2, &tr("Clicks"), &n0(s.v[0]), 0.0, 40.0).round(), s.slider(1, 2, &tr("Weight of the crowd"), &n0(s.v[1]), 1.0, 20.0).round())
            } else {
                (((s.t - 1.0).max(0.0) * 2.4).min(20.0).floor(), 5.0)
            };
            let w = clicks / (clicks + k);
            // Left: the person, and the balance of the two tastes.
            s.person(104.0, 70.0, 56.0, TEAL, 1.0);
            for i in 0..(clicks as usize).min(40) {
                s.dot(35.0 + (i % 10) as f32 * 15.0, 128.0 + (i / 10) as f32 * 13.0, 4.0, c(GOLD));
            }
            s.fill(24.0, 194.0, 160.0, 24.0, 7.0, dim(BLUE, 0.75));
            s.fill(24.0, 194.0, (160.0 * w).max(0.5), 24.0, if w > 0.1 { 7.0 } else { 0.0 }, c(TEAL));
            s.txt(64.0, 240.0, 78.0, &tr("own taste"), 13.0, c(TEAL));
            s.txt(148.0, 240.0, 78.0, &tr("the crowd"), 13.0, c(BLUE));
            s.mono(64.0, 262.0, 78.0, &pct(w), 15.0, c(TEAL));
            s.mono(148.0, 262.0, 78.0, &pct(1.0 - w), 15.0, c(BLUE));
            let score = |i: usize| w * OWN[i] + (1.0 - w) * CROWD[i];
            for i in FOUR {
                let rank: usize = FOUR.iter().filter(|j| score(**j) > score(i) + if **j < i { -1e-6 } else { 1e-6 }).count();
                let y = 24.0 + 64.0 * rank as f32;
                s.card(222.0, y, 396.0, 56.0, if rank == 0 { GOLD } else { MUTED }, if rank == 0 { 1.0 } else { 0.5 });
                poster(s, 256.0, y + 28.0, 46.0, 42.0, i, 1.0);
                let full = 240.0;
                let (a, b) = (full * w * OWN[i], full * (1.0 - w) * CROWD[i]);
                s.fill(296.0, y + 18.0, full, 20.0, 6.0, white(0.05));
                s.fill(296.0, y + 18.0, a.max(0.5), 20.0, 5.0f32.min(a / 2.0), c(TEAL));
                s.fill(296.0 + a, y + 18.0, b.max(0.5), 20.0, 5.0f32.min(b / 2.0), dim(BLUE, 0.85));
                s.mono(580.0, y + 28.0, 60.0, &n2(score(i)), 16.0, c(if rank == 0 { GOLD } else { INK }));
            }
            s.result = trf("{} own taste, {} the crowd", &[&pct(w), &pct(1.0 - w)]);
        }
    }
}

/// What a hit on a place (from 1) is worth.
fn worth(place: usize) -> f32 {
    if place <= 5 { 1.0 / (1.0 + place as f32).log2() } else { 0.0 }
}
/// The list: ten films in a row, those in `hits` marked.
fn row_of_ten(s: &mut Stage, y: f32, hits: &[usize], shown: f32) {
    for i in 0..10 {
        let x = 50.0 + 60.0 * i as f32;
        let hit = hits.contains(&(i + 1));
        let a = (shown * 12.0 - i as f32).clamp(0.0, 1.0);
        poster(s, x, y, 46.0, 50.0, if hit { 0 } else { 1 + (i * 3 + i / 4) % 4 }, a * if hit { 1.0 } else if i < 5 { 0.55 } else { 0.25 });
        if hit {
            s.frame(x - 27.0, y - 29.0, 54.0, 58.0, 8.0, dim(GOLD, a));
        }
        s.mono(x, y + 42.0, 40.0, &format!("{}", i + 1), 14.0, dim(if hit { GOLD } else { MUTED }, a));
    }
    s.dashed((320.0, y - 36.0), (320.0, y + 52.0), dim(TEAL, 0.8 * shown));
}

fn rank_test(s: &mut Stage) {
    if s.n == 0 && !s.hands {
        let k = s.on(0.6, 0.8);
        s.txt(320.0, 22.0, 420.0, &tr("the hidden film"), 15.0, dim(GOLD, k));
        poster(s, 320.0, 74.0, 62.0, 68.0, 0, 1.0);
        s.frame(285.0, 36.0, 70.0, 76.0, 9.0, dim(GOLD, k));
        let a = s.on(1.6, 1.4);
        row_of_ten(s, 190.0, &[3], a);
        s.curve((282.0, 80.0), (170.0, 156.0), 0.25, s.on(3.2, 0.7), 2.2, c(GOLD));
        s.txt(170.0, 266.0, 280.0, &tr("the first five"), 15.0, dim(TEAL, a));
        s.tick(170.0, 288.0, true, s.on(3.9, 0.4));
        return;
    }
    let (a, b) = if s.hands {
        let a = s.slider(0, 2, &tr("First hit on place"), &n0(s.v[0]), 1.0, 10.0).round() as usize;
        let b = s.slider(1, 2, &tr("Second hit on place"), &n0(s.v[1]), 1.0, 10.0).round() as usize;
        // Two films cannot stand on one place.
        (a, if a == b { if b < 10 { b + 1 } else { 9 } } else { b })
    } else {
        (2, 4)
    };
    let bars = |s: &mut Stage, hits: &[usize], base: f32, tall: f32| {
        for p in 1..=10 {
            let (x, v) = (50.0 + 60.0 * (p - 1) as f32, worth(p));
            let hit = hits.contains(&p);
            let h = v * tall * s.on(0.4 + 0.3 * p as f32, 0.5);
            s.fill(x - 20.0, base - h.max(1.5), 40.0, h.max(1.5), 5.0, dim(if hit { GOLD } else { TEAL }, if hit { 0.95 } else { 0.35 }));
            if p <= 5 {
                s.mono(x, base - h - 13.0, 56.0, &n2(v), 14.0, dim(if hit { GOLD } else { TEAL }, s.on(0.6 + 0.3 * p as f32, 0.4)));
            }
        }
    };
    let (got, best) = (worth(a) + worth(b), worth(1) + worth(2));
    if s.n == 1 && !s.hands {
        bars(s, &[], 190.0, 140.0);
        row_of_ten(s, 226.0, &[], 1.0);
        // Eyes go to the top first.
        let x = 50.0 + 60.0 * (s.turn(4.0) * 5.0).floor().min(4.0);
        s.frame(x - 27.0, 197.0, 54.0, 58.0, 8.0, dim(INK, 0.7));
        s.txt(470.0, 110.0, 250.0, &tr("after place 5: nothing"), 15.0, dim(MUTED, s.on(2.6, 0.6)));
        return;
    }
    if s.n == 2 && !s.hands {
        row_of_ten(s, 44.0, &[a, b], 1.0);
        let full = 330.0;
        for (i, (w, parts, col)) in [(mark("this list"), [worth(a), worth(b)], GOLD), (mark("best order"), [worth(1), worth(2)], TEAL)].iter().enumerate() {
            let y = 134.0 + 52.0 * i as f32;
            let k = s.on(0.8 + 1.2 * i as f32, 0.7);
            s.left(24.0, y + 16.0, 130.0, &tr(w), 15.0, dim(*col, k));
            let mut x = 164.0;
            for v in parts {
                let wide = v / best * full * k;
                s.fill(x, y, (wide - 3.0).max(1.0), 32.0, 6.0, dim(*col, 0.75));
                if k > 0.9 {
                    s.mono(x + wide / 2.0, y + 16.0, wide - 8.0, &n2(*v), 15.0, c(BG));
                }
                x += wide;
            }
            s.mono(560.0, y + 16.0, 90.0, &n2(parts[0] + parts[1]), 18.0, dim(*col, k));
        }
        let k = s.on(3.4, 0.6);
        s.mono(320.0, 266.0, 500.0, &format!("{} ÷ {} = {}", n2(got), n2(best), n2(got / best)), 24.0, dim(INK, k));
        return;
    }
    bars(s, &[a, b], 136.0, 100.0);
    row_of_ten(s, 178.0, &[a, b], 1.0);
    s.mono(480.0, 40.0, 260.0, &format!("{} ÷ {}", n2(got), n2(best)), 16.0, c(MUTED));
    s.mono(480.0, 78.0, 200.0, &n2(got / best), 32.0, c(GOLD));
    meter(s, 24.0, 256.0, 592.0, 14.0, got / best, GOLD, 1.0);
    s.result = trf("Hits on places {} and {}: NDCG {}", &[&a.min(b), &a.max(b), &n2(got / best)]);
}

/// Things on the map, and where the person stands on it.
fn thing(i: u32) -> (f32, f32) {
    (hash01(i, 61), hash01(i, 62))
}
const VISITOR: (f32, f32) = (0.56, 0.44);

fn two_towers(s: &mut Stage) {
    // One close look takes a millisecond; comparing two stored places a ten thousandth of that.
    const LOOK: f32 = 1.0;
    const COMPARE: f32 = 0.0001;
    if s.hands {
        let count = 10f32.powf(s.slider(0, 2, &tr("Things"), &thousands(10f32.powf(s.v[0].clamp(3.0, 8.0).round()) as u64), 3.0, 8.0).round());
        let kept = (s.slider(1, 2, &tr("Picked for a closer look"), &n0((s.v[1] / 10.0).round() * 10.0), 10.0, 1000.0) / 10.0).round() * 10.0;
        let (all, few) = (count * LOOK, LOOK + count * COMPARE + kept * LOOK);
        // Bars on a scale where every step is ten times more.
        let wide = |ms: f32| (ms.max(1.0).log10() / 8.0).clamp(0.01, 1.0) * 592.0;
        for (i, (w, v, col)) in [(mark("The big network looks at everything"), all, PINK), (mark("Pick on the map first, then look"), few, TEAL)].iter().enumerate() {
            let y = 26.0 + 98.0 * i as f32;
            s.left(24.0, y + 6.0, 390.0, &tr(w), 15.0, c(INK));
            s.txt(530.0, y + 6.0, 200.0, &span(*v), 16.0, c(*col));
            s.fill(24.0, y + 28.0, 592.0, 32.0, 7.0, white(0.05));
            s.fill(24.0, y + 28.0, wide(*v), 32.0, 7.0, dim(*col, 0.85));
        }
        for i in 0..=8 {
            s.line((24.0 + 74.0 * i as f32, 218.0), (24.0 + 74.0 * i as f32, 226.0), 1.4, white(0.35));
        }
        s.line((24.0, 218.0), (616.0, 218.0), 1.2, white(0.25));
        s.txt(320.0, 242.0, 580.0, &tr("each mark: ten times longer"), 13.5, c(MUTED));
        s.txt(320.0, 272.0, 600.0, &trf("one close look: {} ms, comparing two places: {} ms", &[&"1", &"0.0001"]), 13.5, c(MUTED));
        s.result = trf("{} times faster", &[&if all / few < 9.95 { n1(all / few) } else { thousands((all / few).round() as u64) }]);
        return;
    }
    if s.n == 0 {
        // A wall of things, looked at one after the other.
        let at = ((s.t * 9.0) as usize).min(159);
        for i in 0..160 {
            let (x, y) = (236.0 + (i % 20) as f32 * 19.5, 46.0 + (i / 20) as f32 * 22.0);
            s.fill(x - 6.5, y - 6.5, 13.0, 13.0, 3.0, if i < at { dim(PINK, 0.75) } else if i == at { c(GOLD) } else { white(0.13) });
        }
        s.person(66.0, 128.0, 52.0, TEAL, 1.0);
        s.net(110.0, 92.0, 80.0, 84.0, &[3, 4, 3], s.turn(1.0) * 1.2);
        let k = s.on(1.8, 0.7);
        s.mono(320.0, 252.0, 580.0, &format!("{} × 1 ms = {} s", thousands(1_000_000), thousands(1000)), 19.0, dim(INK, k));
        s.txt(320.0, 280.0, 400.0, &span(1e6), 16.0, dim(PINK, s.on(2.8, 0.6)));
        return;
    }
    let (mx, my, mw, mh) = if s.n == 1 { (214.0, 40.0, 212.0, 200.0) } else { (24.0, 26.0, 300.0, 240.0) };
    let at = |p: (f32, f32)| (mx + 14.0 + p.0 * (mw - 28.0), my + 14.0 + p.1 * (mh - 28.0));
    s.fill(mx, my, mw, mh, 12.0, white(0.035));
    s.frame(mx, my, mw, mh, 12.0, white(0.14));
    let me = at(VISITOR);
    let far = |i: u32| { let p = thing(i); ((p.0 - VISITOR.0).powi(2) + (p.1 - VISITOR.1).powi(2)).sqrt() };
    let mut near: Vec<u32> = (0..90).collect();
    near.sort_by(|a, b| far(*a).total_cmp(&far(*b)));
    if s.n == 1 {
        for (x, col, side) in [(86.0, TEAL, 1.0f32), (554.0, BLUE, -1.0)] {
            // A tower, narrower towards the map.
            for j in 0..4 {
                let h = 104.0 - 20.0 * j as f32;
                let xx = x + side * (j as f32 * 21.0 - 10.0);
                s.fill(xx - 7.0, 140.0 - h / 2.0, 14.0, h, 4.0, dim(col, 0.35 + 0.18 * j as f32));
            }
            let k = s.on(if side > 0.0 { 2.6 } else { 0.6 }, 0.6);
            s.arrow((x + side * 72.0, 140.0), (x + side * 118.0, 140.0), k, 2.2, dim(col, 0.8));
        }
        s.person(38.0, 140.0, 34.0, TEAL, 1.0);
        poster(s, 606.0, 140.0, 40.0, 46.0, (s.t / 0.7) as usize % 5, 1.0);
        for i in 0..90 {
            let q = at(thing(i));
            s.dot(q.0, q.1, 3.6, dim(BLUE, 0.85 * s.on(0.9 + 0.025 * i as f32, 0.3)));
        }
        let k = s.on(3.2, 0.5);
        s.ring(me.0, me.1, 14.0, 1.6, dim(TEAL, 0.6 * k));
        s.dot(me.0, me.1, 7.0, dim(TEAL, k));
        s.txt(104.0, 262.0, 190.0, &tr("for people"), 15.0, c(TEAL));
        s.txt(536.0, 262.0, 190.0, &tr("for things"), 15.0, c(BLUE));
        s.txt(320.0, 262.0, 210.0, &tr("the same map"), 15.0, c(MUTED));
        return;
    }
    let k = s.on(0.8, 0.8);
    let reach = lerp(4.0, far(near[4]) * 272.0 + 12.0, s.on(1.4, 1.0));
    s.dot(me.0, me.1, reach, dim(GOLD, 0.12 * k));
    s.ring(me.0, me.1, reach, 1.6, dim(GOLD, k));
    for i in 0..90 {
        let q = at(thing(i));
        let hit = near[..5].contains(&i);
        s.dot(q.0, q.1, if hit { 5.0 } else { 3.6 }, if hit && s.t > 2.2 { c(GOLD) } else { dim(BLUE, 0.6) });
    }
    s.dot(me.0, me.1, 7.0, dim(TEAL, k));
    // The careful look puts the few in order.
    const FIT: [f32; 5] = [0.62, 0.35, 0.93, 0.48, 0.77];
    let sorted = s.on(4.0, 0.9);
    s.arrow((336.0, 146.0), (384.0, 146.0), s.on(2.4, 0.6), 2.2, c(GOLD));
    for i in 0..5 {
        let a = s.on(2.8 + 0.15 * i as f32, 0.4);
        let place = FIT.iter().filter(|v| **v > FIT[i]).count();
        let y = lerp(i as f32, place as f32, sorted) * 47.0 + 52.0;
        poster(s, 424.0, y, 40.0, 38.0, i, a);
        meter(s, 456.0, y - 8.0, 150.0, 16.0, FIT[i] * a, if place == 0 && sorted > 0.9 { GOLD } else { ORANGE }, a);
    }
}

/// Three groups of four, joined by a few bridges.
const JOINED: [(usize, usize); 18] = [(0, 1), (0, 2), (1, 2), (1, 3), (2, 3), (4, 5), (4, 6), (5, 6), (5, 7), (6, 7), (8, 9), (8, 10), (9, 10), (9, 11), (10, 11), (3, 4), (7, 8), (11, 0)];
fn beside(edges: &[(usize, usize)], i: usize) -> Vec<usize> {
    edges.iter().filter_map(|(a, b)| if *a == i { Some(*b) } else if *b == i { Some(*a) } else { None }).collect()
}
/// A walk by chance: the dots met, the start first.
fn wander(from: usize, which: usize, steps: usize) -> Vec<usize> {
    let mut v = vec![from];
    for k in 0..steps {
        let next = beside(&JOINED, v[k]);
        v.push(next[((hash01((which * 40 + k) as u32, 700 + from as u32) * next.len() as f32) as usize).min(next.len() - 1)]);
    }
    v
}
/// Places in the unit square after `rounds`: dots that meet on walks pull, all others push.
fn places(steps: usize, walks: usize, rounds: usize) -> [(f32, f32); 12] {
    let mut met = [[0.0f32; 12]; 12];
    for from in 0..12 {
        for w in 0..walks {
            let v = wander(from, w, steps);
            for a in &v {
                for b in &v {
                    if a != b {
                        met[*a][*b] += 1.0;
                    }
                }
            }
        }
    }
    let top = met.iter().flatten().copied().fold(1.0, f32::max);
    let mut p: [(f32, f32); 12] = std::array::from_fn(|i| (hash01(i as u32, 81) * 2.0 - 1.0, hash01(i as u32, 82) * 2.0 - 1.0));
    for _ in 0..rounds {
        let old = p;
        for i in 0..12 {
            let (mut fx, mut fy) = (0.0, 0.0);
            for j in (0..12).filter(|j| *j != i) {
                let (dx, dy) = (old[j].0 - old[i].0, old[j].1 - old[i].1);
                let f = 2.5 * (met[i][j] / top).powf(1.5) - 0.05 / (dx * dx + dy * dy + 0.02);
                fx += f * dx;
                fy += f * dy;
            }
            p[i].0 += (0.12 * fx).clamp(-0.12, 0.12);
            p[i].1 += (0.12 * fy).clamp(-0.12, 0.12);
        }
    }
    let ends = |f: fn(&(f32, f32)) -> f32| p.iter().map(f).fold((f32::MAX, f32::MIN), |m, v| (m.0.min(v), m.1.max(v)));
    let ((x0, x1), (y0, y1)) = (ends(|q| q.0), ends(|q| q.1));
    p.map(|q| ((q.0 - x0) / (x1 - x0).max(1e-3), (q.1 - y0) / (y1 - y0).max(1e-3)))
}
const GROUP: [u32; 3] = [TEAL, ORANGE, PURPLE];

fn node_map(s: &mut Stage) {
    // On a ring, in the order of `k` times the number.
    let ring = |i: usize, k: usize, x: f32, r: (f32, f32)| {
        let q = TAU * ((i * k) % 12) as f32 / 12.0;
        (x + r.0 * q.sin(), 146.0 - r.1 * q.cos())
    };
    if s.n == 0 && !s.hands {
        let u = soft(((s.t - 1.2) / 2.2).clamp(0.0, 1.0)) - soft(((s.t - 5.4) / 2.2).clamp(0.0, 1.0));
        let at = |i: usize| { let (a, b) = (ring(i, 5, 320.0, (190.0, 116.0)), ring(i, 1, 320.0, (190.0, 116.0))); (lerp(a.0, b.0, u), lerp(a.1, b.1, u)) };
        for (a, b) in JOINED {
            s.line(at(a), at(b), 2.0, white(0.3));
        }
        for i in 0..12 {
            let q = at(i);
            s.dot(q.0, q.1, 14.0, c(PANEL));
            s.ring(q.0, q.1, 14.0, 2.2, c(BLUE));
            // On the way the dots cross, and their numbers would too.
            s.mono(q.0, q.1, 26.0, &format!("{}", i + 1), 14.0, dim(INK, ((u * 2.0 - 1.0).abs() * 6.0 - 5.0).max(0.0)));
        }
        return;
    }
    if s.n == 1 && !s.hands {
        let at = |i: usize| ring(i, 1, 208.0, (170.0, 116.0));
        for (a, b) in JOINED {
            s.line(at(a), at(b), 2.0, white(0.2));
        }
        let walk = wander(1, 2, 6);
        let go = ((s.t - 0.8) / 0.8).clamp(0.0, 6.0);
        for k in 0..6 {
            let u = (go - k as f32).clamp(0.0, 1.0);
            if u > 0.0 {
                let (a, b) = (at(walk[k]), at(walk[k + 1]));
                s.line(a, (lerp(a.0, b.0, u), lerp(a.1, b.1, u)), 4.0, dim(GOLD, 0.7));
            }
        }
        for i in 0..12 {
            let q = at(i);
            let seen = walk.iter().take(go as usize + 1).any(|w| *w == i);
            s.dot(q.0, q.1, 14.0, c(PANEL));
            if seen {
                s.dot(q.0, q.1, 14.0, dim(GOLD, 0.35));
            }
            s.ring(q.0, q.1, 14.0, 2.2, c(if seen { GOLD } else { BLUE }));
            s.mono(q.0, q.1, 26.0, &format!("{}", i + 1), 14.0, c(INK));
        }
        let k = (go as usize).min(5);
        let (a, b, u) = (at(walk[k]), at(walk[k + 1]), go - k as f32);
        s.ring(lerp(a.0, b.0, u), lerp(a.1, b.1, u), 19.0, 2.4, c(GOLD));
        s.txt(520.0, 56.0, 210.0, &tr("met on this walk"), 15.0, c(GOLD));
        for (i, w) in walk.iter().enumerate().take(go as usize + 1) {
            let (x, y) = (454.0 + (i % 4) as f32 * 44.0, 108.0 + (i / 4) as f32 * 52.0);
            s.fill(x - 18.0, y - 18.0, 36.0, 36.0, 8.0, dim(GOLD, 0.2));
            s.mono(x, y, 32.0, &format!("{}", w + 1), 16.0, c(INK));
        }
        return;
    }
    let (steps, walks, rounds) = if s.hands {
        let a = s.slider(0, 2, &tr("Steps in a walk"), &n0(s.v[0]), 1.0, 12.0).round();
        let b = s.slider(1, 2, &tr("Walks from each dot"), &n0(s.v[1]), 1.0, 30.0).round();
        (a as usize, b as usize, 260)
    } else {
        (3, 6, ((s.t - 0.8).max(0.0) * 40.0).min(260.0) as usize)
    };
    let p = places(steps, walks, rounds);
    let at = |i: usize| (100.0 + p[i].0 * 440.0, 28.0 + p[i].1 * 238.0);
    for (a, b) in JOINED {
        s.line(at(a), at(b), 1.6, white(0.18));
    }
    let k = s.on(2.4, 1.2);
    for i in 0..12 {
        let q = at(i);
        s.dot(q.0, q.1, 13.0, c(PANEL));
        s.dot(q.0, q.1, 13.0, c(BLUE).mix(c(GROUP[i / 4]), k).with_alpha(0.4));
        s.ring(q.0, q.1, 13.0, 2.2, c(BLUE).mix(c(GROUP[i / 4]), k));
    }
    // How far apart, in parts of the whole map.
    let (mut near, mut far) = ((0.0, 0.0), (0.0, 0.0));
    for i in 0..12 {
        for j in 0..i {
            let d = ((p[i].0 - p[j].0).powi(2) + (p[i].1 - p[j].1).powi(2)).sqrt();
            let m = if i / 4 == j / 4 { &mut near } else { &mut far };
            *m = (m.0 + d, m.1 + 1.0);
        }
    }
    s.result = trf("Same group: {} apart. Different groups: {}", &[&n2(near.0 / near.1), &n2(far.0 / far.1)]);
}

/// Who knows whom: 0 and 1 share friends, 5 knows nearly everybody.
const CIRCLE: [(f32, f32); 11] = [(100.0, 76.0), (100.0, 216.0), (236.0, 40.0), (236.0, 146.0), (236.0, 228.0), (396.0, 146.0), (490.0, 40.0), (580.0, 100.0), (580.0, 196.0), (490.0, 256.0), (318.0, 270.0)];
const KNOWS: [(usize, usize); 16] = [(0, 2), (0, 3), (0, 4), (1, 2), (1, 3), (1, 4), (1, 10), (5, 2), (5, 3), (5, 4), (5, 6), (5, 7), (5, 8), (5, 9), (5, 10), (6, 7)];
/// Friends in common, and all friends of the two (without the two themselves).
fn shared(a: usize, b: usize) -> (Vec<usize>, Vec<usize>) {
    let (x, y) = (beside(&KNOWS, a), beside(&KNOWS, b));
    let all = (0..CIRCLE.len()).filter(|i| *i != a && *i != b && (x.contains(i) || y.contains(i))).collect();
    (x.iter().copied().filter(|i| y.contains(i)).collect(), all)
}
fn circle(s: &mut Stage, a: usize, b: usize, common: bool, all: bool, k: f32) {
    let (both, any) = shared(a, b);
    for (p, q) in KNOWS {
        let mine = [p, q].iter().any(|i| *i == a || *i == b);
        let hot = common && mine && (both.contains(&p) || both.contains(&q));
        let warm = all && mine;
        s.line(CIRCLE[p], CIRCLE[q], if hot { 3.0 } else { 1.8 }, if hot { dim(GOLD, 0.3 + 0.55 * k) } else if warm { dim(BLUE, 0.6 * k) } else { white(0.18) });
    }
    for (i, q) in CIRCLE.iter().enumerate() {
        let col = if i == a || i == b { TEAL } else if common && both.contains(&i) { GOLD } else if all && any.contains(&i) { BLUE } else { MUTED };
        s.dot(q.0, q.1, 19.0, c(PANEL));
        s.dot(q.0, q.1, 19.0, dim(col, 0.18));
        s.ring(q.0, q.1, 19.0, if i == a || i == b { 3.0 } else { 1.8 }, c(col));
        s.person(q.0, q.1 + 1.5, 16.0, col, 1.0);
    }
}

fn missing_links(s: &mut Stage) {
    if s.hands {
        let top = CIRCLE.len() - 1;
        let (mut a, mut b) = (s.v[0].round().clamp(0.0, top as f32) as usize, s.v[1].round().clamp(0.0, top as f32) as usize);
        for (i, q) in CIRCLE.iter().enumerate() {
            if s.click(q.0 - 21.0, q.1 - 21.0, 42.0, 42.0, &trf("person {}", &[&(i + 1)])) && i != b {
                (a, b) = (b, i);
            }
        }
        if a == b {
            b = (a + 1) % (top + 1);
        }
        (s.v[0], s.v[1]) = (a as f32, b as f32);
        circle(s, a, b, true, true, 1.0);
        let (both, any) = shared(a, b);
        let fit = both.len() as f32 / any.len().max(1) as f32;
        let joined = beside(&KNOWS, a).contains(&b);
        if !joined {
            s.dashed(CIRCLE[a], CIRCLE[b], dim(TEAL, 0.9));
        }
        s.result = if joined { tr("These two know each other already") } else { trf("Friends in common: {}. Friends in all: {}. They fit: {}", &[&both.len(), &any.len(), &n2(fit)]) };
        return;
    }
    match s.n {
        0 => {
            // Three lines are hidden, then found again.
            const HIDDEN: [(usize, usize); 3] = [(1, 3), (5, 2), (6, 7)];
            let (gone, back) = (s.on(1.4, 0.8), s.on(3.8, 0.8));
            for e in KNOWS {
                let (p, q) = (CIRCLE[e.0], CIRCLE[e.1]);
                if HIDDEN.contains(&e) {
                    s.line(p, q, 2.2, white(0.3 * (1.0 - gone)));
                    s.dashed(p, q, dim(PINK, 0.8 * gone * (1.0 - back)));
                    s.line(p, q, 3.0, dim(TEAL, 0.9 * back));
                    if gone > 0.5 && back < 0.5 {
                        s.txt((p.0 + q.0) / 2.0 + 16.0, (p.1 + q.1) / 2.0 - 16.0, 26.0, "?", 19.0, c(PINK));
                    }
                } else {
                    s.line(p, q, 1.8, white(0.22));
                }
            }
            for (i, q) in CIRCLE.iter().enumerate() {
                let a = s.on(0.05 * i as f32, 0.3);
                s.dot(q.0, q.1, 19.0, c(PANEL));
                s.ring(q.0, q.1, 19.0, 1.8, dim(BLUE, a));
                s.person(q.0, q.1 + 1.5, 16.0, BLUE, a);
            }
        }
        1 => {
            let k = s.on(0.8, 0.8);
            circle(s, 0, 1, k > 0.0, false, k);
            let a = s.on(2.4, 0.6);
            s.dashed((100.0, 97.0), (100.0, 195.0), dim(TEAL, a));
            s.txt(54.0, 146.0, 84.0, &trf("{} shared", &[&shared(0, 1).0.len()]), 14.5, dim(GOLD, a));
        }
        _ => {
            // The same three friends, out of few and out of many.
            for (r, b) in [1usize, 5].iter().enumerate() {
                let y = 84.0 + 122.0 * r as f32;
                let (both, any) = shared(0, *b);
                let a = s.on(0.4 + 1.8 * r as f32, 0.6);
                for (x, col) in [(44.0, TEAL), (98.0, if r == 0 { TEAL } else { PURPLE })] {
                    s.person(x, y, 36.0, col, a);
                }
                for i in 0..any.len() {
                    let k = s.on(0.8 + 1.8 * r as f32 + 0.1 * i as f32, 0.3);
                    let gold = i < both.len();
                    let x = 166.0 + 38.0 * i as f32;
                    s.dot(x, y, 16.0, dim(if gold { GOLD } else { BLUE }, 0.2 * k));
                    s.person(x, y + 1.0, 17.0, if gold { GOLD } else { BLUE }, k);
                }
                let k = s.on(1.7 + 1.8 * r as f32, 0.5);
                s.mono(548.0, y - 14.0, 150.0, &format!("{} ÷ {}", both.len(), any.len()), 17.0, dim(MUTED, k));
                s.mono(548.0, y + 16.0, 150.0, &n2(both.len() as f32 / any.len() as f32), 25.0, dim(if r == 0 { TEAL } else { MUTED }, k));
            }
            let k = s.on(4.4, 0.6);
            s.txt(240.0, 272.0, 210.0, &tr("friends in common"), 14.5, dim(GOLD, k));
            s.txt(450.0, 272.0, 190.0, &tr("other friends"), 14.5, dim(BLUE, k));
        }
    }
}

/// Alcohol (ethanol): letter and place of each atom, and its bonds.
const ATOMS: [(char, f32, f32); 9] = [('H', 104.0, 146.0), ('C', 204.0, 146.0), ('C', 320.0, 146.0), ('O', 436.0, 146.0), ('H', 526.0, 92.0), ('H', 204.0, 48.0), ('H', 204.0, 244.0), ('H', 320.0, 48.0), ('H', 320.0, 244.0)];
const BONDS: [(usize, usize); 8] = [(0, 1), (1, 2), (2, 3), (3, 4), (1, 5), (1, 6), (2, 7), (2, 8)];
/// Bonds from one atom to every other.
fn bonds_away(from: usize) -> [usize; 9] {
    let mut d = [usize::MAX; 9];
    d[from] = 0;
    for round in 0..8 {
        for i in 0..9 {
            if d[i] == round {
                for j in beside(&BONDS, i) {
                    d[j] = d[j].min(round + 1);
                }
            }
        }
    }
    d
}
fn atom_col(a: char) -> u32 {
    match a { 'C' => BLUE, 'O' => PINK, _ => TEAL }
}
fn atom(s: &mut Stage, i: usize, p: (f32, f32), size: f32, lit: f32, a: f32) {
    let col = atom_col(ATOMS[i].0);
    let r = size * if ATOMS[i].0 == 'H' { 0.8 } else { 1.0 };
    s.dot(p.0, p.1, r, c(PANEL).with_alpha(a));
    s.dot(p.0, p.1, r, dim(col, (0.1 + 0.45 * lit) * a));
    s.ring(p.0, p.1, r, 2.2, dim(col, (0.35 + 0.65 * lit) * a));
    s.mono(p.0, p.1, r * 2.0, &ATOMS[i].0.to_string(), size * 0.8, dim(INK, a * (0.4 + 0.6 * lit)));
}

fn molecules(s: &mut Stage) {
    let at = |i: usize| (ATOMS[i].1, ATOMS[i].2);
    if s.n == 2 && !s.hands {
        // Every atom drops into the sum.
        let count = |a: char| ATOMS.iter().filter(|q| q.0 == a).count();
        for i in 0..9 {
            let u = s.on(0.8 + 0.22 * i as f32, 0.9);
            let from = (28.0 + ATOMS[i].1 * 0.46, 18.0 + ATOMS[i].2 * 0.86);
            let row = match ATOMS[i].0 { 'C' => 0.0, 'O' => 1.0, _ => 2.0 };
            for (a, b) in BONDS {
                if a == i || b == i {
                    let o = if a == i { b } else { a };
                    let half = (lerp(from.0, 28.0 + ATOMS[o].1 * 0.46, 0.5), lerp(from.1, 18.0 + ATOMS[o].2 * 0.86, 0.5));
                    s.line(from, half, 2.0, white(0.28));
                }
            }
            atom(s, i, from, 17.0, 1.0, 1.0);
            if u > 0.0 && u < 1.0 {
                let to = (366.0, 86.0 + 60.0 * row);
                s.dot(lerp(from.0, to.0, u), lerp(from.1, to.1, u), 7.0, c(atom_col(ATOMS[i].0)));
            }
        }
        for (r, a) in ['C', 'O', 'H'].iter().enumerate() {
            let y = 86.0 + 60.0 * r as f32;
            let k = ATOMS.iter().enumerate().filter(|(i, q)| q.0 == *a && (s.t > 1.6 + 0.22 * *i as f32 || s.hands)).count();
            s.fill(342.0, y - 24.0, 92.0, 48.0, 8.0, dim(atom_col(*a), 0.2));
            s.mono(364.0, y, 30.0, &a.to_string(), 17.0, c(atom_col(*a)));
            s.mono(406.0, y, 40.0, &format!("{}", k.min(count(*a))), 22.0, c(INK));
        }
        let k = s.on(3.8, 0.6);
        s.arrow((444.0, 146.0), (488.0, 146.0), k, 2.2, white(0.6));
        // A glass of water.
        s.fill(515.0, 116.0, 70.0, 68.0, 6.0, dim(BLUE, 0.35 * k));
        s.poly(&[(510.0, 88.0), (514.0, 186.0), (586.0, 186.0), (590.0, 88.0)], 2.6, dim(INK, 0.7 * k));
        for i in 0..9u32 {
            let q = (524.0 + 52.0 * hash01(i, 3), 126.0 + 50.0 * hash01(i, 4) + 3.0 * (s.t * 1.4 + i as f32).sin());
            s.dot(q.0, q.1, 3.4, dim(ORANGE, 0.9 * k));
        }
        s.txt(550.0, 218.0, 166.0, &tr("it dissolves"), 15.5, dim(ORANGE, k));
        s.tick(550.0, 250.0, true, s.on(4.4, 0.4));
        s.txt(388.0, 262.0, 160.0, &tr("the sum"), 15.0, c(MUTED));
        return;
    }
    let (rounds, from) = if s.hands {
        let r = s.pick(0, 1, &tr("Rounds"), &n0(s.v[0]), 4);
        let mut from = s.v[1].round().clamp(0.0, 8.0) as usize;
        for i in 0..9 {
            let q = at(i);
            if s.click(q.0 - 28.0, q.1 - 28.0, 56.0, 56.0, &format!("{} {}", ATOMS[i].0, i + 1)) {
                from = i;
            }
        }
        s.v[1] = from as f32;
        (r as f32, from)
    } else if s.n == 1 {
        (((s.t - 0.8) / 1.5).clamp(0.0, 4.0), 0)
    } else {
        (0.0, 0)
    };
    let d = bonds_away(from);
    let knows = |i: usize| s.n == 0 && !s.hands || d[i] as f32 <= rounds.floor();
    let lit: Vec<bool> = (0..9).map(knows).collect();
    for (k, (a, b)) in BONDS.iter().enumerate() {
        let (p, q) = (at(*a), at(*b));
        let u = if s.n == 0 { s.on(0.9 + 0.2 * k as f32, 0.4) } else { 1.0 };
        let hot = s.n > 0 && lit[*a] && lit[*b];
        s.line(p, (lerp(p.0, q.0, u), lerp(p.1, q.1, u)), if hot { 4.0 } else { 3.0 }, if hot { dim(GOLD, 0.7) } else { white(0.3) });
        // News on its way to the chosen atom's circle of knowledge.
        let f = rounds.fract();
        if s.n == 1 && !s.hands && f > 0.0 {
            let (near, away) = if d[*a] < d[*b] { (*a, *b) } else { (*b, *a) };
            if d[near] as f32 <= rounds.floor() {
                let (p, q) = (at(away), at(near));
                s.dot(lerp(p.0, q.0, f), lerp(p.1, q.1, f), 5.0, c(GOLD));
            }
        }
    }
    for i in 0..9 {
        let a = if s.n == 0 { s.on(0.1 * i as f32, 0.4) } else { 1.0 };
        atom(s, i, at(i), 26.0, if lit[i] { 1.0 } else { 0.0 }, a);
    }
    if s.n > 0 {
        let q = at(from);
        s.ring(q.0, q.1, 31.0, 2.4, c(GOLD));
    }
    let known = lit.iter().filter(|v| **v).count();
    if s.n == 1 && !s.hands {
        s.txt(530.0, 196.0, 190.0, &tr("Rounds"), 15.0, c(MUTED));
        s.mono(530.0, 226.0, 80.0, &n0(rounds.floor()), 26.0, c(GOLD));
    }
    s.result = trf("Rounds: {}. This atom knows of {} of the {} atoms", &[&(rounds as usize), &known, &9]);
}

// ---- 30 work like a professional ----

/// Scores of runs that differ only in their seed.
fn score(seed: usize, sd: f32) -> f32 {
    82.0 + sd * gauss(seed as u32 + 3, 910)
}
/// How far the mean of `n` runs may be off (95%, Student's t), in spreads of one run.
fn off_by(n: usize) -> f32 {
    const T: [f32; 19] = [12.71, 4.30, 3.18, 2.78, 2.57, 2.45, 2.36, 2.31, 2.26, 2.23, 2.20, 2.18, 2.16, 2.14, 2.13, 2.12, 2.11, 2.10, 2.09];
    T[(n - 2).min(18)] / (n as f32).sqrt()
}

fn seeds(s: &mut Stage) {
    if s.n == 0 && !s.hands {
        let (x, y, w, h) = (56.0, 24.0, 420.0, 230.0);
        s.axes(x, y, w, h);
        let k = s.on(0.5, 3.4);
        for r in 0..2usize {
            let end = score(r + 1, 2.0);
            let line: Vec<(f32, f32)> = (0..=60).map(|i| {
                let u = i as f32 / 60.0;
                let v = end - 62.0 * (-5.2 * u).exp() + gauss(i, 920 + r as u32) * 2.4 * (1.0 - u);
                (x + u * w, y + h - (v - 15.0) / 75.0 * h)
            }).collect();
            let col = [TEAL, ORANGE][r];
            s.grow(&line, k, 3.0, c(col));
            let a = s.on(3.7 + 0.4 * r as f32, 0.4);
            let up = (score(1, 2.0) > score(2, 2.0)) == (r == 0);
            let q = line[60];
            s.dot(q.0, q.1, 5.5, dim(col, a));
            s.mono(554.0, q.1 + if up { -14.0 } else { 16.0 }, 110.0, &n1(end), 22.0, dim(col, a));
        }
        s.txt(x + w / 2.0, 276.0, 300.0, &tr("time"), 14.0, c(MUTED));
        s.txt(554.0, 128.0, 140.0, &tr("same model, same data"), 14.0, c(MUTED));
        return;
    }
    if s.n == 1 && !s.hands {
        for (r, seed) in [7u32, 7, 8].iter().enumerate() {
            let y = 62.0 + 80.0 * r as f32;
            let col = if *seed == 7 { TEAL } else { ORANGE };
            let a = s.on(0.3 + 0.9 * r as f32, 0.5);
            s.card(20.0, y - 22.0, 120.0, 44.0, col, a);
            s.txt(80.0, y, 108.0, &trf("seed {}", &[seed]), 16.0, dim(INK, a));
            for i in 0..7 {
                let k = s.on(0.7 + 0.9 * r as f32 + 0.12 * i as f32, 0.3);
                let v = hash01(i, 930 + seed);
                let x = 158.0 + 60.0 * i as f32;
                s.fill(x, y - 22.0, 54.0, 44.0, 6.0, dim(col, (0.08 + 0.55 * v) * k));
                s.mono(x + 27.0, y, 50.0, &n2(v), 15.0, dim(INK, k));
            }
            if r == 1 {
                s.tick(600.0, 102.0, true, s.on(2.6, 0.4));
            }
            if r == 2 {
                s.tick(600.0, 182.0, false, s.on(3.6, 0.4));
            }
        }
        return;
    }
    let (count, sd) = if s.hands {
        (s.slider(0, 2, &tr("Seeds"), &n0(s.v[0]), 1.0, 20.0).round() as usize, s.slider(1, 2, &tr("Amount of luck"), &n1(s.v[1]), 0.5, 4.0))
    } else {
        ((1.0 + 9.0 * s.on(0.6, 4.0)) as usize, 2.0)
    };
    let v: Vec<f32> = (0..count).map(|i| score(i, sd)).collect();
    let (m, _) = mean_sd(&v);
    // The spread of a sample: one less than the number of runs.
    let spread = if count > 1 { (v.iter().map(|q| (q - m).powi(2)).sum::<f32>() / (count - 1) as f32).sqrt() } else { 0.0 };
    let at = |v: f32| 40.0 + ((v - 72.0) / 20.0).clamp(0.0, 1.0) * 560.0;
    let base = 178.0;
    if count > 1 {
        s.fill(at(m - spread), 56.0, at(m + spread) - at(m - spread), base - 56.0, 8.0, dim(GOLD, 0.13));
        s.line((at(m), 50.0), (at(m), base), 2.6, c(GOLD));
    }
    s.line((40.0, base), (600.0, base), 1.4, white(0.35));
    for i in 0..=4 {
        let q = 72.0 + 5.0 * i as f32;
        s.line((at(q), base), (at(q), base + 7.0), 1.4, white(0.35));
        s.mono(at(q), base + 20.0, 60.0, &n0(q), 14.0, c(MUTED));
    }
    // Runs that land on the same spot stand on each other.
    for (i, q) in v.iter().enumerate() {
        let up = v[..i].iter().filter(|o| (at(**o) - at(*q)).abs() < 13.0).count();
        s.dot(at(*q), base - 11.0 - 15.0 * up as f32, 6.5, c(TEAL));
    }
    if count > 1 {
        s.txt(180.0, 238.0, 270.0, &trf("mean {}", &[&n1(m)]), 18.0, c(GOLD));
        s.txt(460.0, 238.0, 270.0, &trf("spread {}", &[&n1(spread)]), 18.0, dim(GOLD, 0.75));
    }
    s.txt(320.0, 270.0, 400.0, &trf("runs: {}", &[&count]), 14.5, c(TEAL));
    s.result = if count < 2 { tr("One run says nothing about the spread") } else { trf("The true mean is about {}, give or take {}", &[&n1(m), &n1(off_by(count) * spread)]) };
}

const NOTES: [(&str, u32); 4] = [(mark("data"), TEAL), (mark("settings"), BLUE), (mark("code"), PURPLE), (mark("result"), ORANGE)];
/// How many of each were in use that week.
const USED: [usize; 3] = [3, 12, 5];

fn little_run(s: &mut Stage, x: f32, y: f32, w: f32, h: f32, i: u32, col: u32, a: f32) {
    s.fill(x, y, w, h, 7.0, white(0.04 * a));
    s.frame(x, y, w, h, 7.0, dim(col, 0.5 * a));
    let speed = 2.5 + 4.0 * hash01(i, 941);
    let line: Vec<(f32, f32)> = (0..=24).map(|j| j as f32 / 24.0).map(|u| (x + 8.0 + u * (w - 16.0), y + h - 8.0 - (h - 16.0) * (0.9 - 0.25 * hash01(i, 942)) * (1.0 - (-speed * u).exp()))).collect();
    s.poly(&line, 2.2, dim(col, a));
}

fn run_log(s: &mut Stage) {
    if s.hands {
        let mut on = bits(s.v[0], 4);
        for (i, (w, col)) in NOTES.iter().enumerate() {
            let y = 14.0 + 68.0 * i as f32;
            if s.click(20.0, y, 230.0, 58.0, &tr(w)) {
                on ^= 1 << i;
            }
            let lit = on >> i & 1 == 1;
            s.card(20.0, y, 230.0, 58.0, if lit { *col } else { MUTED }, if lit { 1.0 } else { 0.5 });
            switch(s, 32.0, y + 29.0, lit);
            s.left(78.0, y + 29.0, 112.0, &tr(w), 15.5, c(INK));
            if i < 3 {
                s.mono(218.0, y + 29.0, 50.0, &format!("× {}", if lit { 1 } else { USED[i] }), 15.0, c(if lit { MUTED } else { PINK }));
            }
        }
        s.v[0] = on as f32;
        let has = |i: usize| on >> i & 1 == 1;
        let left: usize = (0..3).map(|i| if has(i) { 1 } else { USED[i] }).product();
        // Every run of the week is a dot; those that fit the notes are lit.
        for i in 0..180 {
            let of = [i % 3, i / 15, (i / 3) % 5];
            let fits = (0..3).all(|k| !has(k) || of[k] == [1, 5, 2][k]);
            let (x, y) = (292.0 + (i % 15) as f32 * 22.5, 28.0 + (i / 15) as f32 * 20.0);
            s.dot(x, y, if fits { 6.5 } else { 4.0 }, if fits { c(GOLD) } else { white(0.13) });
        }
        s.txt(450.0, 276.0, 330.0, &if left == 1 { tr("exactly one run fits") } else { trf("it could be any of {} runs", &[&left]) }, 16.0, c(if left == 1 { TEAL } else { GOLD }));
        s.result = match (left, has(3)) {
            (1, true) => tr("You can repeat it, and check the result"),
            (1, false) => tr("You can repeat it, but not check if it is the same"),
            _ => trf("{} × {} × {} = {} runs to try", &[&if has(0) { 1 } else { 3 }, &if has(1) { 1 } else { 12 }, &if has(2) { 1 } else { 5 }, &left]),
        };
        return;
    }
    match s.n {
        0 => {
            let a = s.on(0.2, 0.6);
            s.txt(130.0, 28.0, 200.0, &tr("Monday"), 16.0, dim(MUTED, a));
            little_run(s, 30.0, 52.0, 200.0, 150.0, 4, TEAL, a);
            s.mono(130.0, 232.0, 180.0, "91%", 28.0, dim(TEAL, a));
            let k = s.on(1.8, 0.6);
            s.txt(446.0, 28.0, 300.0, &tr("Friday"), 16.0, dim(MUTED, k));
            for i in 0..12u32 {
                let (x, y) = (278.0 + (i % 4) as f32 * 86.0, 52.0 + (i / 4) as f32 * 70.0);
                let k = s.on(2.0 + 0.1 * i as f32, 0.4);
                let hot = ((s.t * 1.6) as u32 * 5) % 12 == i;
                little_run(s, x, y, 78.0, 60.0, i, if hot { GOLD } else { MUTED }, k * if hot { 1.0 } else { 0.7 });
            }
            s.txt(446.0, 276.0, 60.0, "?", 24.0, dim(GOLD, s.on(3.2, 0.5)));
        }
        1 => {
            const ROWS: [[&str; 4]; 3] = [["v2", "rate 0.01  seed 1", "a41c", "88%"], ["v3", "rate 0.003  seed 1", "a41c", "91%"], ["v3", "rate 0.003  seed 2", "b07e", "90%"]];
            const WIDE: [(f32, f32); 4] = [(20.0, 100.0), (128.0, 252.0), (388.0, 110.0), (506.0, 114.0)];
            for (j, (w, col)) in NOTES.iter().enumerate() {
                let (x, wd) = WIDE[j];
                let a = s.on(0.4 + 0.9 * j as f32, 0.5);
                s.fill(x, 24.0, wd, 42.0, 8.0, dim(*col, 0.3 * a));
                s.txt(x + wd / 2.0, 45.0, wd - 8.0, &tr(w), 15.5, dim(INK, a));
                for (r, row) in ROWS.iter().enumerate() {
                    let y = 78.0 + 62.0 * r as f32;
                    let k = s.on(0.7 + 0.9 * j as f32 + 0.15 * r as f32, 0.4);
                    s.fill(x, y, wd, 52.0, 8.0, dim(*col, if r == 1 { 0.2 } else { 0.08 } * k));
                    s.mono(x + wd / 2.0, y + 26.0, wd - 8.0, row[j], 15.5, dim(INK, k));
                }
            }
            s.frame(14.0, 134.0, 612.0, 64.0, 11.0, dim(GOLD, s.on(4.4, 0.6)));
        }
        _ => {
            for r in 0..2 {
                let y = 34.0 + 138.0 * r as f32;
                for (j, (w, col)) in NOTES.iter().enumerate().take(3) {
                    let x = 24.0 + 104.0 * j as f32;
                    let a = s.on(0.3 + 1.8 * r as f32 + 0.2 * j as f32, 0.4);
                    let gone = r == 1 && j == 1;
                    s.card(x, y, 96.0, 92.0, if gone { PINK } else { *col }, a * if gone { 0.6 } else { 1.0 });
                    if gone {
                        s.txt(x + 48.0, y + 40.0, 60.0, "?", 30.0, dim(PINK, a));
                    } else {
                        s.tick(x + 48.0, y + 38.0, true, a);
                    }
                    s.txt(x + 48.0, y + 74.0, 90.0, &tr(w), 13.5, dim(INK, a));
                }
                let k = s.on(1.2 + 1.8 * r as f32, 0.6);
                if r == 0 {
                    s.arrow((342.0, y + 46.0), (398.0, y + 46.0), k, 2.4, c(TEAL));
                    little_run(s, 410.0, y, 120.0, 92.0, 4, TEAL, k);
                    s.mono(578.0, y + 34.0, 80.0, "91%", 21.0, dim(TEAL, k));
                    s.tick(578.0, y + 64.0, true, k);
                } else {
                    for i in 0..6u32 {
                        let (x, yy) = (410.0 + (i % 3) as f32 * 71.0, y + (i / 3) as f32 * 48.0);
                        s.arrow((336.0, y + 46.0), (402.0, y + 22.0 + 48.0 * (i / 3) as f32), k, 1.6, dim(PINK, 0.35));
                        little_run(s, x, yy, 64.0, 42.0, i, PINK, 0.8 * s.on(3.2 + 0.12 * i as f32, 0.4));
                    }
                }
            }
        }
    }
}

/// The file: four things and their prices.
const PRICES: [(&str, u32); 4] = [("apple", 3), ("bread", 5), ("cheese", 9), ("milk", 2)];
fn csv(change: Option<(usize, u32)>) -> String {
    let mut out = String::from("name,price\n");
    for (i, (w, p)) in PRICES.iter().enumerate() {
        let p = match change { Some((r, v)) if r == i => v, _ => *p };
        out += &format!("{w},{p}\n");
    }
    out
}
/// The first eight signs of the file's SHA-256.
fn print_of(text: &str) -> String {
    crate::catalog::sha256::hex(text.as_bytes())[..8].to_string()
}
fn sheet(s: &mut Stage, x: f32, y: f32, text: &str, col: u32, hot: Option<usize>, a: f32) {
    s.card(x, y, 220.0, 196.0, col, 0.7 * a);
    for (i, row) in text.lines().enumerate() {
        let ry = y + 22.0 + 38.0 * i as f32;
        if hot == Some(i) {
            s.fill(x + 8.0, ry - 16.0, 204.0, 32.0, 6.0, dim(GOLD, 0.25 * a));
        }
        s.code(x + 22.0, ry, 180.0, row, 17.0, dim(if hot == Some(i) { GOLD } else if i == 0 { MUTED } else { INK }, a));
    }
}
/// A code sign by sign; where it differs from `other` it is lit.
fn prints(s: &mut Stage, x: f32, y: f32, code: &str, other: &str, col: u32, a: f32) {
    for (i, (p, q)) in code.chars().zip(other.chars()).enumerate() {
        let cx = x + 32.0 * i as f32;
        let col = if p == q { col } else { PINK };
        s.fill(cx, y - 19.0, 29.0, 38.0, 6.0, dim(col, 0.2 * a));
        s.mono(cx + 14.5, y, 27.0, &p.to_string(), 19.0, dim(INK, a));
    }
}

fn data_versions(s: &mut Stage) {
    let first = csv(None);
    let code = print_of(&first);
    if s.hands {
        let row = s.pick(0, 2, &tr("Row"), &n0(s.v[0] + 1.0), 3);
        let price = s.pick(1, 2, &tr("Price"), &n0(s.v[1]), 9) as u32;
        let now = csv(Some((row, price)));
        let new = print_of(&now);
        let same = new == code;
        sheet(s, 30.0, 40.0, &now, if same { TEAL } else { GOLD }, Some(row + 1), 1.0);
        s.txt(140.0, 20.0, 200.0, "data.csv", 15.0, c(MUTED));
        s.mono(140.0, 262.0, 220.0, &format!("{} → {}", PRICES[row].1, price), 17.0, c(if same { MUTED } else { GOLD }));
        s.txt(464.0, 52.0, 290.0, &tr("in the log"), 15.0, c(TEAL));
        prints(s, 338.0, 88.0, &code, &code, TEAL, 1.0);
        s.txt(464.0, 160.0, 290.0, &tr("this file"), 15.0, c(if same { TEAL } else { PINK }));
        prints(s, 338.0, 196.0, &new, &code, TEAL, 1.0);
        s.tick(464.0, 246.0, same, 1.0);
        s.result = if same { tr("The same code: it is the same data") } else { trf("Another code, so other data: row {}", &[&(row + 1)]) };
        return;
    }
    match s.n {
        0 => {
            let k = s.on(2.0, 0.5);
            for i in 0..2 {
                let x = 60.0 + 300.0 * i as f32;
                let a = s.on(0.2 + 0.7 * i as f32, 0.5);
                let changed = i == 1 && k > 0.5;
                s.txt(x + 110.0, 26.0, 200.0, "data.csv", 17.0, dim(INK, a));
                sheet(s, x, 50.0, &if changed { csv(Some((1, 6))) } else { first.clone() }, if i == 0 { TEAL } else { GOLD }, if changed { Some(2) } else { None }, a);
            }
            s.arrow((288.0, 148.0), (352.0, 148.0), s.on(0.8, 0.5), 2.4, white(0.5));
            s.mono(470.0, 272.0, 200.0, "5 → 6", 18.0, dim(GOLD, k));
        }
        1 => {
            // Row by row the code is stirred again; at the end it stands.
            let lines: Vec<&str> = first.lines().collect();
            let read = (((s.t - 0.4) / 0.85).max(0.0) as usize).min(5);
            let part: String = lines[..read].iter().map(|r| format!("{r}\n")).collect();
            sheet(s, 30.0, 46.0, &first, TEAL, if read < 5 { Some(read) } else { None }, 1.0);
            s.txt(140.0, 24.0, 200.0, "data.csv", 15.0, c(MUTED));
            s.arrow((262.0, 144.0), (324.0, 144.0), 1.0, 2.4, c(GOLD));
            let now = print_of(&part);
            prints(s, 340.0, 144.0, &now, &now, if read == 5 { TEAL } else { MUTED }, if read == 0 { 0.25 } else { 1.0 });
            s.txt(466.0, 98.0, 290.0, &tr("checksum"), 16.0, c(if read == 5 { TEAL } else { MUTED }));
            s.tick(466.0, 194.0, true, s.on(4.8, 0.4));
        }
        _ => {
            let other = print_of(&csv(Some((1, 6))));
            for (r, (row, now)) in [("bread,5", &code), ("bread,6", &other)].iter().enumerate() {
                let y = 86.0 + 106.0 * r as f32;
                let a = s.on(0.3 + 1.4 * r as f32, 0.5);
                s.card(28.0, y - 28.0, 200.0, 56.0, if r == 0 { TEAL } else { GOLD }, a);
                s.code(62.0, y, 150.0, row, 21.0, dim(INK, a));
                s.arrow((242.0, y), (316.0, y), s.on(0.8 + 1.4 * r as f32, 0.5), 2.4, white(0.55));
                prints(s, 334.0, y, now, &code, TEAL, s.on(1.1 + 1.4 * r as f32, 0.5));
            }
            let same = code.chars().zip(other.chars()).filter(|(a, b)| a == b).count();
            s.txt(462.0, 256.0, 320.0, &trf("{} of {} signs are different", &[&(8 - same), &8]), 15.5, dim(PINK, s.on(3.4, 0.5)));
        }
    }
}

/// What two people say about text `i` of 20: each says yes 14 times, and 16 times they agree.
fn verdicts(i: usize) -> (bool, bool) {
    match (i * 7 + 2) % 20 { 0 | 1 => (true, false), 2 | 3 => (false, true), 4..=7 => (false, false), _ => (true, true) }
}
/// Agreement by chance if both say yes with chance `p`, and what is left beyond it.
fn kappa(p: f32, agree: f32) -> (f32, f32) {
    let chance = p * p + (1.0 - p) * (1.0 - p);
    (chance, (agree - chance) / (1.0 - chance))
}
/// A square cut by how often each says yes: the two corners where they agree are lit.
fn chance_square(s: &mut Stage, x: f32, y: f32, side: f32, p: f32, a: f32) {
    let q = side * p;
    s.fill(x, y, side, side, 4.0, white(0.05 * a));
    s.fill(x, y, q, q, 4.0, dim(TEAL, 0.5 * a));
    s.fill(x + q, y + q, side - q, side - q, 4.0, dim(PINK, 0.5 * a));
    s.line((x + q, y), (x + q, y + side), 1.4, white(0.4 * a));
    s.line((x, y + q), (x + side, y + q), 1.4, white(0.4 * a));
    s.frame(x, y, side, side, 4.0, white(0.35 * a));
}
/// From nothing to always: chance, what was reached, and kappa as the part of the way between.
fn way_beyond(s: &mut Stage, x: f32, y: f32, w: f32, chance: f32, agree: f32, k: f32) {
    s.fill(x, y, w, 30.0, 7.0, white(0.06));
    s.fill(x, y, (w * chance).max(1.0), 30.0, 7.0, dim(MUTED, 0.5));
    let (lo, hi) = (chance.min(agree), chance.max(agree));
    s.fill(x + w * lo, y, (w * (hi - lo) * k).max(1.0), 30.0, 3.0, dim(if agree >= chance { TEAL } else { PINK }, 0.9));
    s.line((x + w * chance, y - 7.0), (x + w * chance, y + 37.0), 2.2, c(INK));
}

fn labelling(s: &mut Stage) {
    if s.hands {
        let p = (s.slider(0, 2, &tr("Both say yes"), &format!("{}%", n0(s.v[0])), 50.0, 95.0) / 100.0 * 100.0).round() / 100.0;
        // With that many yes on both sides they cannot agree less often than this.
        let agree = ((s.slider(1, 2, &tr("They agree"), &format!("{}%", n0(s.v[1])), 0.0, 100.0)).round() / 100.0).max(2.0 * p - 1.0);
        s.v[1] = agree * 100.0;
        let (chance, k) = kappa(p, agree);
        chance_square(s, 36.0, 26.0, 160.0, p, 1.0);
        s.txt(36.0 + 80.0 * p, 26.0 + 80.0 * p, 100.0 * p, &tr("both yes"), 14.0, c(INK));
        s.txt(116.0, 208.0, 190.0, &trf("by chance: {}", &[&pct(chance)]), 15.0, c(MUTED));
        s.txt(424.0, 34.0, 370.0, &trf("they agree: {}", &[&pct(agree)]), 17.0, c(TEAL));
        way_beyond(s, 240.0, 74.0, 370.0, chance, agree, 1.0);
        s.mono(424.0, 142.0, 370.0, &format!("({} − {}) ÷ (1 − {})", n2(agree), n2(chance), n2(chance)), 15.0, c(MUTED));
        s.mono(340.0, 200.0, 180.0, &n2(k), 32.0, c(if k >= 0.6 { TEAL } else if k > 0.2 { GOLD } else { PINK }));
        s.txt(532.0, 192.0, 170.0, &if k >= 0.8 { tr("very good") } else if k >= 0.6 { tr("good") } else if k > 0.2 { tr("write clearer rules") } else { tr("hardly better than chance") }, 15.0, c(INK));
        s.txt(340.0, 236.0, 120.0, "kappa", 14.0, c(MUTED));
        s.result = trf("By chance {}, in truth {}: kappa {}", &[&pct(chance), &pct(agree), &n2(k)]);
        return;
    }
    if s.n == 2 {
        let (chance, k) = kappa(0.7, 0.8);
        way_beyond(s, 40.0, 84.0, 560.0, chance, 0.8, s.on(1.6, 1.0));
        s.txt(40.0 + 280.0 * chance, 48.0, 300.0, &trf("by chance: {}", &[&pct(chance)]), 15.5, c(MUTED));
        s.txt(40.0 + 560.0 * 0.69, 142.0, 150.0, &tr("beyond chance"), 15.0, dim(TEAL, s.on(2.4, 0.5)));
        s.line((488.0, 77.0), (488.0, 121.0), 2.2, dim(TEAL, s.on(1.0, 0.5)));
        s.mono(526.0, 60.0, 80.0, "80%", 16.0, dim(TEAL, s.on(1.0, 0.5)));
        let a = s.on(3.0, 0.6);
        s.mono(250.0, 216.0, 360.0, "(0.80 − 0.58) ÷ (1 − 0.58) =", 18.0, dim(MUTED, a));
        s.mono(490.0, 214.0, 100.0, &n2(k), 32.0, dim(GOLD, a));
        s.txt(490.0, 250.0, 120.0, "kappa", 15.0, dim(GOLD, a));
        return;
    }
    let small = s.n == 1;
    let k = if small { s.on(0.2, 0.8) } else { 0.0 };
    let step = lerp(26.0, 17.0, k);
    let x0 = lerp(88.0, 74.0, k);
    for (r, col) in [TEAL, ORANGE].iter().enumerate() {
        let y = 118.0 + 76.0 * r as f32;
        s.person(lerp(44.0, 36.0, k), y, 32.0, *col, 1.0);
        for i in 0..20 {
            let (a, b) = verdicts(i);
            let a_yes = if r == 0 { a } else { b };
            let on = if small { 1.0 } else { s.on(1.0 + 0.12 * i as f32 + 0.5 * r as f32, 0.3) };
            let x = x0 + step * i as f32 + step / 2.0;
            let rad = lerp(9.0, 6.4, k);
            s.dot(x, y, rad, dim(if a_yes { TEAL } else { PINK }, 0.85 * on));
            if r == 0 {
                if !small {
                    let k = s.on(0.04 * i as f32, 0.3);
                    s.fill(x - 9.0, 38.0, 18.0, 28.0, 2.5, white(0.14 * k));
                    for j in 0..4 {
                        s.fill(x - 5.5, 43.0 + 5.0 * j as f32, 11.0 * (0.55 + 0.45 * hash01((i * 4 + j) as u32, 961)), 2.0, 1.0, dim(INK, 0.55 * k));
                    }
                } else if a != b {
                    s.frame(x - 9.0, y - 15.0, 18.0, 106.0, 7.0, dim(GOLD, s.on(1.0, 0.5)));
                }
            }
        }
    }
    if small {
        s.txt(244.0, 46.0, 330.0, &trf("they agree: {}", &[&"16 / 20"]), 17.0, dim(TEAL, s.on(1.2, 0.5)));
        let a = s.on(2.4, 0.7);
        chance_square(s, 454.0, 62.0, 150.0, 0.7, a);
        s.mono(454.0 + 52.0, 62.0 + 52.0, 90.0, "49%", 17.0, dim(INK, a));
        s.mono(454.0 + 127.0, 62.0 + 127.0, 42.0, "9%", 15.0, dim(INK, a));
        s.txt(529.0, 238.0, 200.0, &trf("by chance: {}", &[&pct(kappa(0.7, 0.8).0)]), 16.0, dim(GOLD, s.on(3.2, 0.5)));
        s.txt(529.0, 38.0, 190.0, &tr("70% yes from each"), 14.0, dim(MUTED, a));
    } else {
        for (i, (w, col)) in [(mark("friendly"), TEAL), (mark("not friendly"), PINK)].iter().enumerate() {
            let x = 200.0 + 220.0 * i as f32;
            let a = s.on(1.0, 0.5);
            s.dot(x - 88.0, 254.0, 8.0, dim(*col, 0.85 * a));
            s.left(x - 72.0, 254.0, 180.0, &tr(w), 15.0, dim(INK, a));
        }
    }
}

const IDEAS: [(&str, f32); 3] = [(mark("more data"), 4.0), (mark("dropout"), -2.0), (mark("bigger model"), 3.0)];
const START: f32 = 80.0;
fn with_ideas(on: usize) -> f32 {
    START + (0..3).filter(|i| on >> i & 1 == 1).map(|i| IDEAS[i].1).sum::<f32>()
}
fn signed(v: f32) -> String {
    if v > 0.0 { format!("+{}", n0(v)) } else { n0(v) }
}
/// A score as a column on a scale that begins at 76.
fn score_column(s: &mut Stage, x: f32, w: f32, v: f32, col: u32, a: f32) {
    let h = (v - 76.0) / 12.0 * 190.0 * a;
    s.fill(x - w / 2.0, 244.0 - h, w, h.max(1.0), 6.0, dim(col, 0.75 * a));
    s.mono(x, 230.0 - h, w + 24.0, &n0(v), 18.0, dim(INK, a));
}

fn one_change(s: &mut Stage) {
    let start_line = 244.0 - (START - 76.0) / 12.0 * 190.0;
    if s.hands {
        let mut on = bits(s.v[0], 3);
        let mut tried = bits(s.v[1], 3);
        for (i, (w, v)) in IDEAS.iter().enumerate() {
            let y = 24.0 + 82.0 * i as f32;
            if s.click(24.0, y, 300.0, 66.0, &tr(w)) {
                on ^= 1 << i;
            }
            let lit = on >> i & 1 == 1;
            if on == 1 << i {
                tried |= 1 << i;
            }
            s.card(24.0, y, 300.0, 66.0, if lit { TEAL } else { MUTED }, if lit { 1.0 } else { 0.6 });
            switch(s, 38.0, y + 33.0, lit);
            s.left(86.0, y + 33.0, 160.0, &tr(w), 15.5, c(INK));
            // Its own number is known only after it was tried alone.
            let known = tried >> i & 1 == 1;
            s.mono(286.0, y + 33.0, 60.0, &if known { signed(*v) } else { "?".to_string() }, 20.0, c(if !known { MUTED } else if *v > 0.0 { TEAL } else { PINK }));
        }
        (s.v[0], s.v[1]) = (on as f32, tried as f32);
        let now = with_ideas(on);
        s.dashed((360.0, start_line), (616.0, start_line), white(0.45));
        s.line((360.0, 244.0), (616.0, 244.0), 1.3, white(0.3));
        score_column(s, 424.0, 74.0, START, MUTED, 1.0);
        score_column(s, 548.0, 74.0, now, if now > START { TEAL } else if now < START { PINK } else { MUTED }, 1.0);
        s.txt(424.0, 266.0, 118.0, &tr("before"), 14.5, c(MUTED));
        s.txt(548.0, 266.0, 118.0, &tr("after"), 14.5, c(INK));
        let d = signed(now - START);
        s.result = match on.count_ones() {
            0 => tr("Nothing changed"),
            1 => trf("This idea alone: {}", &[&d]),
            _ => trf("Together: {}. Which idea was it?", &[&d]),
        };
        return;
    }
    s.line((44.0, 244.0), (600.0, 244.0), 1.3, white(0.3));
    match s.n {
        0 => {
            score_column(s, 130.0, 90.0, START, MUTED, s.on(0.2, 0.6));
            for (i, (w, _)) in IDEAS.iter().enumerate() {
                let k = s.on(1.0 + 0.4 * i as f32, 0.5);
                let y = 46.0 + 48.0 * i as f32;
                s.card(212.0, y - 21.0, 190.0, 42.0, BLUE, k);
                s.txt(307.0, y, 176.0, &tr(w), 15.0, dim(INK, k));
                s.arrow((406.0, y), (454.0, 112.0), k, 1.8, dim(BLUE, 0.7));
            }
            s.dashed((176.0, start_line), (464.0, start_line), white(0.35));
            let k = s.on(2.6, 0.7);
            score_column(s, 512.0, 90.0, with_ideas(7), TEAL, k);
            s.txt(130.0, 268.0, 160.0, &tr("before"), 15.0, c(MUTED));
            s.txt(512.0, 268.0, 160.0, &tr("after"), 15.0, dim(INK, k));
            s.mono(585.0, 150.0, 50.0, "+5", 22.0, dim(TEAL, s.on(3.2, 0.4)));
        }
        1 => {
            s.dashed((44.0, start_line), (600.0, start_line), white(0.4));
            score_column(s, 100.0, 76.0, START, MUTED, 1.0);
            s.txt(100.0, 268.0, 126.0, &tr("before"), 14.5, c(MUTED));
            for (i, (w, v)) in IDEAS.iter().enumerate() {
                let x = 246.0 + 146.0 * i as f32;
                let k = s.on(0.8 + 1.2 * i as f32, 0.6);
                score_column(s, x, 76.0, with_ideas(1 << i), if *v > 0.0 { TEAL } else { PINK }, k);
                s.txt(x, 268.0, 136.0, &tr(w), 14.5, dim(INK, k));
                s.mono(x, 30.0, 80.0, &signed(*v), 22.0, dim(if *v > 0.0 { TEAL } else { PINK }, s.on(1.3 + 1.2 * i as f32, 0.4)));
            }
        }
        _ => {
            let full = with_ideas(7);
            let line = 244.0 - (full - 76.0) / 12.0 * 190.0;
            s.dashed((44.0, line), (600.0, line), white(0.4));
            score_column(s, 100.0, 76.0, full, BLUE, 1.0);
            s.txt(100.0, 268.0, 126.0, &tr("everything"), 14.5, c(BLUE));
            for (i, (w, v)) in IDEAS.iter().enumerate() {
                let x = 246.0 + 146.0 * i as f32;
                let k = s.on(0.8 + 1.2 * i as f32, 0.6);
                // Needed if the score falls without it.
                score_column(s, x, 76.0, with_ideas(7 ^ (1 << i)), if *v > 0.0 { PINK } else { TEAL }, k);
                s.txt(x, 268.0, 136.0, &trf("without {}", &[&tr(w)]), 14.0, dim(INK, k));
                s.txt(x, 26.0, 136.0, &if *v > 0.0 { tr("keep it") } else { tr("leave it out") }, 15.0, dim(if *v > 0.0 { MUTED } else { TEAL }, s.on(1.3 + 1.2 * i as f32, 0.4)));
            }
        }
    }
}

/// Name, bits for the range, bits for the digits.
const KINDS: [(&str, usize, i32); 3] = [("float32", 8, 23), ("float16", 5, 10), ("bf16", 8, 7)];
/// `v` rounded to the digits a kind of number has.
fn rounded(v: f64, digits: i32) -> f64 {
    let gap = 2f64.powi(v.abs().max(1e-30).log2().floor() as i32 - digits);
    (v / gap).round_ties_even() * gap
}
/// A weight that starts at 1 and gets 1,000 equal steps.
fn climb(step: f64, digits: i32) -> Vec<f64> {
    let mut v = vec![1.0];
    for i in 0..1000 {
        v.push(rounded(v[i] + step, digits));
    }
    v
}
/// The climb in a box: the true way dashed, the kind's own way drawn up to `k`.
#[allow(clippy::too_many_arguments)]
fn climb_chart(s: &mut Stage, x: f32, y: f32, w: f32, h: f32, step: f64, kind: usize, col: u32, k: f32) {
    let v = climb(step, KINDS[kind].2);
    let pts: Vec<(f32, f32)> = (0..=100).map(|i| (x + w * i as f32 / 100.0, y + h - (((v[i * 10] - 1.0) / (step * 1000.0 * 1.6)) as f32).clamp(0.0, 1.0) * h)).collect();
    s.grow(&pts, k, 3.4, c(col));
}

fn half_numbers(s: &mut Stage) {
    if s.hands {
        const STEPS: [f64; 4] = [0.0001, 0.001, 0.003, 0.01];
        let kind = s.v[0].round().clamp(0.0, 2.0) as usize;
        let kind = s.pick(0, 2, &tr("Kind of number"), KINDS[kind].0, 2);
        let q = STEPS[s.v[1].round().clamp(0.0, 3.0) as usize];
        let step = STEPS[s.pick(1, 2, &tr("One step"), &format!("{q}"), 3)];
        let (x, y, w, h) = (54.0, 24.0, 330.0, 220.0);
        s.axes(x, y, w, h);
        s.dashed((x, y + h), (x + w, y + h - h / 1.6), dim(MUTED, 0.9));
        let end = climb(step, KINDS[kind].2)[1000];
        let want = 1.0 + step * 1000.0;
        let good = ((end - want) / (want - 1.0)).abs() < 0.05;
        climb_chart(s, x, y, w, h, step, kind, if good { TEAL } else { PINK }, 1.0);
        s.txt(x + w / 2.0, 266.0, 320.0, &trf("{} steps", &[&thousands(1000)]), 14.0, c(MUTED));
        s.txt(510.0, 34.0, 220.0, &tr("the weight should be"), 14.0, c(MUTED));
        s.mono(510.0, 62.0, 220.0, &format!("{want:.3}"), 20.0, c(MUTED));
        s.txt(510.0, 104.0, 220.0, &tr("the weight is"), 14.0, c(INK));
        s.mono(510.0, 134.0, 220.0, &format!("{end:.3}"), 25.0, c(if good { TEAL } else { PINK }));
        let gb = 7 * (1 + KINDS[kind].1 + KINDS[kind].2 as usize) / 8;
        s.txt(510.0, 190.0, 220.0, &tr("7 billion weights"), 14.0, c(MUTED));
        meter(s, 420.0, 208.0, 180.0, 14.0, gb as f32 / 28.0, BLUE, 1.0);
        s.mono(510.0, 242.0, 120.0, &format!("{gb} GB"), 18.0, c(BLUE));
        s.result = trf("After 1,000 steps of {}: {} instead of {}", &[&step, &format!("{end:.3}"), &format!("{want:.3}")]);
        return;
    }
    match s.n {
        0 => {
            // The same memory, filled with long and with short numbers.
            for (r, (count, col)) in [(8usize, MUTED), (16, TEAL)].iter().enumerate() {
                let x = 40.0 + 300.0 * r as f32;
                s.frame(x - 8.0, 36.0, 276.0, 184.0, 10.0, white(0.3));
                s.txt(x + 130.0, 18.0, 260.0, &trf("{} bits", &[&(32 / (r + 1))]), 16.0, c(if r == 0 { INK } else { TEAL }));
                for i in 0..*count {
                    let k = s.on(0.4 + 1.8 * r as f32 + 0.1 * i as f32, 0.3);
                    let (cx, w) = if r == 0 { (x, 256.0) } else { (x + 131.0 * (i % 2) as f32, 125.0) };
                    let y = 46.0 + 20.8 * (if r == 0 { i } else { i / 2 }) as f32;
                    s.fill(cx, y, w * k, 16.0, 4.0, dim(*col, 0.75 * k));
                }
                s.txt(x + 130.0, 246.0, 270.0, &trf("{} numbers", &[count]), 17.0, dim(if r == 0 { INK } else { TEAL }, s.on(1.2 + 2.2 * r as f32, 0.5)));
            }
        }
        1 => {
            for (r, (name, range, digits)) in KINDS.iter().enumerate() {
                let y = 44.0 + 84.0 * r as f32;
                let a = s.on(0.2 + 1.3 * r as f32, 0.5);
                s.mono(62.0, y + 13.0, 96.0, name, 17.0, dim(INK, a));
                for i in 0..1 + range + *digits as usize {
                    let k = s.on(0.4 + 1.3 * r as f32 + 0.03 * i as f32, 0.25);
                    let col = if i == 0 { MUTED } else if i <= *range { BLUE } else { GOLD };
                    s.fill(124.0 + 15.4 * i as f32, y, 13.4, 26.0, 3.0, dim(col, 0.85 * k));
                }
                if r > 0 {
                    let top = if r == 1 { thousands(65504) } else { "3 × 10³⁸".to_string() };
                    s.txt(496.0, y + 13.0, 220.0, &trf("up to {}", &[&top]), 15.5, dim(if r == 1 { PINK } else { TEAL }, s.on(1.2 + 1.3 * r as f32, 0.5)));
                }
            }
            for (i, (w, col)) in [(mark("range"), BLUE), (mark("digits"), GOLD)].iter().enumerate() {
                let x = 150.0 + 180.0 * i as f32;
                s.fill(x, 264.0, 14.0, 14.0, 3.0, dim(*col, 0.85));
                s.left(x + 24.0, 271.0, 130.0, &tr(w), 15.0, c(INK));
            }
        }
        _ => {
            let (x, y, w, h) = (60.0, 28.0, 370.0, 216.0);
            s.axes(x, y, w, h);
            let k = s.on(0.8, 3.2);
            climb_chart(s, x, y, w, h, 0.001, 0, TEAL, k);
            climb_chart(s, x, y, w, h, 0.001, 2, PINK, k);
            s.txt(x + w / 2.0, 268.0, 350.0, &trf("{} steps", &[&thousands(1000)]), 14.5, c(MUTED));
            let a = s.on(3.6, 0.5);
            for (kind, yy, col) in [(0usize, 100.0, TEAL), (2, 214.0, PINK)] {
                s.txt(534.0, yy - 18.0, 180.0, &trf("{} bits", &[&(32 / (1 + kind / 2))]), 15.0, dim(col, a));
                s.mono(534.0, yy + 12.0, 180.0, &format!("{:.3}", climb(0.001, KINDS[kind].2)[1000]), 24.0, dim(col, a));
            }
        }
    }
}

/// The gradient of one example: where it wants to push two weights.
fn push(i: usize) -> (f32, f32) {
    (0.9 + 0.75 * gauss(i as u32, 951), 0.55 + 0.75 * gauss(i as u32, 952))
}
fn mean_push(of: std::ops::Range<usize>) -> (f32, f32) {
    let n = of.len().max(1) as f32;
    let v = of.fold((0.0, 0.0), |m, i| { let p = push(i); (m.0 + p.0, m.1 + p.1) });
    (v.0 / n, v.1 / n)
}
/// Memory in GB: the model itself and what each example of a pass takes.
fn pass_memory(examples: usize) -> f32 {
    6.0 + 0.75 * examples as f32
}

fn more_batches(s: &mut Stage) {
    if s.hands {
        let parts = 1usize << s.v[0].round().clamp(0.0, 6.0) as usize;
        let parts = { s.pick(0, 2, &tr("Parts"), &format!("{parts}"), 6); 1usize << s.v[0].round() as usize };
        let room = s.slider(1, 2, &tr("Memory"), &format!("{} GB", n0(s.v[1])), 8.0, 64.0).round();
        let each = 64 / parts;
        let need = pass_memory(each);
        let fits = need <= room;
        for i in 0..64 {
            let (x, y) = (38.0 + (i % 8) as f32 * 25.0, 36.0 + (i / 8) as f32 * 25.0);
            let on = i < each;
            s.dot(x, y, 9.0, if on { c(TEAL) } else { dim(BLUE, 0.28 + 0.22 * ((i / each) % 2) as f32) });
        }
        s.mono(126.0, 250.0, 230.0, &format!("{parts} × {each}"), 15.5, c(TEAL));
        s.txt(436.0, 28.0, 350.0, &tr("memory of one pass"), 14.5, c(MUTED));
        let wide = 340.0;
        s.fill(266.0, 46.0, wide, 34.0, 7.0, white(0.05));
        s.fill(266.0, 46.0, wide * need / 64.0, 34.0, 7.0, dim(if fits { TEAL } else { PINK }, 0.85));
        s.line((266.0 + wide * room / 64.0, 42.0), (266.0 + wide * room / 64.0, 88.0), 3.0, c(GOLD));
        s.mono(400.0, 112.0, 260.0, &format!("{} / {} GB", n1(need), n0(room)), 17.0, c(if fits { TEAL } else { PINK }));
        s.tick(560.0, 112.0, fits, 1.0);
        // The mean over all passes: always the same step.
        let m = (0..parts).map(|p| mean_push(p * each..(p + 1) * each)).fold((0.0, 0.0), |a, b| (a.0 + b.0 / parts as f32, a.1 + b.1 / parts as f32));
        s.txt(500.0, 168.0, 200.0, &tr("the step"), 14.5, c(MUTED));
        s.mono(500.0, 198.0, 220.0, &format!("({}, {})", n2(m.0), n2(m.1)), 18.0, c(GOLD));
        s.arrow((290.0, 240.0), (290.0 + 105.0 * m.0, 240.0 - 105.0 * m.1), 1.0, 3.4, c(GOLD));
        s.result = if fits { trf("It fits. Passes before one step: {}", &[&parts]) } else { trf("It needs {} GB and does not fit", &[&n1(need)]) };
        return;
    }
    match s.n {
        0 => {
            let k = s.on(1.8, 0.9);
            for i in 0..64 {
                let (x, y) = (60.0 + (i % 8) as f32 * 26.0, 44.0 + (i / 8) as f32 * 26.0);
                let a = s.on(0.015 * i as f32, 0.3);
                let to = (430.0 + (i % 4) as f32 * 38.0, 92.0 + (i / 4) as f32 * 38.0);
                if i < 16 {
                    s.dot(x, y, 9.0, dim(BLUE, 0.15));
                    s.dot(lerp(x, to.0, k), lerp(y, to.1, k), 9.5, dim(TEAL, a));
                } else {
                    s.dot(x, y, 9.0, dim(BLUE, 0.65 * a));
                }
            }
            s.card(400.0, 62.0, 174.0, 174.0, TEAL, 0.7);
            s.txt(151.0, 268.0, 230.0, &trf("{} examples", &[&64]), 16.0, c(BLUE));
            s.txt(487.0, 268.0, 260.0, &trf("room for {}", &[&16]), 16.0, dim(TEAL, s.on(2.6, 0.5)));
        }
        1 => {
            // Four passes; the arrows are laid head to tail.
            let go = ((s.t - 0.4) / 1.3).clamp(0.0, 4.0);
            for p in 0..4 {
                let y = 24.0 + 62.0 * p as f32;
                let now = go >= p as f32 && go < p as f32 + 1.0;
                let done = go >= p as f32 + 1.0;
                s.card(24.0, y, 216.0, 52.0, if now { GOLD } else { TEAL }, if now { 1.0 } else if done { 0.7 } else { 0.3 });
                for i in 0..16 {
                    s.dot(48.0 + (i % 8) as f32 * 24.0, y + 16.0 + (i / 8) as f32 * 20.0, 6.0, dim(TEAL, if done || now { 0.9 } else { 0.25 }));
                }
            }
            let mut at = (292.0, 250.0);
            for p in 0..4 {
                let m = mean_push(p * 16..(p + 1) * 16);
                let to = (at.0 + 76.0 * m.0, at.1 - 76.0 * m.1);
                s.arrow(at, to, (go - p as f32).clamp(0.0, 1.0), 3.6, c([TEAL, BLUE, PURPLE, ORANGE][p]));
                at = to;
            }
            s.txt(380.0, 40.0, 240.0, &tr("adding up"), 16.0, c(MUTED));
        }
        _ => {
            for (r, (w, col)) in [(mark("four passes, then ÷ 4"), TEAL), (mark("all 64 at once"), BLUE)].iter().enumerate() {
                let x = 24.0 + 304.0 * r as f32;
                let a = s.on(0.3 + 1.6 * r as f32, 0.5);
                s.card(x, 24.0, 288.0, 216.0, *col, 0.55 * a);
                s.txt(x + 144.0, 262.0, 284.0, &tr(w), 15.5, dim(*col, a));
                let m = mean_push(0..64);
                let from = (x + 60.0, 172.0);
                let to = (from.0 + 130.0 * m.0, from.1 - 130.0 * m.1);
                if r == 0 {
                    for p in 0..4 {
                        let q = mean_push(p * 16..(p + 1) * 16);
                        s.arrow(from, (from.0 + 130.0 * q.0, from.1 - 130.0 * q.1), a, 1.6, dim(MUTED, 0.6));
                    }
                }
                let k = s.on(1.0 + 1.6 * r as f32, 0.6);
                s.arrow(from, to, k, 4.0, c(GOLD));
                s.mono(x + 144.0, 214.0, 260.0, &format!("({}, {})", n2(m.0), n2(m.1)), 18.0, dim(GOLD, k));
            }
            let k = s.on(3.6, 0.5);
            s.dot(320.0, 132.0, 20.0, c(BG).with_alpha(k));
            s.mono(320.0, 131.0, 36.0, "=", 28.0, dim(INK, k));
        }
    }
}

/// Time of one step on `n` machines, in steps of one machine: the work shared, and the talking.
fn step_time(n: f32, talk: f32) -> f32 {
    if n < 1.5 { 1.0 } else { 1.0 / n + talk }
}
fn machine(s: &mut Stage, x: f32, y: f32, w: f32, h: f32, col: u32, lit: f32) {
    s.card(x, y, w, h, col, 0.5 + 0.5 * lit);
    s.dot(x + w - 11.0, y + 11.0, 3.2, dim(col, 0.4 + 0.6 * lit));
}

fn many_machines(s: &mut Stage) {
    if s.hands || s.n == 2 {
        let (count, talk) = if s.hands {
            (s.slider(0, 2, &tr("Machines"), &n0(s.v[0]), 1.0, 64.0).round(), s.slider(1, 2, &tr("Talking"), &format!("{}%", n0(s.v[1])), 0.0, 20.0).round() / 100.0)
        } else {
            (2f32.powf((s.t * 0.9 - 0.6).clamp(0.0, 5.0).floor()), 0.05)
        };
        let (x, y, w, h) = (52.0, 24.0, 330.0, 214.0);
        s.axes(x, y, w, h);
        let at = |n: f32, v: f32| (x + (n - 1.0) / 63.0 * w, y + h - (v / 24.0).clamp(0.0, 1.0) * h);
        s.dashed(at(1.0, 1.0), at(24.0, 24.0), dim(MUTED, 0.9));
        let line: Vec<(f32, f32)> = (0..=126).map(|i| 1.0 + i as f32 * 0.5).map(|n| at(n, if n < 2.0 { lerp(1.0, 1.0 / step_time(2.0, talk), n - 1.0) } else { 1.0 / step_time(n, talk) })).collect();
        s.poly(&line, 3.2, c(TEAL));
        let fast = 1.0 / step_time(count, talk);
        let q = at(count, fast);
        s.dot(q.0, q.1, 7.0, c(INK));
        s.ring(q.0, q.1, 12.0, 1.8, c(TEAL));
        s.txt(x + w / 2.0, 262.0, 320.0, &tr("machines"), 14.5, c(MUTED));
        s.txt(510.0, 34.0, 220.0, &trf("machines: {}", &[&n0(count)]), 16.0, c(INK));
        s.txt(510.0, 72.0, 220.0, &trf("{} times as fast", &[&n1(fast)]), 19.0, c(TEAL));
        // One step, as time: work and talk.
        let full = 196.0;
        let work = full / count;
        let chat = if count < 1.5 { 0.0 } else { full * talk };
        s.txt(510.0, 128.0, 220.0, &tr("one step"), 14.5, c(MUTED));
        let scale = full / (work + chat);
        s.fill(412.0, 146.0, full, 30.0, 6.0, dim(BLUE, 0.8));
        s.fill(412.0 + work * scale, 146.0, (chat * scale).max(0.5), 30.0, 6.0f32.min(chat * scale / 2.0), c(ORANGE));
        let share = chat / (work + chat);
        s.txt(456.0, 204.0, 108.0, &tr("work"), 14.5, c(BLUE));
        s.txt(566.0, 204.0, 108.0, &tr("talking"), 14.5, c(ORANGE));
        s.mono(456.0, 228.0, 90.0, &pct(1.0 - share), 15.0, c(BLUE));
        s.mono(566.0, 228.0, 90.0, &pct(share), 15.0, c(ORANGE));
        s.result = trf("{} times as fast. Talking takes {} of each step", &[&n1(fast), &pct(share)]);
        return;
    }
    let spot = |i: usize| (292.0 + 172.0 * (i % 2) as f32, 24.0 + 132.0 * (i / 2) as f32);
    if s.n == 0 {
        for i in 0..4 {
            let (x, y) = spot(i);
            machine(s, x, y, 158.0, 116.0, BLUE, 1.0);
            s.net(x + 62.0, y + 18.0, 74.0, 80.0, &[2, 3, 2], s.turn(1.8) * if s.t > 2.8 { 1.2 } else { 0.0 });
        }
        for i in 0..64 {
            let (gx, gy) = (44.0 + (i % 8) as f32 * 24.0, 60.0 + (i / 8) as f32 * 24.0);
            let m = i / 16;
            let (x, y) = spot(m);
            let j = i % 16;
            let k = s.on(0.8 + 0.4 * m as f32, 0.9);
            let to = (x + 14.0 + (j % 3) as f32 * 14.0, y + 16.0 + (j / 3) as f32 * 16.0);
            s.ring(gx, gy, 7.0, 1.2, dim([TEAL, ORANGE, PURPLE, PINK][m], 0.35));
            s.dot(lerp(gx, to.0, k), lerp(gy, to.1, k), lerp(8.0, 4.6, k), c([TEAL, ORANGE, PURPLE, PINK][m]));
        }
        s.txt(128.0, 278.0, 220.0, &tr("one batch"), 15.5, c(MUTED));
        return;
    }
    // Own arrows run to the middle, the mean runs back.
    let corner = |i: usize| (106.0 + 428.0 * (i % 2) as f32, 74.0 + 148.0 * (i / 2) as f32);
    let (go, back) = (s.on(1.0, 1.0), s.on(3.0, 1.0));
    let mean = mean_push(0..64);
    for i in 0..4 {
        let (x, y) = corner(i);
        s.line((x, y), (320.0, 148.0), 1.6, white(0.16));
    }
    s.dot(320.0, 148.0, 58.0, c(BG));
    s.dot(320.0, 148.0, 58.0, dim(GOLD, 0.12 * s.on(1.8, 0.5)));
    s.ring(320.0, 148.0, 58.0, 2.0, dim(GOLD, s.on(1.8, 0.5)));
    let vec = |s: &mut Stage, x: f32, y: f32, v: (f32, f32), len: f32, w: f32, col: modeldive_ui::canvas::Color| {
        s.arrow((x - len * v.0 / 2.0, y + len * v.1 / 2.0), (x + len * v.0 / 2.0, y - len * v.1 / 2.0), 1.0, w, col);
    };
    for i in 0..4 {
        let (x, y) = corner(i);
        s.fill(x - 80.0, y - 50.0, 160.0, 100.0, 9.0, c(BG));
        machine(s, x - 80.0, y - 50.0, 160.0, 100.0, BLUE, 1.0);
        let own = mean_push(i * 16..(i + 1) * 16);
        let col = [TEAL, ORANGE, PURPLE, PINK][i];
        vec(s, x, y, own, 62.0, 3.2, dim(col, 1.0 - 0.8 * back));
        if go > 0.0 && go < 1.0 {
            vec(s, lerp(x, 320.0, go), lerp(y, 148.0, go), own, 44.0, 2.6, c(col));
        }
        if back > 0.0 {
            vec(s, lerp(320.0, x, back), lerp(148.0, y, back), mean, lerp(44.0, 62.0, back), 3.8, c(GOLD));
        }
    }
    vec(s, 320.0, 148.0, mean, 66.0, 4.0, dim(GOLD, s.on(1.9, 0.4)));
    s.txt(320.0, 226.0, 150.0, &tr("the mean"), 15.5, dim(GOLD, s.on(1.9, 0.4)));
}

const CARD: f32 = 24.0;
/// Size of a model in GB, the same with room to work in, and the cards that takes.
fn cards(billions: f32, bits: f32) -> (f32, f32, usize) {
    let gb = billions * bits / 8.0;
    (gb, gb * 1.2, (gb * 1.2 / CARD - 1e-4).ceil().max(1.0) as usize)
}
/// A graphics card: a flat box with its contacts, filled to `full`.
fn gpu(s: &mut Stage, x: f32, y: f32, w: f32, h: f32, full: f32, col: u32, a: f32) {
    s.fill(x, y, w, h, 5.0, white(0.06 * a));
    let f = (h - 4.0) * full.clamp(0.0, 1.0);
    s.fill(x + 2.0, y + h - 2.0 - f, w - 4.0, f, 3.0, dim(col, 0.7 * a));
    s.frame(x, y, w, h, 5.0, dim(col, 0.8 * a));
    for i in 0..4 {
        s.fill(x + w * (0.2 + 0.17 * i as f32), y + h + 1.5, w * 0.1, 4.0, 1.0, dim(GOLD, 0.7 * a));
    }
}

fn split_model(s: &mut Stage) {
    if s.hands {
        const BITS: [f32; 3] = [4.0, 8.0, 16.0];
        let b = (s.slider(0, 2, &tr("Billions of parameters"), &n0(s.v[0]), 1.0, 400.0)).round();
        let q = BITS[s.v[1].round().clamp(0.0, 2.0) as usize];
        let bit = BITS[s.pick(1, 2, &tr("Bits"), &n0(q), 2)];
        let (gb, room, count) = cards(b, bit);
        for i in 0..40 {
            let (x, y) = (30.0 + (i % 10) as f32 * 59.0, 22.0 + (i / 10) as f32 * 58.0);
            let full = (room / CARD - i as f32).clamp(0.0, 1.0);
            if i < count {
                gpu(s, x, y, 49.0, 42.0, full, if count == 1 { TEAL } else { BLUE }, 1.0);
            } else {
                s.frame(x, y, 49.0, 42.0, 5.0, white(0.09));
            }
        }
        let show = |v: f32| if v < 9.95 { n1(v) } else { n0(v) };
        s.txt(190.0, 274.0, 330.0, &trf("{} GB, with room to work {} GB", &[&show(gb), &show(room)]), 14.5, c(MUTED));
        s.txt(494.0, 274.0, 240.0, &trf("cards of {} GB: {}", &[&n0(CARD), &count]), 17.0, c(if count == 1 { TEAL } else { BLUE }));
        s.result = if count == 1 { tr("One card is enough") } else { trf("It takes {} cards, so it must be cut", &[&count]) };
        return;
    }
    match s.n {
        0 => {
            // One long model beside one card, then cut into pieces that fit.
            let (_, _, count) = cards(70.0, 16.0);
            let cut = s.on(2.6, 1.0);
            let (px, full) = (3.6, 140.0);
            let each = full / count as f32;
            for i in 0..count {
                let x = lerp(68.0 + i as f32 * each * px, 27.0 + i as f32 * 86.0, cut);
                let y = lerp(40.0, 190.0, cut);
                if cut > 0.0 {
                    s.frame(27.0 + i as f32 * 86.0 - 4.0, 186.0, CARD * px * 0.9, 58.0, 6.0, dim(TEAL, cut));
                }
                s.fill(x, y, lerp(each * px, each * px * 0.9, cut) + if cut > 0.0 { 0.0 } else { 0.6 }, 50.0, if cut > 0.0 { 4.0 } else { 0.0 }, dim(BLUE, 0.8));
            }
            if cut < 0.05 {
                let a = s.on(0.8, 0.5) * (1.0 - s.on(2.2, 0.3));
                s.mono(320.0, 65.0, 200.0, "140 GB", 21.0, c(BG));
                s.fill(68.0, 124.0, CARD * px, 50.0, 6.0, dim(TEAL, 0.3 * a));
                s.frame(68.0, 124.0, CARD * px, 50.0, 6.0, dim(TEAL, a));
                s.mono(68.0 + CARD * px / 2.0, 149.0, 80.0, "24 GB", 17.0, dim(INK, a));
                s.txt(400.0, 149.0, 330.0, &tr("does not fit"), 17.0, dim(PINK, a));
            } else {
                let a = s.on(3.5, 0.5);
                s.mono(320.0, 74.0, 400.0, &format!("{count} × {} GB", n0(each)), 24.0, dim(BLUE, a));
                s.txt(320.0, 116.0, 560.0, &tr("a little room is left to work in"), 15.0, dim(MUTED, a));
            }
        }
        1 => {
            let go = s.turn(5.6) * 8.0;
            for m in 0..4 {
                let x = 32.0 + 150.0 * m as f32;
                let lit = (go / 2.0) as usize == m;
                machine(s, x, 40.0, 116.0, 172.0, if lit { GOLD } else { BLUE }, if lit { 1.0 } else { 0.1 });
                for f in 0..2 {
                    let on = lit && (go as usize) % 2 == f;
                    let xx = x + 22.0 + 42.0 * f as f32;
                    s.fill(xx, 62.0, 30.0, 128.0, 6.0, if on { c(GOLD) } else { dim(BLUE, 0.55) });
                }
                if m < 3 {
                    s.arrow((x + 119.0, 126.0), (x + 147.0, 126.0), 1.0, 2.2, white(0.5));
                }
                s.txt(x + 58.0, 238.0, 146.0, &if lit { tr("at work") } else { tr("waits") }, 14.5, c(if lit { GOLD } else { MUTED }));
            }
            let u = go / 8.0;
            s.dot(32.0 + 566.0 * u, 126.0, 8.0, c(INK));
        }
        _ => {
            // Four cards side by side, every layer runs through all of them.
            let go = s.turn(4.8) * 4.0;
            for m in 0..4 {
                let x = 32.0 + 150.0 * m as f32;
                machine(s, x, 24.0, 116.0, 212.0, BLUE, 0.6);
            }
            for f in 0..4 {
                let y = 44.0 + 48.0 * f as f32;
                let on = go as usize == f;
                for m in 0..4 {
                    let x = 32.0 + 150.0 * m as f32;
                    s.fill(x + 14.0, y, 88.0, 28.0, 5.0, if on { c(GOLD) } else { dim(BLUE, 0.55) });
                    if m < 3 {
                        let col = if on { c(ORANGE) } else { white(0.14) };
                        s.line((x + 104.0, y + 14.0), (x + 162.0, y + 14.0), if on { 4.0 } else { 2.0 }, col);
                        if on {
                            let u = (go.fract() * 3.0).fract();
                            s.dot(lerp(x + 104.0, x + 162.0, u), y + 14.0, 5.0, c(INK));
                            s.dot(lerp(x + 162.0, x + 104.0, u), y + 14.0, 5.0, c(INK));
                        }
                    }
                }
            }
            s.txt(320.0, 262.0, 560.0, &tr("all talk in every layer"), 15.5, c(ORANGE));
        }
    }
}
