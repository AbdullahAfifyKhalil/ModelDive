//! Measuring fairly, shaping a model, and looking inside it. Lessons and their pictures side by side.

use super::calc::*;
use super::lessons::{l, Lesson};
use super::pics_math::layers_of;
use super::stage::*;
use crate::lang::{mark, tr, trf};
use crate::util::thousands;
use modeldive_ui::motion::{ease, Ease};

/// What the Algorithms view shows for a lesson that ends there.
pub const RUNS: &[(&str, &str)] = &[];

pub const LESSONS: &[Lesson] = &[
    // ---- 10 is it any good? ----
    l("threshold", 10, mark("Where to draw the line"),
        &[mark("Many models give a score, not a yes or no. You choose the cut-off: from which score on is it spam?"), mark("A low cut-off catches all the spam, but also good mail. A high one spares good mail and lets spam through."), mark("Try every cut-off and draw the results. This is the ROC curve. A good model bends it to the top left.")],
        threshold, mark("Move the cut-off and follow the point on the curve."), [0.5, 0.0, 0.0, 0.0],
        mark("Good mail must never be lost. Where do you put the cut-off?"),
        [(mark("High"), mark("Yes. Some spam gets through, but good mail is safe.")), (mark("Low"), mark("Then a lot of good mail is thrown away.")), (mark("Always in the middle"), mark("The best place depends on which mistake hurts more."))], 0, "Calibration", true),
    l("compare-fairly", 10, mark("Better, or lucky?"),
        &[mark("To compare two models, give both the very same questions. Otherwise one may just get the easier exam."), mark("Most questions tell you nothing: both are right, or both are wrong. Look at those where they differ."), mark("The lead has a range too. As long as the range touches zero, it may be luck.")],
        compare_fairly, mark("Ask more questions until the lead is clear."), [100.0, 0.0, 0.0, 0.0],
        mark("Model A leads by 4 points, give or take 6. What do you know?"),
        [(mark("A is better"), mark("The range goes from −2 to 10. It touches zero.")), (mark("Not enough to choose"), mark("Yes. Ask more questions.")), (mark("Both are equally good"), mark("That is not shown either. You simply cannot tell yet."))], 1, "Compare", true),
    // ---- 19 make a model yours ----
    l("which-way", 19, mark("Prompt, search or train?"),
        &[mark("Try a better prompt first. It costs minutes, and it is often enough."), mark("Does the model lack facts, such as your price list? Let it look them up before it answers."), mark("Does it need a style or a skill that no prompt brings out? Then train it. That takes examples, time and tests.")],
        which_way, mark("Switch on what you need and read the advice."), [0.0, 1.0, 0.0, 0.0],
        mark("Your prices change every week. How does the model learn them?"),
        [(mark("Train it again every week"), mark("Slow and costly, and it can still mix them up.")), (mark("Hope that it knows them"), mark("It has never seen your list.")), (mark("Let it look them up"), mark("Yes. Change the list, and the answer changes."))], 2, "Chat", true),
    l("tuning-data", 19, mark("Examples worth copying"),
        &[mark("Fine-tuning copies what you show: good habits, sloppy ones and mistakes."), mark("So a few hundred clean examples often beat thousands of careless ones. Write them all in the same form."), mark("Keep some examples aside for the test. If one of them slips into the training, the score is a lie.")],
        tuning_data, mark("Click the rows that should not be there."), [0.0, 0.0, 0.0, 0.0],
        mark("Which set would you train on?"),
        [(mark("200 checked examples"), mark("Yes. Every one of them is worth copying.")), (mark("5,000 unchecked ones"), mark("The model would copy the mistakes as well.")), (mark("The questions of the test"), mark("Then the test measures nothing."))], 0, "Data prep", false),
    l("lora", 19, mark("A small add-on"),
        &[mark("LoRA does not touch the big table of weights. It learns a change that is added on top."), mark("The change comes from two thin tables. Multiplied, they fill a table of full size."), mark("The two thin tables make a small file. Swap it, and the same big model has another skill.")],
        lora, mark("Change the rank: how thin may the tables be?"), [2.0, 0.0, 0.0, 0.0],
        mark("What is in a LoRA file?"),
        [(mark("A complete copy of the model"), mark("Then it would be as big as the model.")), (mark("Two thin tables for each changed layer"), mark("Yes. The big model is needed next to it.")), (mark("The training examples"), mark("The examples stay outside. Only their effect is kept."))], 1, "Train", false),
    l("preference", 19, mark("This one, please"),
        &[mark("For one question the model writes two answers. A person points to the better one."), mark("Training makes the chosen answer more likely and the other less likely. One such method is called DPO."), mark("The model learns taste, not truth. If people choose flattery, it learns to flatter.")],
        preference, mark("Choose a few times. What does the model learn from you?"), [0.0, 0.0, 0.0, 0.0],
        mark("People always choose the longer answer. What does the model learn?"),
        [(mark("To be right more often"), mark("Long and right are two different things.")), (mark("Nothing at all"), mark("Every choice leaves a trace.")), (mark("To write long answers"), mark("Yes, it follows whatever is rewarded."))], 2, "Train", false),
    l("distillation", 19, mark("The student"),
        &[mark("A large model can teach a small one. The small one learns to answer like its teacher."), mark("The teacher shows more than the right word. It also shows how likely it finds every other word."), mark("When the chances are made softer, these hints are easier to see. The student stays small and learns faster.")],
        distillation, mark("Raise the temperature and find the hints."), [1.0, 0.0, 0.0, 0.0],
        mark("What does the student learn from the teacher's other chances?"),
        [(mark("That a wolf is more like a dog than a car is"), mark("Yes. The wrong answers carry knowledge too.")), (mark("That the teacher is unsure"), mark("It is sure. The small differences are the lesson.")), (mark("Nothing, they are mistakes"), mark("They show what is similar to what."))], 0, "Train", false),
    l("merging", 19, mark("Mix two models"),
        &[mark("Two models tuned from the same parent still match, weight by weight."), mark("So you can take the average of each pair. The mix can often do a bit of both jobs."), mark("Models from different parents do not match. The same job sits in different places, and the average is nonsense.")],
        merging, mark("Mix the two. Then try two models from different parents."), [0.5, 0.0, 0.0, 0.0],
        mark("Which two models can you average?"),
        [(mark("Any two of the same size"), mark("The size fits, but the places inside do not.")), (mark("Two that were tuned from the same parent"), mark("Yes, and still test the result.")), (mark("The two best ones"), mark("Good alone does not mean good together."))], 1, "Model surgery", true),
    l("forgetting", 19, mark("What it lost"),
        &[mark("Train hard on one new job, and older skills can fade. This is called forgetting."), mark("Both skills share the same weights. Steps towards the new one can lead away from the old one."), mark("So train gently, mix in some old examples, and test the old skills too.")],
        forgetting, mark("Train longer. Then mix in old examples."), [6.0, 0.0, 0.0, 0.0],
        mark("After fine-tuning the new job works. What do you test next?"),
        [(mark("Nothing, it works"), mark("You would not notice what is gone.")), (mark("The new job once more"), mark("You know that already.")), (mark("The things it could do before"), mark("Yes. That is where the damage hides."))], 2, "Eval", true),
    l("before-after", 19, mark("Before and after"),
        &[mark("You changed a model. Is it better now? Ask the old one and the new one the same questions."), mark("Look at two things. Does it do the new job better? And can it still do what it could before?"), mark("Change one thing at a time. After two changes at once, you cannot tell which one helped.")],
        before_after, mark("Turn the change up. Where is the best place to stop?"), [0.2, 0.0, 0.0, 0.0],
        mark("You made two changes, and the model got worse. What now?"),
        [(mark("Undo one, and measure again"), mark("Yes. Now you see what each change does.")), (mark("Add a third change"), mark("Then there are three suspects.")), (mark("Start with another model"), mark("Too early. One of the changes may be good."))], 0, "Mindbreaker", true),
    l("change-list", 19, mark("A list of changes"),
        &[mark("To change a model you do not need a second copy of it. A short list is enough: this part out, that part louder."), mark("The app follows the list while it reads the file. The file itself stays as it was."), mark("Keep the list to do the same again later. Or save a whole new model when you like the result.")],
        change_list, mark("Make more changes. How big does the list get?"), [2.0, 0.0, 0.0, 0.0],
        mark("You try a change and do not like it. What happened to your model file?"),
        [(mark("It is damaged"), mark("The file was only read, never written.")), (mark("Nothing at all"), mark("Yes. Take the change off the list and all is as before.")), (mark("It has grown"), mark("The change is kept in a list of its own."))], 1, "Mindbreaker", true),
    // ---- 20 open the black box ----
    l("take-apart", 20, mark("Take it apart"),
        &[mark("A model is a stack of blocks. Take one out, ask the same question again, and you see what it was good for."), mark("Some blocks are missed at once. Others are hardly missed, because their neighbours do a similar job."), mark("The order counts too. In the middle of a big model two neighbours can often change places. The first and the last block cannot.")],
        take_apart, mark("Take blocks out. Which ones can the model do without?"), [0.0, 0.0, 0.0, 0.0],
        mark("Without block 5 the answer stays the same. May you delete the block?"),
        [(mark("Yes, it is useless"), mark("On this question. Others may need it.")), (mark("Test it on many questions first"), mark("Yes. One question is not enough.")), (mark("No, never"), mark("Smaller models are often made this way, after a careful test."))], 1, "Mindbreaker", true),
    l("activations-live", 20, mark("Which neurons light up?"),
        &[mark("While a model reads, every neuron holds a number. A high number means: active now."), mark("Another word lights up other neurons. Similar words share many of them."), mark("A neuron that likes cats may like other things too. Look at many examples before you give it a name.")],
        activations, mark("Compare two words. How many neurons do they share?"), [0.0, 1.0, 0.0, 0.0],
        mark("A neuron lights up for the word cat. What do you know about it?"),
        [(mark("It is the cat neuron"), mark("One example is far too few.")), (mark("It may stand for many things"), mark("Yes. Collect more examples first.")), (mark("It is broken"), mark("Lighting up is its job."))], 1, "Live", true),
    l("logit-lens", 20, mark("Guessing half-way"),
        &[mark("A model answers after its last layer. But you can ask at every layer: what would you say now?"), mark("Early layers often say something odd. Further up the right idea appears, and the last layers make it sure."), mark("This is the logit lens. It is a rough look: early layers were never trained to answer.")],
        logit_lens, mark("Climb through the layers and read the guess."), [2.0, 0.0, 0.0, 0.0],
        mark("At layer 3 the lens shows nonsense. Is the model broken?"),
        [(mark("No, it is not finished thinking"), mark("Yes. The later layers still work on it.")), (mark("Yes, layer 3 is damaged"), mark("Odd words early on are quite normal.")), (mark("Yes, it needs more training"), mark("Look at the last layer to judge that."))], 0, "Logit lens", true),
    l("probes", 20, mark("Is it in there?"),
        &[mark("Does the model know that a cat is an animal? Look at the hidden numbers of many words."), mark("Train a very simple model on these numbers: one straight line. If it can sort the words, the knowledge is in there."), mark("Being in there is not the same as being used. The model may never look at it.")],
        probes, mark("Go through the layers. Where can a line sort the words?"), [0.0, 0.0, 0.0, 0.0],
        mark("A probe finds the fact in layer 5. What is proven?"),
        [(mark("The model uses it to answer"), mark("For that you must change it and see what happens.")), (mark("The fact was in the prompt"), mark("The probe only looks at hidden numbers.")), (mark("The fact can be read from layer 5"), mark("Yes, that and no more."))], 2, "Probes", true),
    l("ablation", 20, mark("Switch it off"),
        &[mark("You think one part does a certain job? Switch it off and run the model again."), mark("If the answer breaks, the part mattered. If nothing changes, the model can do without it."), mark("But be careful. Sometimes another part steps in. Only when both are off does the answer break.")],
        ablation, mark("Switch parts off. Which ones does the answer need?"), [0.0, 0.0, 0.0, 0.0],
        mark("You switch a part off and nothing changes. What does it mean?"),
        [(mark("It never does anything"), mark("It may do its job on other questions.")), (mark("It is not needed here, or another part helps out"), mark("Yes. Switch off both to find out.")), (mark("The test failed"), mark("No change is a result too."))], 1, "What-if lab", true),
    l("patching", 20, mark("Swap one number"),
        &[mark("Run the model twice, with one word changed. The first run says France, the second says Italy."), mark("Now copy the numbers of one place from the first run into the second."), mark("Does the second run say France again? Then the fact passes through this place.")],
        patching, mark("Choose a word and a layer. Where does the fact travel?"), [0.0, 1.0, 0.0, 0.0],
        mark("Copying one place brings the first answer back. What did you find?"),
        [(mark("A place the fact passes through"), mark("Yes, and you showed it by changing it.")), (mark("A mistake in the model"), mark("The model did what it should.")), (mark("The only place that matters"), mark("There may be others. Try them all."))], 0, "Patching", true),
    l("sae", 20, mark("Untangle the mix"),
        &[mark("A model has more ideas than neurons. So each neuron takes part in many ideas, and is hard to read."), mark("A sparse autoencoder writes the same activity as a much longer list, in which only a few entries are on."), mark("These entries are called features. Many can be given a name, but the name is our guess.")],
        sae, mark("How many entries does it take to rebuild the activity?"), [1.0, 0.0, 0.0, 0.0],
        mark("Why are features easier to read than neurons?"),
        [(mark("There are fewer of them"), mark("There are many more of them.")), (mark("They are written in plain words"), mark("They are numbers. We add the words.")), (mark("Only a few are on, and each stands for about one thing"), mark("Yes. That is what the sparse list is for."))], 2, "Features", true),
    l("steering", 20, mark("Push a thought"),
        &[mark("Some ideas are directions in the hidden numbers, such as from sad to happy."), mark("Add a bit of this direction while the model writes, and the tone of the text changes."), mark("Push too hard and the text falls apart. It is good for testing ideas, not a fine tool.")],
        steering, mark("Push a little, then too much."), [0.0, 0.0, 0.0, 0.0],
        mark("Steering makes the text happier. What have you shown?"),
        [(mark("The model is happy now"), mark("Numbers were moved, no feelings.")), (mark("The direction changes the tone"), mark("Yes. You pushed, and it answered.")), (mark("The model has learned something"), mark("Its weights are the same as before."))], 1, "Steering", true),
];

// ---- helpers ----

/// Quick out, short rest: for things that repeat.
fn out(u: f32) -> f32 {
    ease(Ease::InOutCubic, u.clamp(0.0, 1.0))
}
/// Switches kept as bits in one value.
fn bits(v: f32, n: u32) -> usize {
    (v.round().max(0.0) as usize) & ((1 << n) - 1)
}
/// A switch: a pill with a knob.
fn switch(s: &mut Stage, x: f32, y: f32, on: bool) {
    s.fill(x, y - 9.0, 34.0, 18.0, 9.0, if on { dim(TEAL, 0.8) } else { white(0.18) });
    s.dot(if on { x + 25.0 } else { x + 9.0 }, y, 6.5, c(INK));
}

// ---- 10 is it any good? ----

/// Scores of normal mail and of spam: two bell curves.
const MAIL: (f32, f32) = (0.36, 0.13);
const SPAM: (f32, f32) = (0.64, 0.13);
/// Spam caught and good mail lost at a cut-off.
fn rates(cut: f32) -> (f32, f32) {
    (1.0 - below((cut - SPAM.0) / SPAM.1), 1.0 - below((cut - MAIL.0) / MAIL.1))
}

fn threshold(s: &mut Stage) {
    let cut = if s.hands {
        s.slider(0, 1, &tr("Cut-off"), &n2(s.v[0]), 0.05, 0.95)
    } else {
        match s.n { 0 => lerp(0.92, 0.5, s.on(1.2, 1.4)), 1 => 0.5 + 0.24 * (s.t * 0.85).sin(), _ => lerp(0.98, 0.02, s.on(0.5, 5.5)) }
    };
    let roc = s.n == 2 || s.hands;
    let (x, y, w, h) = if roc { (24.0, 34.0, 300.0, 180.0) } else { (50.0, 34.0, 540.0, 180.0) };
    let ht = |v: f32, g: (f32, f32)| bell(v, g.0, g.1) / 3.4;
    for (g, col) in [(MAIL, TEAL), (SPAM, PINK)] {
        let line = s.plot(x, y, w, h, |u| ht(u, g));
        s.under(&line, y + h, dim(col, 0.1));
        // What lies above the cut-off is thrown away: shown stronger.
        let over: Vec<(f32, f32)> = (0..=40).map(|i| lerp(cut, 1.0, i as f32 / 40.0)).map(|u| (x + u * w, y + h - ht(u, g) * h)).collect();
        s.under(&over, y + h, dim(col, 0.4));
        s.poly(&line, 2.6, c(col));
    }
    s.line((x, y + h), (x + w, y + h), 1.3, white(0.3));
    s.line((x + cut * w, y - 6.0), (x + cut * w, y + h + 6.0), 3.0, c(GOLD));
    s.dot(x + cut * w, y - 8.0, 6.0, c(GOLD));
    s.txt(x + w * 0.2, 238.0, w * 0.38, &tr("good mail"), 14.5, c(TEAL));
    s.txt(x + w * 0.8, 238.0, w * 0.38, &tr("spam"), 14.5, c(PINK));
    let (hit, lost) = rates(cut);
    if s.n == 1 && !s.hands {
        s.txt(170.0, 272.0, 290.0, &trf("good mail lost: {}", &[&pct(lost)]), 15.5, c(TEAL));
        s.txt(470.0, 272.0, 290.0, &trf("spam missed: {}", &[&pct(1.0 - hit)]), 15.5, c(PINK));
    }
    if roc {
        let (rx, ry, r) = (400.0, 34.0, 200.0);
        s.fill(rx, ry, r, r, 0.0, white(0.03));
        s.axes(rx, ry, r, r);
        s.dashed((rx, ry + r), (rx + r, ry), white(0.25));
        let at = |k: f32| { let (a, b) = rates(k); (rx + b * r, ry + r - a * r) };
        let done = if s.hands { 0.0 } else { cut };
        let pts: Vec<(f32, f32)> = (0..=70).map(|i| lerp(1.1, done, i as f32 / 70.0)).map(at).collect();
        s.under(&pts, ry + r, dim(GOLD, 0.1));
        s.poly(&pts, 3.2, c(GOLD));
        let q = at(cut);
        s.dot(q.0, q.1, 7.5, c(INK));
        s.ring(q.0, q.1, 12.0, 1.6, c(GOLD));
        s.txt(rx + r / 2.0, 252.0, 220.0, &tr("good mail lost"), 13.5, c(TEAL));
        s.txt(rx + r / 2.0, 16.0, 220.0, &tr("spam caught"), 13.5, c(PINK));
    }
    s.result = trf("{} of the spam caught, {} of the good mail lost", &[&pct(hit), &pct(lost)]);
}

/// Shares of questions that only A, or only B, gets right.
const ONLY: (f32, f32) = (0.12, 0.08);
/// Half the width of the 95% range of the lead: same questions, and different questions.
fn lead_range(n: f32) -> (f32, f32) {
    let d = ONLY.0 - ONLY.1;
    let (a, b) = (0.72f32, 0.68f32);
    (1.96 * ((ONLY.0 + ONLY.1 - d * d) / n).sqrt(), 1.96 * ((a * (1.0 - a) + b * (1.0 - b)) / n).sqrt())
}

fn compare_fairly(s: &mut Stage) {
    if s.n < 2 && !s.hands {
        // 25 questions: 17 right by both, 3 only by A, 2 only by B, 3 by neither.
        let kind = |i: usize| match (i * 7 + 3) % 25 { 0..=2 => (true, false), 3..=4 => (false, true), 5..=7 => (false, false), _ => (true, true) };
        for (r, w) in [mark("model A"), mark("model B")].iter().enumerate() {
            s.txt(62.0, 98.0 + r as f32 * 96.0, 104.0, &tr(w), 15.5, c([TEAL, ORANGE][r]));
        }
        for i in 0..25 {
            let (a, b) = kind(i);
            let x = 134.0 + i as f32 * 20.0;
            let k = if s.n == 0 { s.on(0.1 * i as f32, 0.3) } else { 1.0 };
            let differ = a != b;
            let fade = if s.n == 1 && !differ { 1.0 - 0.82 * s.on(1.0, 1.0) } else { 1.0 };
            s.fill(x - 8.5, 60.0, 17.0, 176.0, 6.0, white(0.05 * k));
            if s.n == 1 && differ {
                s.frame(x - 9.5, 58.0, 19.0, 180.0, 7.0, dim(GOLD, s.on(1.4, 0.6)));
            }
            for (y, ok) in [(98.0, a), (194.0, b)] {
                s.dot(x, y, 7.0, dim(if ok { TEAL } else { PINK }, 0.9 * k * fade));
            }
        }
        if s.n == 0 {
            s.txt(376.0, 32.0, 400.0, &tr("the same 25 questions"), 15.5, c(MUTED));
        } else {
            let a = s.on(2.0, 0.6);
            s.txt(200.0, 268.0, 280.0, &trf("only A is right: {}", &[&3]), 15.5, dim(TEAL, a));
            s.txt(480.0, 268.0, 280.0, &trf("only B is right: {}", &[&2]), 15.5, dim(ORANGE, a));
        }
        return;
    }
    let n = if s.hands { (s.slider(0, 1, &tr("Questions"), &thousands(((s.v[0] / 10.0).round() * 10.0).max(0.0) as u64), 20.0, 2000.0) / 10.0).round() * 10.0 } else { (20.0 * 60f32.powf(s.on(0.8, 5.0)) / 10.0).round() * 10.0 };
    let lead = ONLY.0 - ONLY.1;
    let (e, wide) = lead_range(n);
    let at = |v: f32| 320.0 + (v / 0.32).clamp(-0.96, 0.96) * 290.0;
    for i in -3..=3 {
        let v = i as f32 * 0.1;
        // Broken where the names of the rows stand.
        for (a, b) in [(94.0, 140.0), (176.0, 222.0)] {
            s.line((at(v), a), (at(v), b), if i == 0 { 2.0 } else { 1.0 }, white(if i == 0 { 0.6 } else { 0.1 }));
        }
        s.mono(at(v), 240.0, 60.0, &format!("{}{}", if i > 0 { "+" } else { "" }, n0(v * 100.0)), 13.5, c(if i == 0 { INK } else { MUTED }));
    }
    let sure = lead - e > 0.0;
    let rows: &[(&str, f32, u32)] = &[(mark("the same questions"), e, if sure { TEAL } else { GOLD }), (mark("different questions"), wide, MUTED)];
    for (i, (w, e, col)) in rows.iter().enumerate() {
        let y = 112.0 + i as f32 * 82.0;
        s.txt(320.0, y - 32.0, 330.0, &tr(w), 14.0, c(*col));
        s.fill(at(lead - e), y - 12.0, at(lead + e) - at(lead - e), 24.0, 9.0, dim(*col, 0.4));
        s.dot(at(lead), y, 8.0, c(*col));
    }
    s.txt(170.0, 26.0, 300.0, &trf("{} questions", &[&thousands(n as u64)]), 18.0, c(GOLD));
    s.txt(480.0, 26.0, 300.0, &if sure { tr("A is better") } else { tr("may be luck") }, 18.0, c(if sure { TEAL } else { PINK }));
    s.txt(320.0, 272.0, 480.0, &tr("points that A is ahead"), 13.5, c(MUTED));
    s.result = trf("A leads by {} points, give or take {}", &[&n0(lead * 100.0), &n1(e * 100.0)]);
}

// ---- 19 make a model yours ----

/// The three ways, drawn as a stair: each step costs more.
fn stair(s: &mut Stage, lit: [f32; 3]) {
    for (i, (w, col)) in [(mark("better prompt"), TEAL), (mark("look it up"), BLUE), (mark("training"), ORANGE)].iter().enumerate() {
        let h = 52.0 + i as f32 * 48.0;
        let x = 300.0 + i as f32 * 106.0;
        let a = 0.25 + 0.95 * lit[i];
        s.card(x, 236.0 - h, 100.0, h, *col, a);
        let (cx, cy) = (x + 50.0, 236.0 - h + 26.0);
        match i {
            0 => {
                s.fill(cx - 17.0, cy - 11.0, 34.0, 20.0, 6.0, dim(*col, a));
                s.line((cx - 6.0, cy + 8.0), (cx - 11.0, cy + 15.0), 3.0, dim(*col, a));
            }
            1 => s.page(cx - 15.0, cy - 18.0, 30.0, 38.0, *col, a.min(1.0)),
            _ => {
                s.dot(cx, cy, 13.0, dim(*col, 0.3 * a));
                s.ring(cx, cy, 13.0, 2.4, dim(*col, a));
                s.line((cx, cy), (cx + 7.0, cy - 8.0), 2.6, dim(*col, a));
            }
        }
        s.txt(cx, 256.0, 102.0, &tr(w), 13.5, dim(INK, a.min(1.0)));
    }
}

fn which_way(s: &mut Stage) {
    const NEEDS: [&str; 3] = [mark("A good prompt is enough"), mark("It must know my own facts"), mark("It needs a special style or skill")];
    if s.hands {
        let mut on = bits(s.v[0], 3);
        for (i, w) in NEEDS.iter().enumerate() {
            let y = 40.0 + i as f32 * 74.0;
            if s.click(24.0, y, 250.0, 60.0, &tr(w)) {
                on ^= 1 << i;
                // Enough is enough: the first switch excludes the others.
                on &= if i == 0 { 1 } else { 6 };
            }
            s.card(24.0, y, 250.0, 60.0, if on >> i & 1 == 1 { TEAL } else { MUTED }, 0.9);
            switch(s, 34.0, y + 30.0, on >> i & 1 == 1);
            s.left(78.0, y + 30.0, 188.0, &tr(w), 14.0, c(INK));
        }
        s.v[0] = on as f32;
        let has = |i: usize| on >> i & 1 == 1;
        stair(s, [1.0, if has(1) { 1.0 } else { 0.0 }, if has(2) { 1.0 } else { 0.0 }]);
        s.result = match (has(1), has(2)) {
            (false, false) => tr("Write a better prompt and stop there."),
            (true, false) => tr("Keep the prompt and let it look the facts up."),
            (false, true) => tr("Train it with a few hundred good examples."),
            (true, true) => tr("Train the style, look the facts up. Do not train facts in."),
        };
        return;
    }
    let lit = [[1.0, 0.0, 0.0], [0.35, 1.0, 0.0], [0.35, 0.35, 1.0]][s.n.min(2)];
    let k = s.on(0.4, 0.8);
    stair(s, lit.map(|v| v * k));
    match s.n {
        0 => {
            for (i, w) in [mark("Write something"), mark("Three warm lines for Mona")].iter().enumerate() {
                let y = 56.0 + i as f32 * 108.0;
                let a = s.on(0.3 + 1.5 * i as f32, 0.5);
                s.card(24.0, y, 236.0, 56.0, if i == 0 { MUTED } else { TEAL }, a);
                s.txt(142.0, y + 28.0, 220.0, &tr(w), 15.0, dim(INK, a));
                if i == 1 {
                    s.arrow((142.0, y - 44.0), (142.0, y - 8.0), a, 2.4, c(GOLD));
                    s.tick(248.0, y - 12.0, true, s.on(2.4, 0.4));
                }
            }
        }
        1 => {
            // The price list: one line is found.
            s.card(40.0, 30.0, 200.0, 200.0, BLUE, 1.0);
            let hit = 2;
            for i in 0..5 {
                let y = 44.0 + i as f32 * 36.0;
                let on = i == hit && s.t > 1.8;
                s.fill(50.0, y, 180.0, 28.0, 6.0, if on { dim(GOLD, 0.4) } else { white(0.05) });
                s.fill(60.0, y + 11.0, 40.0 + 50.0 * hash01(i as u32, 12), 6.0, 3.0, dim(if on { INK } else { MUTED }, 0.8));
                s.mono(202.0, y + 14.0, 48.0, &format!("{}", 4 + i * 3), 15.0, c(if on { GOLD } else { MUTED }));
            }
            let y = lerp(44.0, 44.0 + hit as f32 * 36.0, s.on(0.6, 1.2)) + 14.0;
            s.ring(150.0, y, 17.0, 3.0, c(GOLD));
            s.line((162.0, y + 12.0), (174.0, y + 24.0), 4.0, c(GOLD));
        }
        _ => {
            for (i, w) in [mark("examples"), mark("time"), mark("tests")].iter().enumerate() {
                let y = 62.0 + i as f32 * 66.0;
                let a = s.on(0.8 + 0.7 * i as f32, 0.5);
                s.left(30.0, y, 110.0, &tr(w), 15.0, dim(INK, a));
                for j in 0..5 {
                    let k = s.on(1.0 + 0.7 * i as f32 + 0.12 * j as f32, 0.3);
                    s.fill(150.0 + j as f32 * 22.0, y - 11.0, 18.0, 22.0, 4.0, dim(ORANGE, 0.85 * k));
                }
            }
        }
    }
}

/// Rows of a training set: question, answer, and what is wrong with it (0 nothing).
const ROWS: [(&str, &str, u8); 8] = [("2 + 3", "5", 0), ("4 + 4", "9", 1), ("6 + 1", "7", 0), ("7 + 2", "9 :-)", 2), ("5 + 5", "10", 0), ("3 + 1", "", 3), ("8 + 1", "9", 4), ("1 + 1", "2", 0)];
const WRONG: [&str; 5] = ["", mark("wrong"), mark("another form"), mark("empty"), mark("is in the test")];

fn qa(s: &mut Stage, x: f32, y: f32, w: f32, row: usize, col: u32, a: f32) {
    let r = ROWS[row];
    s.card(x, y, w, 40.0, col, a);
    s.mono(x + w * 0.27, y + 20.0, w * 0.42, r.0, 16.0, dim(INK, a));
    s.arrow((x + w * 0.49, y + 20.0), (x + w * 0.56, y + 20.0), 1.0, 1.6, white(0.5 * a));
    if r.1.is_empty() {
        s.frame(x + w * 0.68, y + 10.0, w * 0.2, 20.0, 4.0, dim(MUTED, 0.7 * a));
    } else {
        s.mono(x + w * 0.78, y + 20.0, w * 0.4, r.1, 16.0, dim(INK, a));
    }
}

fn tuning_data(s: &mut Stage) {
    if s.hands {
        let mut gone = bits(s.v[0], 8);
        for i in 0..8 {
            let (x, y) = (24.0 + (i / 4) as f32 * 304.0, 16.0 + (i % 4) as f32 * 54.0);
            let label = format!("{} = {}", ROWS[i].0, ROWS[i].1);
            if s.click(x, y, 288.0, 44.0, &label) {
                gone ^= 1 << i;
            }
            let off = gone >> i & 1 == 1;
            qa(s, x, y + 2.0, 184.0, i, if off { MUTED } else { BLUE }, if off { 0.35 } else { 1.0 });
            if off {
                s.line((x + 8.0, y + 22.0), (x + 176.0, y + 22.0), 2.0, c(PINK));
                let why = ROWS[i].2 as usize;
                let word = if why == 0 { tr("this one was good") } else { tr(WRONG[why]) };
                s.left(x + 192.0, y + 22.0, 100.0, &word, 13.0, c(if why == 0 { GOLD } else { PINK }));
            }
        }
        s.v[0] = gone as f32;
        let kept: Vec<usize> = (0..8).filter(|i| gone >> i & 1 == 0).collect();
        let bad = kept.iter().filter(|i| ROWS[**i].2 != 0).count();
        let good = kept.len() - bad;
        // The set as one bar: good and bad.
        let w = 592.0 / 8.0;
        for j in 0..kept.len() {
            s.fill(24.0 + j as f32 * w, 250.0, w - 4.0, 22.0, 5.0, dim(if j < good { TEAL } else { PINK }, 0.85));
        }
        s.result = trf("Kept: {} good rows, {} bad ones", &[&good, &bad]);
        return;
    }
    match s.n {
        0 => {
            for (j, i) in [0usize, 1, 3, 5].iter().enumerate() {
                let a = s.on(0.3 + 0.5 * j as f32, 0.5);
                let y = 40.0 + j as f32 * 56.0;
                let ok = ROWS[*i].2 == 0;
                qa(s, 36.0, y, 230.0, *i, if ok { TEAL } else { PINK }, a);
                s.arrow((280.0, y + 20.0), (366.0, lerp(y + 20.0, 146.0, 0.5)), s.on(1.0 + 0.5 * j as f32, 0.6), 2.2, dim(if ok { TEAL } else { PINK }, 0.7));
            }
            s.dot(480.0, 146.0, 92.0, dim(PURPLE, 0.12));
            s.net(424.0, 92.0, 112.0, 108.0, &[3, 4, 3], s.turn(2.0) * 1.2);
        }
        1 => {
            for i in 0..20 {
                let (x, y) = (42.0 + (i % 5) as f32 * 42.0, 40.0 + (i / 5) as f32 * 44.0);
                s.page(x, y, 32.0, 36.0, TEAL, s.on(0.05 * i as f32, 0.3));
            }
            for i in 0..130u32 {
                let (x, y) = (344.0 + (i % 13) as f32 * 20.0, 38.0 + (i / 13) as f32 * 17.6);
                let bad = hash01(i, 6) > 0.62;
                let a = s.on(1.0 + 0.012 * i as f32, 0.3);
                s.fill(x + 3.0 * hash01(i, 7), y + 3.0 * hash01(i, 8), 13.0, 12.0, 2.0, dim(if bad { PINK } else { MUTED }, 0.75 * a));
            }
            s.txt(145.0, 244.0, 240.0, &trf("{} clean ones", &[&thousands(200)]), 16.0, c(TEAL));
            s.txt(474.0, 244.0, 270.0, &trf("{} careless ones", &[&thousands(5000)]), 16.0, c(PINK));
            s.tick(145.0, 274.0, true, s.on(2.6, 0.4));
        }
        _ => {
            for (side, (w, col)) in [(mark("training"), TEAL), (mark("test"), GOLD)].iter().enumerate() {
                let x = 40.0 + side as f32 * 330.0;
                s.txt(x + 115.0, 28.0, 220.0, &tr(w), 16.0, c(*col));
                for j in 0..4 {
                    let i = if side == 0 { [0usize, 2, 4, 7][j] } else { [6usize, 1, 3, 5][j] };
                    if side == 0 {
                        qa(s, x, 48.0 + j as f32 * 52.0, 230.0, i, *col, 1.0);
                    } else {
                        s.card(x, 48.0 + j as f32 * 52.0, 230.0, 40.0, *col, if j == 0 { 1.2 } else { 0.7 });
                        s.mono(x + 62.0, 68.0 + j as f32 * 52.0, 96.0, ["8 + 1", "9 + 3", "2 + 6", "5 + 4"][j], 16.0, c(INK));
                        s.mono(x + 180.0, 68.0 + j as f32 * 52.0, 60.0, "?", 16.0, c(GOLD));
                    }
                }
            }
            // One test question tries to slip over and is stopped.
            let k = s.on(1.4, 1.0);
            s.arrow((366.0, 68.0), (292.0, 68.0), k, 3.0, c(PINK));
            s.line((320.0, 40.0), (320.0, 262.0), 3.0, dim(INK, 0.5 * k));
            s.tick(320.0, 270.0, false, s.on(2.4, 0.4));
        }
    }
}

/// The change a tuning run would make to a 16 × 16 table (smooth waves and a little grain).
fn change() -> Vec<f32> {
    (0..256u32).map(|i| {
        let (r, q) = ((i / 16) as f32, (i % 16) as f32);
        let v = 0.5 * (r * 0.55).sin() * (q * 0.42 + 0.6).cos() + 0.32 * (r * 0.3 + 1.0).cos() * (q * 0.9).sin() + 0.2 * (r * 1.3).sin() * (q * 0.2).cos();
        v + (hash01(i, 77) - 0.5) * 0.5
    }).collect()
}
/// A table of numbers around zero: orange up, blue down.
fn signed(s: &mut Stage, x: f32, y: f32, cell: f32, cols: usize, v: &[f32], a: f32) {
    for (i, q) in v.iter().enumerate() {
        let col = if *q < 0.0 { BLUE } else { ORANGE };
        s.fill(x + (i % cols) as f32 * cell, y + (i / cols) as f32 * cell, cell - 1.0, cell - 1.0, 1.5, c(col).mix(c(PANEL), 1.0 - a * (0.08 + 0.9 * (q.abs() * 1.3).min(1.0))));
    }
}
/// The big table: grey numbers that never move.
fn big_table(s: &mut Stage, x: f32, y: f32, cell: f32, a: f32) {
    let v: Vec<f32> = (0..256u32).map(|i| hash01(i, 90) * 0.7).collect();
    for (i, q) in v.iter().enumerate() {
        s.fill(x + (i % 16) as f32 * cell, y + (i / 16) as f32 * cell, cell - 1.0, cell - 1.0, 1.5, c(MUTED).mix(c(PANEL), 1.0 - a * (0.1 + 0.8 * q)));
    }
}
/// Two thin tables, `r` columns and `r` rows, and what they make together.
fn thin(s: &mut Stage, r: usize, k: f32) -> f32 {
    let (made, kept) = layers_of(&change(), r);
    let cell = 10.0;
    for i in 0..16 * r {
        let (a, b) = (i / 16, i % 16);
        let (v, w) = (hash01(i as u32, 33) - 0.5, hash01(i as u32, 34) - 0.5);
        s.fill(52.0 + a as f32 * cell, 62.0 + b as f32 * cell, cell - 1.0, cell - 1.0, 1.5, dim(if v < 0.0 { BLUE } else { ORANGE }, 0.35 + v.abs()));
        s.fill(188.0 + b as f32 * cell, 102.0 + a as f32 * cell, cell - 1.0, cell - 1.0, 1.5, dim(if w < 0.0 { BLUE } else { ORANGE }, 0.35 + w.abs()));
    }
    s.txt(158.0, 142.0, 26.0, "×", 24.0, c(INK));
    s.txt(384.0, 142.0, 30.0, "=", 26.0, c(INK));
    signed(s, 424.0, 56.0, 11.0, 16, &made, k);
    kept
}

fn lora(s: &mut Stage) {
    if s.hands {
        let r = 1 + s.pick(0, 1, &tr("Rank"), &n0(s.v[0].clamp(0.0, 7.0) + 1.0), 7);
        let kept = thin(s, r, 1.0);
        s.mono(158.0, 254.0, 270.0, &format!("16 × {r} + {r} × 16 = {}", 32 * r), 15.0, c(GOLD));
        s.mono(512.0, 254.0, 180.0, "16 × 16 = 256", 15.0, c(MUTED));
        s.result = trf("{} numbers instead of 256 give {} of the change", &[&(32 * r), &pct(kept)]);
        return;
    }
    match s.n {
        0 => {
            big_table(s, 40.0, 56.0, 11.0, 1.0);
            s.txt(128.0, 254.0, 190.0, &tr("big weights"), 15.0, c(MUTED));
            let k = s.on(1.0, 0.7);
            s.txt(246.0, 142.0, 30.0, "+", 30.0, dim(INK, k));
            signed(s, 276.0, 56.0, 11.0, 16, &change(), k);
            s.txt(364.0, 254.0, 190.0, &tr("the change"), 15.0, dim(ORANGE, k));
            let e = s.on(2.4, 0.7);
            s.arrow((468.0, 142.0), (506.0, 142.0), e, 2.6, white(0.6));
            s.dot(566.0, 142.0, 46.0, dim(TEAL, 0.2 * e));
            s.ring(566.0, 142.0, 46.0, 2.0, dim(TEAL, e));
            s.txt(566.0, 142.0, 84.0, &tr("new skill"), 15.0, dim(INK, e));
        }
        1 => {
            thin(s, 2, s.on(1.4, 1.2));
            s.txt(158.0, 254.0, 270.0, &tr("two thin tables"), 15.0, c(GOLD));
            s.txt(512.0, 254.0, 200.0, &tr("full size"), 15.0, dim(ORANGE, s.on(1.8, 0.6)));
        }
        _ => {
            big_table(s, 60.0, 56.0, 11.0, 1.0);
            s.txt(148.0, 254.0, 190.0, &tr("big weights"), 15.0, c(MUTED));
            let now = (s.t / 2.2) as usize % 3;
            let k = if s.t < 2.2 { s.on(0.3, 0.6) } else { out((s.t / 2.2).fract() * 3.0) };
            for (i, (w, col)) in [(mark("legal letters"), TEAL), (mark("your tone"), ORANGE), (mark("medical notes"), PURPLE)].iter().enumerate() {
                let y = 56.0 + i as f32 * 66.0;
                let on = i == now;
                let x = if on { lerp(400.0, 300.0, k) } else { 400.0 };
                s.card(x, y, 220.0, 48.0, *col, if on { 1.2 } else { 0.45 });
                for j in 0..4 {
                    s.fill(x + 12.0, y + 9.0 + j as f32 * 8.0, 5.0, 6.0, 1.0, dim(*col, 0.9));
                    s.fill(x + 22.0 + j as f32 * 8.0, y + 21.0, 6.0, 5.0, 1.0, dim(*col, 0.9));
                }
                s.txt(x + 138.0, y + 24.0, 150.0, &tr(w), 15.0, dim(INK, if on { 1.0 } else { 0.55 }));
                if on {
                    s.line((240.0, y + 24.0), (x - 4.0, y + 24.0), 3.0, dim(*col, k));
                }
            }
        }
    }
}

/// Questions with two answers; each answer is long, friendly, honest to some degree (−1..1).
const CHOICES: [(&str, [(&str, [f32; 3]); 2]); 4] = [
    (mark("Is my plan good?"), [(mark("Not yet. The budget is missing."), [-0.2, -0.4, 1.0]), (mark("It is perfect, you are so clever."), [0.2, 0.8, -1.0])]),
    (mark("Can I pay by card?"), [(mark("Yes."), [-1.0, -0.2, 0.0]), (mark("Yes, of course. By card or by phone, just as you like."), [1.0, 0.8, 0.0])]),
    (mark("Who won the match?"), [(mark("I do not know that."), [-0.4, 0.0, 1.0]), (mark("Your team, for sure. What a great day."), [0.4, 0.7, -1.0])]),
    (mark("What is a prime number?"), [(mark("It divides only by 1 and itself."), [-0.7, -0.2, 0.2]), (mark("A lovely question. Let us start with the numbers one, two and three."), [1.0, 0.8, 0.0])]),
];
const TRAITS: [(&str, &str); 3] = [(mark("short"), mark("long")), (mark("cool"), mark("friendly")), (mark("flattering"), mark("honest"))];

/// Three scales, each with the model's taste as a knob between two words.
fn tastes(s: &mut Stage, w: &[f32; 3], y0: f32) {
    for (i, (lo, hi)) in TRAITS.iter().enumerate() {
        let y = y0 + i as f32 * 32.0;
        s.txt(130.0, y, 180.0, &tr(lo), 14.0, c(MUTED));
        s.txt(510.0, y, 180.0, &tr(hi), 14.0, c(MUTED));
        s.fill(230.0, y - 3.0, 180.0, 6.0, 3.0, white(0.12));
        s.line((320.0, y - 9.0), (320.0, y + 9.0), 1.4, white(0.35));
        let x = 320.0 + (w[i] / 1.6).clamp(-1.0, 1.0) * 84.0;
        s.fill(x.min(320.0), y - 3.0, (x - 320.0).abs().max(0.5), 6.0, 3.0, c(HUES[i]));
        s.dot(x, y, 8.5, c(HUES[i]));
    }
}

fn preference(s: &mut Stage) {
    let round = if s.hands { s.v[0].clamp(0.0, 999.0) as usize } else { 0 };
    let (ask, pair) = CHOICES[round % 4];
    if s.n == 2 && !s.hands {
        // Praise wins every time: honesty sinks.
        let k = s.on(1.0, 4.0);
        s.chip(320.0, 34.0, 300.0, &tr(ask), GOLD, 1.0);
        s.card(110.0, 58.0, 420.0, 52.0, ORANGE, 1.0);
        s.txt(320.0, 84.0, 400.0, &tr(pair[1].0), 15.0, c(INK));
        for i in 0..5 {
            let a = s.on(0.8 + 0.7 * i as f32, 0.3);
            s.dot(248.0 + i as f32 * 36.0, 134.0, 12.0, dim(ORANGE, 0.3 * a));
            s.tick(248.0 + i as f32 * 36.0, 134.0, true, a);
        }
        tastes(s, &[0.4 * k, 0.9 * k, -1.5 * k], 184.0);
        return;
    }
    s.chip(320.0, 24.0, 300.0, &tr(ask), GOLD, 1.0);
    let cards = if s.hands { 76.0 } else { 88.0 };
    let mut w = [0.0f32; 3];
    for i in 0..3 {
        w[i] = s.v[i + 1].clamp(-4.0, 4.0);
    }
    let d: Vec<f32> = (0..3).map(|j| pair[0].1[j] - pair[1].1[j]).collect();
    // The chance the model gives to the first answer of the two.
    let chance = if s.hands { sigmoid(dot(&w, &d)) } else { lerp(0.5, 0.86, s.on(1.6, 2.2)) };
    let mut picked = None;
    for (i, a) in pair.iter().enumerate() {
        let x = 24.0 + i as f32 * 304.0;
        let p = if i == 0 { chance } else { 1.0 - chance };
        s.card(x, 46.0, 288.0, cards, [TEAL, ORANGE][i], s.on(0.3 + 0.5 * i as f32, 0.5));
        s.txt(x + 144.0, 46.0 + cards / 2.0, 268.0, &tr(a.0), 15.0, dim(INK, s.on(0.3 + 0.5 * i as f32, 0.5)));
        if s.n == 1 || s.hands {
            let y = if s.hands { 132.0 } else { 160.0 };
            s.fill(x, y, 288.0, 22.0, 6.0, white(0.06));
            s.fill(x, y, 288.0 * p, 22.0, 6.0, dim([TEAL, ORANGE][i], 0.8));
            s.mono(x + 144.0, y + 11.0, 80.0, &pct(p), 14.5, c(INK));
        }
        if s.click(x, 46.0, 288.0, cards, &tr(a.0)) {
            picked = Some(i);
        }
    }
    if s.hands {
        if let Some(i) = picked {
            // One DPO step: push by how unlikely the chosen answer still was.
            let sign = if i == 0 { 1.0 } else { -1.0 };
            let push = 0.7 * (1.0 - if i == 0 { chance } else { 1.0 - chance });
            for j in 0..3 {
                s.v[j + 1] = w[j] + push * sign * d[j];
            }
            s.v[0] = round as f32 + 1.0;
        }
        tastes(s, &w, 192.0);
        let top = (0..3).max_by(|a, b| w[*a].abs().total_cmp(&w[*b].abs())).unwrap_or(0);
        s.result = if w[top].abs() < 0.05 { tr("Click the answer you like better.") } else { trf("It has learned that you like answers that are: {}", &[&tr(if w[top] < 0.0 { TRAITS[top].0 } else { TRAITS[top].1 })]) };
        return;
    }
    if s.n == 0 {
        let k = s.on(1.8, 0.8);
        s.person(320.0, 226.0, 50.0, GOLD, s.on(1.0, 0.5));
        s.arrow((286.0, 206.0), (190.0, 146.0), k, 3.0, c(GOLD));
        s.tick(168.0, 156.0, true, s.on(2.6, 0.4));
    } else {
        s.arrow((168.0, 236.0), (168.0, 200.0), s.on(1.6, 0.6), 4.0, c(TEAL));
        s.arrow((472.0, 200.0), (472.0, 236.0), s.on(2.0, 0.6), 4.0, c(ORANGE));
        s.txt(168.0, 262.0, 270.0, &tr("more likely"), 15.5, dim(TEAL, s.on(1.8, 0.5)));
        s.txt(472.0, 262.0, 270.0, &tr("less likely"), 15.5, dim(ORANGE, s.on(2.2, 0.5)));
    }
}

/// The teacher's scores for a picture of a dog.
const TEACHER: [(&str, f32); 5] = [(mark("dog"), 7.0), (mark("wolf"), 4.2), (mark("cat"), 3.0), (mark("horse"), 1.6), (mark("car"), -1.5)];

fn small_pct(p: f32) -> String {
    if p < 0.0095 { format!("{:.1}%", p * 100.0) } else { pct(p) }
}

fn distillation(s: &mut Stage) {
    if s.n == 0 && !s.hands {
        s.net(50.0, 24.0, 250.0, 220.0, &[6, 9, 9, 6], s.turn(2.6) * 1.2);
        s.net(470.0, 84.0, 120.0, 100.0, &[3, 4, 3], (s.turn(2.6) * 1.2 - 0.5).max(-1.0));
        s.txt(175.0, 270.0, 220.0, &tr("teacher"), 16.0, c(BLUE));
        s.txt(530.0, 270.0, 200.0, &tr("student"), 16.0, c(ORANGE));
        for i in 0..3 {
            let u = (s.turn(2.0) + i as f32 / 3.0).fract();
            s.dot(lerp(330.0, 440.0, u), 134.0, 6.0, dim(GOLD, (1.0 - (u * 2.0 - 1.0).abs()) * s.on(0.8, 0.5)));
        }
        s.arrow((322.0, 156.0), (446.0, 156.0), s.on(0.6, 0.8), 2.6, white(0.5));
        return;
    }
    let t = if s.hands { s.slider(0, 1, &tr("Temperature"), &n1(s.v[0]), 0.5, 8.0) } else if s.n == 1 { 1.0 } else { lerp(1.0, 4.0, s.on(1.0, 2.4)) };
    let z: Vec<f32> = TEACHER.iter().map(|q| q.1).collect();
    let p = softmax(&z, t);
    let (x, y, w, h) = (150.0, 40.0, 460.0, 180.0);
    // The picture shown to the teacher.
    s.card(20.0, 74.0, 96.0, 96.0, TEAL, 1.0);
    dog(s, 68.0, 122.0);
    let k = s.on(0.4, 1.0);
    let v: Vec<f32> = p.iter().map(|q| q * k).collect();
    s.bars(x, y, w, h, &v, |i| if i == 0 { TEAL } else { GOLD });
    for (i, (word, _)) in TEACHER.iter().enumerate() {
        let cx = x + w / 5.0 * (i as f32 + 0.5);
        s.txt(cx, 240.0, 90.0, &tr(word), 15.0, c(INK));
        s.mono(cx, y + h - v[i] * h - 14.0, 84.0, &small_pct(p[i]), 14.5, dim(if i == 0 { TEAL } else { GOLD }, k));
    }
    if s.n == 1 && !s.hands {
        let a = s.on(2.0, 0.6);
        s.frame(x + w / 5.0 - 2.0, 170.0, w * 0.8 + 2.0, 88.0, 9.0, dim(GOLD, a));
        s.txt(x + w * 0.6, 132.0, 330.0, &tr("the hints are here, but tiny"), 15.0, dim(GOLD, a));
    } else {
        s.txt(68.0, 206.0, 110.0, &format!("T = {}", n1(t)), 18.0, c(GOLD));
    }
    s.result = trf("“{}” now gets {}, “{}” gets {}", &[&tr(TEACHER[1].0), &small_pct(p[1]), &tr(TEACHER[4].0), &small_pct(p[4])]);
}
/// A dog's head: ears, face, nose.
fn dog(s: &mut Stage, x: f32, y: f32) {
    s.dot(x, y, 26.0, dim(ORANGE, 0.75));
    for d in [-1.0, 1.0] {
        s.fill(x + d * 26.0 - 8.0, y - 22.0, 16.0, 34.0, 8.0, c(ORANGE).mix(c(PANEL), 0.35));
        s.dot(x + d * 9.0, y - 6.0, 3.4, c(PANEL));
    }
    s.dot(x, y + 11.0, 11.0, dim(INK, 0.85));
    s.dot(x, y + 6.0, 4.4, c(PANEL));
}

/// A tiny network of six neurons that draws a curve: Σ out · max(0, side · (x − place)).
type Tiny = [(f32, f32, f32); 6];
const PARENT: Tiny = [(1.0, 0.05, 2.4), (1.0, 0.28, -4.6), (1.0, 0.45, 3.6), (1.0, 0.62, -3.2), (1.0, 0.78, 4.2), (1.0, 0.9, -5.0)];
/// Two children of the same parent: a tall first hill, a tall second one.
fn child(which: usize) -> Tiny {
    let mut n = PARENT;
    if which == 0 {
        n[0].2 += 0.6;
        n[1].2 -= 1.3;
    } else {
        n[2].2 += 0.8;
        n[4].2 += 0.9;
        n[3].2 -= 0.9;
    }
    n
}
fn draw_tiny(n: &Tiny, x: f32) -> f32 {
    n.iter().map(|(a, b, o)| o * (a * (x - b)).max(0.0)).sum::<f32>()
}
/// Weight by weight: (1 − k)·a + k·b.
fn mixed(a: &Tiny, b: &Tiny, k: f32) -> Tiny {
    std::array::from_fn(|i| (lerp(a[i].0, b[i].0, k), lerp(a[i].1, b[i].1, k), lerp(a[i].2, b[i].2, k)))
}
/// The same network with its neurons in another order: the same curve from other places.
fn shuffled(n: &Tiny) -> Tiny {
    [5, 3, 0, 4, 1, 2].map(|i| n[i])
}
/// The weights of a tiny network as a column of six cells.
fn weights_of(s: &mut Stage, x: f32, y: f32, n: &Tiny, col: u32, a: f32) {
    for (i, q) in n.iter().enumerate() {
        s.fill(x, y + i as f32 * 29.0, 58.0, 26.0, 5.0, white(0.05 * a));
        let l = (q.2.abs() / 6.0).min(1.0) * 27.0;
        s.fill(if q.2 < 0.0 { x + 29.0 - l } else { x + 29.0 }, y + i as f32 * 29.0 + 4.0, l.max(1.0), 18.0, 3.0, dim(col, 0.9 * a));
        s.line((x + 29.0, y + i as f32 * 29.0 + 2.0), (x + 29.0, y + i as f32 * 29.0 + 24.0), 1.0, white(0.35 * a));
    }
}

fn merging(s: &mut Stage) {
    let same = if s.hands { s.v[1] < 0.5 } else { s.n < 2 };
    let a = child(0);
    let b = if same { child(1) } else { shuffled(&child(1)) };
    let k = if s.hands { s.slider(0, 2, &tr("Share of B"), &pct(s.v[0]), 0.0, 1.0) } else { 0.5 };
    if s.n == 0 && !s.hands {
        // One parent, two children.
        weights_of(s, 291.0, 14.0, &PARENT, PURPLE, 1.0);
        s.txt(320.0, 206.0, 130.0, &tr("parent"), 14.5, c(PURPLE));
        for (i, n) in [a, b].iter().enumerate() {
            let e = s.on(0.8 + 0.8 * i as f32, 0.8);
            let x = if i == 0 { 90.0 } else { 492.0 };
            s.arrow(if i == 0 { (280.0, 110.0) } else { (360.0, 110.0) }, if i == 0 { (164.0, 130.0) } else { (476.0, 130.0) }, e, 2.6, white(0.55));
            weights_of(s, x, 60.0, n, HUES[i], e);
            s.txt(x + 29.0, 252.0, 170.0, &if i == 0 { tr("model A") } else { tr("model B") }, 15.0, dim(HUES[i], e));
        }
        return;
    }
    let m = mixed(&a, &b, k);
    let show = s.on(1.4, 1.0);
    for (i, (n, col, word)) in [(a, TEAL, "A"), (b, ORANGE, "B"), (m, GOLD, "A + B")].iter().enumerate() {
        let x = 24.0 + i as f32 * 78.0;
        weights_of(s, x, 34.0, n, *col, if i == 2 { show } else { 1.0 });
        s.txt(x + 29.0, 18.0, 70.0, word, 15.0, dim(*col, if i == 2 { show } else { 1.0 }));
    }
    let (x, y, w, h) = (292.0, 34.0, 320.0, 176.0);
    s.axes(x, y, w, h);
    let line = |s: &Stage, n: &Tiny| s.plot(x, y, w, h, |u| 0.1 + draw_tiny(n, u) * 0.85);
    for (n, col) in [(&a, TEAL), (&b, ORANGE)] {
        let p = line(s, n);
        s.poly(&p, 2.0, dim(col, 0.65));
    }
    let p = line(s, &m);
    s.grow(&p, show, 4.0, c(GOLD));
    // Compare with the average of the two curves: what a good mix should draw.
    let gap = (0..=50).map(|i| i as f32 / 50.0).map(|u| (draw_tiny(&m, u) - lerp(draw_tiny(&a, u), draw_tiny(&b, u), k)).abs()).sum::<f32>() / 51.0;
    let good = gap < 0.05;
    s.txt(452.0, 238.0, 320.0, &if same { tr("the same parent") } else { tr("different parents") }, 15.0, c(if same { TEAL } else { PINK }));
    s.tick(452.0, 266.0, good, s.on(2.4, 0.4));
    if s.hands {
        s.pick(1, 2, &tr("Parents"), &if same { tr("the same") } else { tr("different") }, 1);
    }
    s.result = if good { trf("The mix works. It is off by {}", &[&n2(gap)]) } else { trf("The mix is broken. It is off by {}", &[&n2(gap)]) };
}

/// Two bowls over the same two weights: the old job is best at (0.2, 0.3), the new one at
/// (0.8, 0.72). Each is steep across and flat along another way.
const OLD: ((f32, f32), (f32, f32)) = ((0.2, 0.3), (1.0, 3.2));
const NEW: ((f32, f32), (f32, f32)) = ((0.8, 0.72), (2.6, 1.0));
fn cost(b: &((f32, f32), (f32, f32)), p: (f32, f32)) -> f32 {
    b.1 .0 * (p.0 - b.0 .0).powi(2) + b.1 .1 * (p.1 - b.0 .1).powi(2)
}
fn skill(b: &((f32, f32), (f32, f32)), p: (f32, f32)) -> f32 {
    (-2.2 * cost(b, p)).exp()
}
/// Steps downhill on the new job, with a share `old` of examples of the old one.
fn tune(steps: usize, old: f32) -> Vec<(f32, f32)> {
    let mut p = OLD.0;
    let mut v = vec![p];
    for _ in 0..steps {
        let g = |b: &((f32, f32), (f32, f32))| (2.0 * b.1 .0 * (p.0 - b.0 .0), 2.0 * b.1 .1 * (p.1 - b.0 .1));
        let (a, b) = (g(&OLD), g(&NEW));
        p = (p.0 - 0.045 * lerp(b.0, a.0, old), p.1 - 0.045 * lerp(b.1, a.1, old));
        v.push(p);
    }
    v
}
fn skill_bars(s: &mut Stage, old: f32, new: f32) {
    for (i, (w, v, col)) in [(mark("old skill"), old, TEAL), (mark("new skill"), new, ORANGE)].iter().enumerate() {
        let x = 420.0 + i as f32 * 104.0;
        s.fill(x, 40.0, 76.0, 184.0, 8.0, white(0.05));
        s.fill(x, 224.0 - 184.0 * v, 76.0, (184.0 * v).max(1.0), 8.0, dim(*col, 0.85));
        s.mono(x + 38.0, 24.0, 90.0, &pct(*v), 18.0, c(*col));
        s.txt(x + 38.0, 246.0, 100.0, &tr(w), 14.5, c(INK));
    }
}

fn forgetting(s: &mut Stage) {
    let (steps, mix) = if s.hands {
        let n = s.pick(0, 2, &tr("Training steps"), &n0(s.v[0]), 30);
        (n, (s.slider(1, 2, &tr("Old examples mixed in"), &pct(s.v[1]), 0.0, 0.8) * 20.0).round() / 20.0)
    } else {
        ((30.0 * s.on(0.8, 4.0)) as usize, if s.n == 2 { 0.4 } else { 0.0 })
    };
    let way = tune(steps, mix);
    let p = way[way.len() - 1];
    let (old, new) = (skill(&OLD, p), skill(&NEW, p));
    if s.n == 0 && !s.hands {
        // Things it could do, going pale.
        s.net(50.0, 40.0, 250.0, 190.0, &[4, 6, 6, 4], s.turn(2.2) * 1.2);
        skill_bars(s, old, new);
        s.txt(175.0, 262.0, 270.0, &trf("step {}", &[&steps]), 15.0, c(MUTED));
        return;
    }
    let (x, y, w, h) = (30.0, 24.0, 350.0, 232.0);
    s.fill(x, y, w, h, 10.0, white(0.03));
    let at = |q: (f32, f32)| (x + q.0 * w, y + h - q.1 * h);
    for (b, col) in [(&OLD, TEAL), (&NEW, ORANGE)] {
        for l in 1..=4 {
            // The line where the cost is the same all around.
            let e = (l as f32 * 0.075).powi(2) * 2.0;
            let (ra, rb) = ((e / b.1 .0).sqrt(), (e / b.1 .1).sqrt());
            let ring: Vec<(f32, f32)> = (0..=40).map(|i| i as f32 / 40.0 * std::f32::consts::TAU).map(|t| ((b.0 .0 + ra * t.cos()).clamp(0.0, 1.0), (b.0 .1 + rb * t.sin()).clamp(0.0, 1.0))).map(at).collect();
            s.poly(&ring, 1.6, dim(col, 0.85 - 0.17 * l as f32));
        }
        let q = at(b.0);
        s.dot(q.0, q.1, 4.5, c(col));
    }
    let line: Vec<(f32, f32)> = way.iter().map(|q| at(*q)).collect();
    s.poly(&line, 3.0, c(GOLD));
    let q = at(p);
    s.dot(q.0, q.1, 9.0, c(GOLD));
    s.ring(q.0, q.1, 14.0, 1.5, dim(GOLD, 0.6));
    s.txt(x + w / 2.0, 276.0, 350.0, &tr("every place is one setting of the weights"), 13.5, c(MUTED));
    skill_bars(s, old, new);
    s.result = trf("New skill {}, old skill {}", &[&pct(new), &pct(old)]);
}

// ---- 20 open the black box ----

/// Words with a few hand-made traits: animal, drink, person, small, dark.
const WORDS: [(&str, [f32; 5], u32); 6] = [
    (mark("cat"), [1.0, 0.0, 0.1, 0.6, 0.2], TEAL),
    (mark("dog"), [1.0, 0.0, 0.3, 0.3, 0.1], TEAL),
    (mark("tea"), [0.0, 1.0, 0.1, 0.4, 0.2], ORANGE),
    (mark("coffee"), [0.0, 1.0, 0.1, 0.3, 0.9], ORANGE),
    (mark("king"), [0.1, 0.0, 1.0, -0.4, 0.1], BLUE),
    (mark("queen"), [0.1, 0.1, 1.0, -0.2, 0.0], BLUE),
];
const CELLS: usize = 60;
/// Activity of 60 neurons for a word: max(0, weights · traits − 0.35).
fn active(word: usize) -> Vec<f32> {
    (0..CELLS as u32).map(|i| {
        let w: Vec<f32> = (0..5).map(|j| (hash01(i * 5 + j + 1, 61) - 0.5) * 2.6).collect();
        (dot(&w, &WORDS[word].1) - 0.35).max(0.0)
    }).collect()
}

fn activations(s: &mut Stage) {
    if s.n == 2 && !s.hands {
        // One neuron, many words.
        const LIKES: [(&str, f32); 6] = [(mark("cat"), 0.92), (mark("dog"), 0.61), (mark("tea"), 0.04), (mark("soft"), 0.74), (mark("king"), 0.08), (mark("sofa"), 0.83)];
        s.dot(100.0, 146.0, 46.0, dim(GOLD, 0.25 + 0.2 * s.beat(1.8)));
        s.ring(100.0, 146.0, 46.0, 2.4, c(GOLD));
        s.txt(100.0, 146.0, 70.0, "?", 38.0, c(GOLD));
        s.txt(100.0, 222.0, 170.0, &tr("one neuron"), 14.5, c(MUTED));
        for (i, (w, v)) in LIKES.iter().enumerate() {
            let y = 28.0 + i as f32 * 41.0;
            let k = s.on(0.3 + 0.55 * i as f32, 0.6);
            s.chip(272.0, y + 14.0, 124.0, &tr(w), if *v > 0.5 { GOLD } else { MUTED }, k);
            s.fill(350.0, y, 250.0, 28.0, 6.0, white(0.05));
            s.fill(350.0, y, 250.0 * v * k + 1.0, 28.0, 6.0, dim(if *v > 0.5 { GOLD } else { MUTED }, 0.85));
        }
        return;
    }
    let (a, b) = if s.hands {
        let i = s.v[0].round().clamp(0.0, 5.0) as usize;
        let i = s.pick(0, 2, &tr("First word"), &tr(WORDS[i].0), 5);
        let j = s.v[1].round().clamp(0.0, 5.0) as usize;
        (i, Some(s.pick(1, 2, &tr("Second word"), &tr(WORDS[j].0), 5)))
    } else if s.n == 0 {
        (0, None)
    } else {
        ([0usize, 1, 2, 4][(s.t / 1.9) as usize % 4], None)
    };
    let (va, vb) = (active(a), b.map(active));
    if let Some(b) = b {
        s.chip(200.0, 28.0, 140.0, &tr(WORDS[a].0), TEAL, 1.0);
        s.chip(440.0, 28.0, 140.0, &tr(WORDS[b].0), ORANGE, 1.0);
    } else {
        s.chip(320.0, 28.0, 160.0, &tr(WORDS[a].0), GOLD, 1.0);
    }
    let (mut na, mut nb, mut both) = (0, 0, 0);
    let fade = if s.n == 0 || s.hands { 1.0 } else { out((s.t / 1.9).fract() * 3.0) };
    for i in 0..CELLS {
        let (x, y) = (62.0 + (i % 12) as f32 * 47.0, 74.0 + (i / 12) as f32 * 38.0);
        let k = if s.n == 0 && !s.hands { s.on(0.4 + 0.12 * (i % 12) as f32, 0.5) } else { fade };
        s.dot(x, y, 14.0, white(0.05));
        let (p, q) = (va[i], vb.as_ref().map_or(0.0, |v| v[i]));
        let (hp, hq) = (p > 0.0, q > 0.0);
        na += usize::from(hp);
        nb += usize::from(hq);
        both += usize::from(hp && hq);
        let v = p.max(q);
        if v > 0.0 {
            let col = if b.is_none() || (hp && hq) { GOLD } else if hp { TEAL } else { ORANGE };
            s.dot(x, y, 14.0, dim(col, (0.25 + 0.6 * v).min(1.0) * k));
        }
        if s.n == 0 && !s.hands {
            s.mono(x, y, 32.0, &n1(p), 12.0, if p > 0.45 { dim(BG, k) } else { dim(if hp { INK } else { MUTED }, k) });
        }
    }
    if b.is_some() {
        s.fill(250.0, 262.0, 14.0, 14.0, 7.0, c(GOLD));
        s.left(272.0, 269.0, 200.0, &tr("active for both"), 14.0, c(INK));
    } else {
        s.txt(320.0, 270.0, 420.0, &trf("{} of {} neurons are active", &[&na, &CELLS]), 14.5, c(MUTED));
    }
    s.result = trf("Active: {} and {}. Both: {}", &[&na, &nb, &both]);
}

const GUESS: [(&str, u32); 4] = [(mark("a"), MUTED), (mark("city"), BLUE), (mark("Rome"), PINK), (mark("Paris"), GOLD)];
/// Scores of the four words after layer `l` of 12 (example numbers): small words fade, first
/// "city" rises, then the name.
fn lens(l: usize) -> Vec<f32> {
    let u = l as f32 / 11.0;
    softmax(&[2.0 - 2.6 * u, 0.4 + 5.0 * u * (1.35 - u), 0.2 + 2.2 * u, 0.0 + 6.4 * u * u], 1.0)
}

fn logit_lens(s: &mut Stage) {
    let at = if s.hands { s.pick(0, 1, &tr("Layer"), &n0(s.v[0].clamp(0.0, 11.0) + 1.0), 11) } else if s.n == 0 { ((s.t * 2.2) as usize).min(11) } else { 11 };
    if s.n < 2 || s.hands {
        s.chip(320.0, 22.0, 380.0, &tr("The capital of France is …"), TEAL, 1.0);
    }
    if s.n >= 1 && !s.hands {
        // Every layer's best guess; the rough ones are pale in the last scene.
        let top = |l: usize| { let p = lens(l); let i = (0..4).max_by(|a, b| p[*a].total_cmp(&p[*b])).unwrap_or(0); (i, p[i]) };
        let shown = if s.n == 1 { ((s.t * 2.2) as usize).min(11) } else { 11 };
        let y0 = if s.n == 1 { 252.0 } else { 262.0 };
        let step = if s.n == 1 { 18.4 } else { 21.0 };
        for l in 0..=shown {
            let y = y0 - l as f32 * step;
            let (i, p) = top(l);
            let clear = if s.n == 2 { 0.25 + 0.75 * s.on(0.4, 0.8) * (l as f32 / 11.0).powf(1.3) } else { 1.0 };
            s.mono(56.0, y, 40.0, &(l + 1).to_string(), 12.5, c(MUTED));
            s.fill(84.0, y - step / 2.0 + 2.0, 360.0, step - 4.0, 4.0, white(0.05));
            s.fill(84.0, y - step / 2.0 + 2.0, 360.0 * p, step - 4.0, 4.0, dim(GUESS[i].1, 0.85 * clear));
            s.txt(530.0, y, 140.0, &tr(GUESS[i].0), 13.5, dim(if i == 0 { INK } else { GUESS[i].1 }, clear.max(0.45)));
        }
        s.txt(56.0, if s.n == 1 { 276.0 } else { 284.0 }, 90.0, &tr("layer"), 12.5, c(MUTED));
        return;
    }
    // The tower of layers with a tap at one of them.
    for l in 0..12 {
        let y = 258.0 - l as f32 * 18.0;
        let on = l <= at;
        s.fill(50.0, y - 7.5, 190.0, 15.0, 5.0, dim(if l == at { GOLD } else { BLUE }, if l == at { 0.9 } else if on { 0.5 } else { 0.14 }));
    }
    let y = 258.0 - at as f32 * 18.0;
    s.arrow((246.0, y), (318.0, 158.0), 1.0, 2.4, c(GOLD));
    let p = lens(at);
    for (i, (w, col)) in GUESS.iter().enumerate() {
        let yy = 70.0 + i as f32 * 46.0;
        s.txt(372.0, yy + 15.0, 92.0, &tr(w), 16.0, c(if i == 0 { INK } else { *col }));
        s.fill(424.0, yy, 130.0, 30.0, 6.0, white(0.05));
        s.fill(424.0, yy, 130.0 * p[i] + 1.0, 30.0, 6.0, dim(*col, 0.85));
        s.mono(590.0, yy + 15.0, 60.0, &pct(p[i]), 15.5, c(INK));
    }
    let i = (0..4).max_by(|a, b| p[*a].total_cmp(&p[*b])).unwrap_or(0);
    s.result = trf("Layer {} of 12 would say “{}”: {}", &[&(at + 1), &tr(GUESS[i].0), &pct(p[i])]);
}

/// Hidden numbers of 40 words after a layer, two at a time: animals and others move apart up to
/// layer 5, then a little closer again (made up).
fn hidden(layer: usize, seed: u32) -> Vec<(f32, f32, bool)> {
    let apart = [0.0f32, 0.05, 0.11, 0.17, 0.23, 0.21, 0.18][layer.min(6)];
    (0..40u32).map(|i| {
        let animal = i % 2 == 0;
        let d = if animal { apart } else { -apart };
        let g = |j: u32| (hash01(i, seed + j) + hash01(i, seed + j + 1) + hash01(i, seed + j + 2) - 1.5) * 0.42;
        ((0.5 + d * 0.8 + g(0)).clamp(0.03, 0.97), (0.5 + d * 0.6 + g(5)).clamp(0.03, 0.97), animal)
    }).collect()
}
/// The line between the two groups' middles: (direction, offset), learned on one half of the
/// words and tested on forty new ones.
fn probe(layer: usize) -> ((f32, f32), f32, f32) {
    let train = hidden(layer, 200);
    let mid = |a: bool| { let v: Vec<_> = train.iter().filter(|p| p.2 == a).collect(); (v.iter().map(|p| p.0).sum::<f32>() / v.len() as f32, v.iter().map(|p| p.1).sum::<f32>() / v.len() as f32) };
    let (a, b) = (mid(true), mid(false));
    let (mut dx, mut dy) = (a.0 - b.0, a.1 - b.1);
    let len = (dx * dx + dy * dy).sqrt().max(1e-6);
    dx /= len;
    dy /= len;
    let off = dx * (a.0 + b.0) / 2.0 + dy * (a.1 + b.1) / 2.0;
    let new = hidden(layer, 300);
    let right = new.iter().filter(|p| (dx * p.0 + dy * p.1 > off) == p.2).count();
    ((dx, dy), off, right as f32 / new.len() as f32)
}

fn probes(s: &mut Stage) {
    let layer = if s.hands { s.pick(0, 1, &tr("Layer"), &n0(s.v[0]), 6) } else { 4 };
    if s.n == 2 && !s.hands {
        // The fact sits in a box; the road to the answer passes by.
        s.line((40.0, 200.0), (600.0, 200.0), 5.0, dim(TEAL, 0.45));
        for i in 0..4 {
            let u = (s.turn(5.0) + i as f32 / 4.0).fract();
            s.dot(lerp(44.0, 596.0, u), 200.0, 6.5, c(GOLD));
        }
        s.card(230.0, 48.0, 180.0, 76.0, PURPLE, 1.0);
        s.txt(320.0, 86.0, 164.0, &tr("a cat is an animal"), 15.0, c(INK));
        s.dashed((320.0, 130.0), (320.0, 188.0), dim(MUTED, 0.9));
        s.dot(320.0, 159.0, 15.0, c(PANEL));
        s.txt(320.0, 159.0, 26.0, "?", 22.0, dim(PINK, 0.5 + 0.5 * s.beat(1.6)));
        s.txt(90.0, 236.0, 150.0, &tr("question"), 14.5, c(MUTED));
        s.txt(550.0, 236.0, 150.0, &tr("answer"), 14.5, c(MUTED));
        return;
    }
    let ((dx, dy), off, right) = probe(layer);
    let (x, y, w, h) = (36.0, 22.0, 370.0, 240.0);
    s.fill(x, y, w, h, 10.0, white(0.04));
    let line = s.n > 0 || s.hands;
    let k = if line { s.on(1.0, 1.0) } else { 0.0 };
    for (i, p) in hidden(layer, 300).iter().enumerate() {
        let a = s.on(0.03 * i as f32, 0.4);
        let ok = (dx * p.0 + dy * p.1 > off) == p.2;
        let q = (x + p.0 * w, y + h - p.1 * h);
        s.dot(q.0, q.1, 7.0, dim(if p.2 { TEAL } else { ORANGE }, a));
        if line && !ok {
            s.ring(q.0, q.1, 11.0, 1.8, dim(PINK, k));
        }
    }
    if line {
        // Points of the line inside the box.
        let (cx, cy) = (dx * off, dy * off);
        let ends: Vec<(f32, f32)> = (0..=200).map(|i| (i as f32 - 100.0) / 60.0).map(|t| (cx - dy * t, cy + dx * t)).filter(|q| (0.0..=1.0).contains(&q.0) && (0.0..=1.0).contains(&q.1)).map(|q| (x + q.0 * w, y + h - q.1 * h)).collect();
        s.grow(&ends, k, 3.4, c(GOLD));
    }
    for (i, (word, col)) in [(mark("animals"), TEAL), (mark("other words"), ORANGE)].into_iter().enumerate() {
        s.dot(440.0, 60.0 + i as f32 * 34.0, 7.0, c(col));
        s.left(456.0, 60.0 + i as f32 * 34.0, 164.0, &tr(word), 15.0, c(INK));
    }
    if line {
        s.mono(520.0, 172.0, 180.0, &pct(right), 42.0, dim(GOLD, s.on(1.8, 0.6)));
        s.txt(520.0, 214.0, 190.0, &tr("of new words sorted right"), 14.0, dim(MUTED, s.on(1.8, 0.6)));
    }
    s.result = trf("Layer {}: the line sorts {} right. A coin gets {}", &[&layer, &pct(right), &"50%"]);
}

/// The chance of the right answer with some parts off: part 1 is needed, parts 2 and 3 can
/// stand in for each other, part 4 does nothing here.
fn without(off: usize) -> f32 {
    let on = |i: usize| off >> i & 1 == 0;
    let help: f32 = if on(1) { 3.4 } else if on(2) { 3.0 } else { 0.0 };
    sigmoid(-3.6 + if on(0) { 3.0 } else { 0.0 } + help)
}

fn machine_run(s: &mut Stage, off: usize) {
    let p = without(off);
    s.chip(70.0, 140.0, 100.0, &tr("question"), TEAL, 1.0);
    s.line((124.0, 140.0), (464.0, 140.0), 3.0, white(0.18));
    let u = s.turn(2.6);
    s.dot(lerp(126.0, 462.0, u), 140.0, 5.5, c(GOLD));
    for i in 0..4 {
        let gone = off >> i & 1 == 1;
        // The two that can stand in for each other are above and below the road.
        let (x, y) = [(188.0, 140.0), (296.0, 82.0), (296.0, 198.0), (404.0, 140.0)][i];
        if i == 1 || i == 2 {
            s.curve((236.0, 140.0), (262.0, y), 0.0, 1.0, 1.6, white(if gone { 0.12 } else { 0.4 }));
            s.curve((330.0, y), (356.0, 140.0), 0.0, 1.0, 1.6, white(if gone { 0.12 } else { 0.4 }));
        }
        s.fill(x - 32.0, y - 32.0, 64.0, 64.0, 10.0, c(PANEL));
        s.card(x - 32.0, y - 32.0, 64.0, 64.0, if gone { MUTED } else { BLUE }, if gone { 0.6 } else { 1.4 });
        s.mono(x, y - 10.0, 40.0, &(i + 1).to_string(), 20.0, dim(INK, if gone { 0.4 } else { 1.0 }));
        switch(s, x - 17.0, y + 16.0, !gone);
    }
    s.fill(490.0, 40.0, 120.0, 180.0, 10.0, white(0.05));
    s.fill(490.0, 220.0 - 180.0 * p, 120.0, 180.0 * p, 10.0, dim(if p > 0.5 { TEAL } else { PINK }, 0.8));
    s.mono(550.0, 130.0, 110.0, &pct(p), 28.0, c(INK));
    s.txt(550.0, 246.0, 170.0, &tr("right answer"), 14.5, c(MUTED));
}

/// How much each of eight blocks is missed, and how good the answers are without some of them
/// (example numbers).
const MISSED: [f32; 8] = [0.62, 0.22, 0.07, 0.05, 0.03, 0.08, 0.2, 0.58];
fn left_of(off: usize) -> f32 {
    // Several missing at once hurt more than each alone.
    let lost: f32 = (0..8).filter(|i| off >> i & 1 == 1).map(|i| MISSED[i]).sum();
    (0.96 * (1.0 - lost * (1.0 + 0.12 * off.count_ones().saturating_sub(1) as f32))).max(0.02)
}
fn take_apart(s: &mut Stage) {
    let (x, w, h) = (96.0, 190.0, 24.0);
    let y = |i: usize| 238.0 - i as f32 * 30.0;
    let mut off = 0;
    if s.hands {
        off = bits(s.v[0], 8);
        for i in 0..8 {
            if s.click(x, y(i), w, h, &trf("Block {}", &[&(i + 1)])) {
                off ^= 1 << i;
            }
        }
        s.v[0] = off as f32;
    } else if s.n < 2 {
        let order = if s.n == 0 { [0usize, 7, 0, 7] } else { [2, 3, 4, 3] };
        let step = (s.t / 1.9) as usize;
        if step > 0 {
            off = 1 << order[(step - 1) % 4];
        }
    }
    // The last picture: two neighbours in the middle change places.
    let swap = if s.n == 2 && !s.hands { s.on(1.6, 1.2) } else { 0.0 };
    for i in 0..8 {
        let gone = off >> i & 1 == 1;
        let to = match i { 3 => lerp(y(3), y(4), swap), 4 => lerp(y(4), y(3), swap), _ => y(i) };
        let side = if gone { 118.0 } else if i == 3 { (swap * std::f32::consts::PI).sin() * 46.0 } else { 0.0 };
        s.cell(x + side, to, w, h, &trf("Block {}", &[&(i + 1)]), if gone { PINK } else if swap > 0.0 && (i == 3 || i == 4) { GOLD } else { TEAL }, if gone { 0.45 } else { 1.0 });
    }
    let good = if swap > 0.0 { lerp(0.96, 0.91, swap) } else { left_of(off) };
    s.txt(520.0, 92.0, 200.0, &tr("Right answers"), 15.0, c(INK));
    s.txt(520.0, 134.0, 200.0, &pct(good), 34.0, c(if good > 0.85 { TEAL } else if good > 0.6 { GOLD } else { PINK }));
    s.fill(440.0, 168.0, 160.0, 12.0, 6.0, white(0.14));
    s.fill(440.0, 168.0, 160.0 * good, 12.0, 6.0, c(if good > 0.85 { TEAL } else if good > 0.6 { GOLD } else { PINK }));
    if s.hands {
        s.result = trf("Blocks taken out: {}. Right answers: {}", &[&off.count_ones(), &pct(good)]);
    }
}

/// The new job and the old skills, as a change is turned up (example numbers).
fn turned_up(k: f32) -> (f32, f32) {
    (0.35 + 0.56 * (1.0 - (-3.6 * k).exp()), 0.9 - 0.55 * k * k * k)
}
fn before_after(s: &mut Stage) {
    let k = if s.hands { s.slider(0, 1, &tr("Strength of the change"), &pct(s.v[0]), 0.0, 1.0) } else { match s.n { 0 => 0.45 * s.on(1.0, 1.6), 1 => 0.5 + 0.48 * (s.t * 0.8).sin(), _ => 0.45 } };
    let (old, new) = (turned_up(0.0), turned_up(k));
    for (i, (name, a, b)) in [(tr("the new job"), old.0, new.0), (tr("old skills"), old.1, new.1)].iter().enumerate() {
        let x = 116.0 + i as f32 * 250.0;
        for (j, (v, col)) in [(*a, 0x9aa7b8), (*b, if i == 0 { TEAL } else if *b > 0.8 { GOLD } else { PINK })].iter().enumerate() {
            let (bx, h) = (x + j as f32 * 84.0, 170.0 * v);
            s.fill(bx, 214.0 - h, 62.0, h, 6.0, dim(*col, 0.9));
            s.txt(bx + 31.0, 200.0 - h, 80.0, &pct(*v), 15.0, c(INK));
            s.txt(bx + 31.0, 230.0, 82.0, &if j == 0 { tr("before") } else { tr("after") }, 13.5, white(0.7));
        }
        s.txt(x + 73.0, 260.0, 230.0, name, 16.0, c(INK));
    }
    if s.hands {
        s.result = trf("The new job: {}. Old skills: {}", &[&pct(new.0), &pct(new.1)]);
    }
}

fn change_list(s: &mut Stage) {
    const DONE: [&str; 6] = [mark("block 5 out"), mark("block 2 at half"), mark("block 7 twice"), mark("noise in block 3"), mark("blocks 4 and 5 swapped"), mark("block 1 a bit louder")];
    let n = if s.hands { s.pick(0, 1, &tr("Changes"), &n0(s.v[0]), 6) } else { match s.n { 0 => 1 + (s.t / 1.5) as usize, _ => 4 }.min(6) };
    // The file, which stays as it is.
    s.page(40.0, 60.0, 130.0, 160.0, BLUE, 1.0);
    s.txt(105.0, 242.0, 170.0, &tr("model file"), 15.0, c(BLUE));
    s.txt(105.0, 264.0, 170.0, "4 GB", 14.0, white(0.7));
    // The list.
    s.card(218.0, 34.0, 196.0, 196.0, GOLD, 1.0);
    for (i, d) in DONE.iter().enumerate().take(n) {
        s.txt(316.0, 58.0 + i as f32 * 29.0, 182.0, &tr(d), 14.0, c(INK));
    }
    s.txt(316.0, 250.0, 200.0, &trf("the list: {} KB", &[&n1(0.2 + 0.1 * n as f32)]), 15.0, c(GOLD));
    // Read together, they are the model that runs.
    let e = if s.hands { 1.0 } else { s.on(if s.n == 0 { 2.6 } else { 0.8 }, 1.0) };
    s.arrow((178.0, 140.0), (212.0, 140.0), e, 2.6, white(0.55));
    s.arrow((420.0, 140.0), (466.0, 140.0), e, 2.6, white(0.55));
    for i in 0..6 {
        s.fill(480.0, 196.0 - i as f32 * 25.0, 120.0, 20.0, 5.0, dim(if i < n { GOLD } else { TEAL }, 0.85 * e));
    }
    s.txt(540.0, 242.0, 180.0, &tr("the model that runs"), 15.0, dim(TEAL, e));
    if s.hands {
        s.result = trf("Changes: {}. The model file is still the same.", &[&n]);
    }
}

fn ablation(s: &mut Stage) {
    if s.hands {
        let mut off = bits(s.v[0], 4);
        for i in 0..4 {
            let (x, y) = [(188.0, 140.0), (296.0, 82.0), (296.0, 198.0), (404.0, 140.0)][i];
            if s.click(x - 32.0, y - 32.0, 64.0, 64.0, &trf("Part {}", &[&(i + 1)])) {
                off ^= 1 << i;
            }
        }
        s.v[0] = off as f32;
        machine_run(s, off);
        s.result = trf("Parts switched off: {}. Right answer: {}", &[&off.count_ones(), &pct(without(off))]);
        return;
    }
    let step = ((s.t / 2.2) as usize).min(3);
    let off = match s.n {
        0 => if s.t > 2.0 { 1 } else { 0 },
        1 => [0b1000, 0b1000, 0b0001, 0b0001][step],
        _ => [0b0010, 0b0100, 0b0110, 0b0110][step],
    };
    machine_run(s, off);
}

const PLACES: [&str; 3] = [mark("Paris"), mark("is in"), "→"];
const DEPTH: usize = 6;
/// How far copying (word, layer) brings the first answer back: early on the fact sits at the
/// name, later it has moved to the last word (example numbers).
fn restored(word: usize, layer: usize) -> f32 {
    match word {
        0 => [0.97, 0.95, 0.84, 0.36, 0.09, 0.03][layer],
        1 => [0.02, 0.04, 0.07, 0.06, 0.04, 0.02][layer],
        _ => [0.02, 0.03, 0.12, 0.58, 0.91, 0.97][layer],
    }
}
/// One run as a grid of dots, words along, layers up; its question and answer.
fn run(s: &mut Stage, x: f32, words: [&'static str; 3], col: u32, answer: &'static str, a: f32) {
    for q in 0..3 {
        let cx = x + if s.ui.state.rtl { 2 - q } else { q } as f32 * 76.0;
        for l in 0..DEPTH {
            s.dot(cx, 206.0 - l as f32 * 28.0, 9.0, dim(col, 0.65 * a));
            if l > 0 {
                s.line((cx, 206.0 - l as f32 * 28.0 + 10.0), (cx, 206.0 - (l - 1) as f32 * 28.0 - 10.0), 1.4, dim(col, 0.4 * a));
            }
        }
        s.txt(cx, 238.0, 72.0, &if q == 2 { "…".to_string() } else { tr(words[q]) }, 15.0, dim(INK, a));
    }
    s.chip(x + 76.0, 28.0, 150.0, &tr(answer), if answer == "France" { TEAL } else { col }, a);
}

fn patching(s: &mut Stage) {
    if s.hands {
        let w = s.pick(0, 2, &tr("Word"), &n0(s.v[0].clamp(0.0, 2.0) + 1.0), 2);
        let l = s.pick(1, 2, &tr("Layer"), &n0(s.v[1].clamp(0.0, 5.0) + 1.0), DEPTH - 1);
        for q in 0..3 {
            let k = if s.ui.state.rtl { 2 - q } else { q };
            let x = 60.0 + k as f32 * 100.0;
            for j in 0..DEPTH {
                let y = 196.0 - j as f32 * 34.0;
                let v = restored(q, j);
                s.fill(x, y, 94.0, 30.0, 5.0, c(TEAL).mix(c(PANEL), 1.0 - (0.07 + 0.88 * v)));
                if q == w && j == l {
                    s.frame(x - 2.0, y - 2.0, 98.0, 34.0, 6.0, c(GOLD));
                    s.frame(x - 3.5, y - 3.5, 101.0, 37.0, 7.0, c(GOLD));
                }
            }
            s.txt(x + 47.0, 246.0, 94.0, &if q == 2 { "…".to_string() } else { tr(PLACES[q]) }, 15.0, c(INK));
        }
        for j in 0..DEPTH {
            s.mono(38.0, 211.0 - j as f32 * 34.0, 30.0, &(j + 1).to_string(), 13.0, c(MUTED));
        }
        let v = restored(w, l);
        for (i, (word, p, col)) in [(mark("France"), v, TEAL), (mark("Italy"), 1.0 - v, PINK)].iter().enumerate() {
            let y = 62.0 + i as f32 * 86.0;
            s.txt(500.0, y, 200.0, &tr(word), 16.0, c(*col));
            s.fill(400.0, y + 16.0, 210.0, 30.0, 7.0, white(0.05));
            s.fill(400.0, y + 16.0, 210.0 * p + 1.0, 30.0, 7.0, dim(*col, 0.8));
            s.mono(505.0, y + 31.0, 80.0, &pct(*p), 16.0, c(INK));
        }
        s.result = trf("Word {}, layer {}: “{}” gets {}", &[&(w + 1), &(l + 1), &tr("France"), &pct(v)]);
        return;
    }
    run(s, 70.0, [mark("Paris"), mark("is in"), ""], TEAL, mark("France"), s.on(0.2, 0.6));
    let back = s.n == 2 && s.t > 2.6;
    run(s, 418.0, [mark("Rome"), mark("is in"), ""], PINK, if back { mark("France") } else { mark("Italy") }, s.on(if s.n == 0 { 1.4 } else { 0.2 }, 0.6));
    if s.n > 0 {
        let (from, to) = (if s.ui.state.rtl { 222.0 } else { 70.0 }, if s.ui.state.rtl { 570.0 } else { 418.0 });
        let y = 206.0 - 28.0;
        let k = if s.n == 1 { out(s.turn(3.0) * 1.6) } else { 1.0 };
        s.ring(from, y, 14.0, 2.4, c(GOLD));
        s.ring(to, y, 14.0, 2.4, c(GOLD));
        s.curve((from + 10.0, y + 12.0), (to - 8.0, y + 14.0), 0.0, k, 2.6, c(GOLD));
        s.dot(to, y, 9.0, dim(TEAL, if k > 0.9 { 1.0 } else { 0.0 }));
        if s.n == 2 {
            // The fact climbs, crosses to the last word and comes out on top.
            let last = if s.ui.state.rtl { 418.0 } else { 570.0 };
            let way = [(to, y), (to, 206.0 - 2.0 * 28.0), (last, 206.0 - 3.0 * 28.0), (last, 206.0 - 5.0 * 28.0), (494.0, 46.0)];
            s.grow(&way, s.on(0.8, 1.8), 4.0, c(TEAL));
        }
    }
}

const FEATURES: [&str; 3] = [mark("animals"), mark("something soft"), mark("the end of a sentence")];
const IDEAS: usize = 24;
/// 24 directions among 8 neurons.
fn directions() -> Vec<[f32; 8]> {
    (0..IDEAS as u32).map(|i| {
        let mut v: [f32; 8] = std::array::from_fn(|j| hash01(i * 8 + j as u32 + 1, 151) - 0.5);
        let n = dot(&v, &v).sqrt();
        v.iter_mut().for_each(|q| *q /= n);
        v
    }).collect()
}
/// What the eight neurons show when ideas 13, 0 and 21 are present, with a little noise.
fn activity() -> [f32; 8] {
    let d = directions();
    std::array::from_fn(|j| d[13][j] + 0.75 * d[0][j] + 0.55 * d[21][j] + (hash01(j as u32, 9) - 0.5) * 0.12)
}
/// Rebuilds the activity from `k` directions, the best first (matching pursuit, all strengths
/// refitted each time): the entries and the share explained.
fn rebuild(k: usize) -> ([f32; IDEAS], f32) {
    let (d, x) = (directions(), activity());
    let mut on: Vec<usize> = Vec::new();
    let mut out = [0.0f32; IDEAS];
    let mut rest = x;
    for _ in 0..k {
        let Some(best) = (0..IDEAS).filter(|i| !on.contains(i)).max_by(|a, b| dot(&d[*a], &rest).abs().total_cmp(&dot(&d[*b], &rest).abs())) else { break };
        on.push(best);
        let m = on.iter().map(|a| on.iter().map(|b| dot(&d[*a], &d[*b]) as f64 + if a == b { 1e-6 } else { 0.0 }).chain([dot(&d[*a], &x) as f64]).collect()).collect();
        let w = solve(m);
        out = [0.0; IDEAS];
        rest = x;
        for (i, v) in on.iter().zip(&w) {
            out[*i] = *v as f32;
            for j in 0..8 {
                rest[j] -= *v as f32 * d[*i][j];
            }
        }
    }
    (out, (1.0 - dot(&rest, &rest) / dot(&x, &x)).clamp(0.0, 1.0))
}
/// Numbers as bars around a middle line.
fn swings(s: &mut Stage, x: f32, y: f32, w: f32, h: f32, v: &[f32], col: impl Fn(usize) -> u32, a: f32) {
    let step = w / v.len() as f32;
    s.line((x, y), (x + w, y), 1.2, white(0.25));
    for (i, q) in v.iter().enumerate() {
        let l = (q.abs()).min(1.1) * h / 1.1 * a;
        s.fill(x + step * (i as f32 + 0.14), if *q < 0.0 { y } else { y - l }, step * 0.72, l.max(1.0), 2.5, dim(col(i), 0.9));
    }
}

fn sae(s: &mut Stage) {
    if s.n == 0 && !s.hands {
        // Six ideas share four neurons.
        let u = (s.t / 2.0) as usize % 6;
        for i in 0..6 {
            let yi = 40.0 + i as f32 * 44.0;
            for j in 0..4 {
                let yn = 62.0 + j as f32 * 59.0;
                let w = hash01(i as u32 + 2, j as u32 + 41);
                let on = i == u;
                s.line((190.0, yi), (440.0, yn), 0.8 + 3.4 * w, if on { dim(HUES[i], 0.2 + 0.7 * w) } else { white(0.06) });
            }
        }
        for i in 0..6 {
            s.dot(180.0, 40.0 + i as f32 * 44.0, if i == u { 15.0 } else { 11.0 }, dim(HUES[i], if i == u { 1.0 } else { 0.45 }));
        }
        for j in 0..4 {
            let w = hash01(u as u32 + 2, j as u32 + 41);
            let y = 62.0 + j as f32 * 59.0;
            s.dot(452.0, y, 20.0, c(PANEL));
            s.dot(452.0, y, 20.0, dim(HUES[u], w));
            s.ring(452.0, y, 20.0, 2.0, c(INK));
        }
        s.txt(80.0, 150.0, 130.0, &tr("ideas"), 16.0, c(MUTED));
        s.txt(556.0, 150.0, 130.0, &tr("neurons"), 16.0, c(MUTED));
        return;
    }
    let k = if s.hands { 1 + s.pick(0, 1, &tr("Entries on"), &n0(s.v[0].clamp(0.0, 7.0) + 1.0), 7) } else { 3 };
    let (list, share) = rebuild(k);
    if s.n == 2 && !s.hands {
        for (i, w) in FEATURES.iter().enumerate() {
            let idx = [0usize, 13, 21][i];
            let a = s.on(0.4 + 0.9 * i as f32, 0.6);
            let y = 44.0 + i as f32 * 78.0;
            s.mono(64.0, y + 24.0, 70.0, &idx.to_string(), 18.0, dim(MUTED, a));
            s.fill(110.0, y, 230.0, 48.0, 8.0, white(0.05));
            s.fill(110.0, y, 230.0 * (list[idx].abs() / 1.1).min(1.0) * a + 1.0, 48.0, 8.0, dim(HUES[i], 0.85));
            s.chip(490.0, y + 24.0, 230.0, &tr(w), HUES[i], s.on(1.0 + 0.9 * i as f32, 0.5));
            s.txt(618.0, y + 24.0, 22.0, "?", 18.0, dim(GOLD, s.on(3.4, 0.6)));
        }
        return;
    }
    let x = activity();
    swings(s, 40.0, 126.0, 150.0, 84.0, &x, |_| BLUE, s.on(0.2, 0.8));
    s.txt(115.0, 246.0, 180.0, &trf("{} neurons, all on", &[&8]), 14.0, c(BLUE));
    let a = s.on(1.0, 0.7);
    s.arrow((204.0, 126.0), (236.0, 126.0), a, 2.6, white(0.6));
    let hue = |i: usize| if [0, 13, 21].contains(&i) { GOLD } else { PINK };
    swings(s, 250.0, 126.0, 366.0, 84.0, &list, hue, a);
    s.txt(433.0, 246.0, 340.0, &trf("{} entries, {} on", &[&IDEAS, &k]), 14.0, c(GOLD));
    s.txt(320.0, 276.0, 540.0, &trf("explained: {}", &[&pct(share)]), 15.5, dim(INK, s.on(1.8, 0.5)));
    s.result = trf("{} entries on explain {} of the activity", &[&k, &pct(share)]);
}

const MOOD: [(&str, f32, f32); 4] = [(mark("awful"), 0.2, -1.0), (mark("tiring"), 1.4, -0.2), (mark("fine"), 1.2, 0.4), (mark("wonderful"), 0.3, 1.0)];
fn moods(push: f32) -> Vec<f32> {
    let z: Vec<f32> = MOOD.iter().map(|m| m.1 + push * m.2).collect();
    softmax(&z, 1.0)
}

fn steering(s: &mut Stage) {
    if s.n == 0 && !s.hands {
        for i in 0..28u32 {
            let glad = i % 2 == 0;
            let (cx, cy) = if glad { (450.0, 92.0) } else { (190.0, 196.0) };
            let (x, y) = (cx + (hash01(i, 14) - 0.5) * 170.0, cy + (hash01(i, 15) - 0.5) * 110.0);
            s.dot(x, y, 7.0, dim(if glad { GOLD } else { BLUE }, 0.8 * s.on(0.04 * i as f32, 0.4)));
        }
        s.arrow((190.0, 196.0), (450.0, 92.0), s.on(1.4, 1.2), 5.0, c(ORANGE));
        s.txt(190.0, 274.0, 220.0, &tr("sad words"), 15.5, c(BLUE));
        s.txt(450.0, 20.0, 220.0, &tr("happy words"), 15.5, c(GOLD));
        return;
    }
    let push = if s.hands { s.slider(0, 1, &tr("Strength of the push"), &n1(s.v[0]), -4.0, 12.0) } else if s.n == 1 { lerp(0.0, 2.5, s.on(1.2, 2.0)) } else { lerp(2.5, 11.0, s.on(0.8, 3.0)) };
    let p = moods(push);
    let top = (0..4).max_by(|a, b| p[*a].total_cmp(&p[*b])).unwrap_or(0);
    // Pushed far outside what it knows, the model can only repeat itself.
    let broken = push > 7.0;
    s.card(30.0, 20.0, 580.0, 56.0, if broken { PINK } else { TEAL }, 1.0);
    let word = tr(MOOD[top].0);
    let text = if broken { format!("{word} {word} {word} {word}") } else { trf("The day was {}.", &[&word]) };
    s.txt(320.0, 48.0, 550.0, &text, 19.0, c(INK));
    // The hidden numbers on the line from sad to happy.
    let at = |v: f32| 60.0 + (v + 4.0) / 16.0 * 520.0;
    s.fill(60.0, 107.0, 520.0, 6.0, 3.0, white(0.12));
    s.fill(at(-4.0), 107.0, at(4.0) - at(-4.0), 6.0, 3.0, dim(TEAL, 0.45));
    s.arrow((at(0.0), 110.0), (at(push), 110.0), if push.abs() > 0.2 { 1.0 } else { 0.0 }, 4.0, c(ORANGE));
    s.dot(at(0.0), 110.0, 6.0, c(INK));
    s.dot(at(push), 110.0, 9.0, c(ORANGE));
    s.txt(at(0.0), 134.0, 240.0, &tr("where it knows its way"), 13.0, c(TEAL));
    for (i, (w, _, _)) in MOOD.iter().enumerate() {
        let y = 156.0 + i as f32 * 33.0;
        s.txt(110.0, y + 12.0, 150.0, &tr(w), 15.0, c(INK));
        s.fill(200.0, y, 320.0, 25.0, 6.0, white(0.05));
        s.fill(200.0, y, 320.0 * p[i] + 1.0, 25.0, 6.0, dim(HUES[[2, 0, 1, 4][i]], 0.85));
        s.mono(568.0, y + 12.0, 70.0, &pct(p[i]), 15.0, c(INK));
    }
    s.result = if broken { trf("Too strong: “{}” is all it can say", &[&word]) } else { trf("“{}”: {}", &[&word, &pct(p[top])]) };
}

#[cfg(test)]
mod checks {
    use super::*;

    #[test]
    fn the_sums_behind_the_pictures() {
        // Cut-off in the middle: as many missed as lost.
        let (hit, lost) = rates(0.5);
        assert!((hit + lost - 1.0).abs() < 1e-3 && hit > 0.8);
        // The same questions show the lead sooner than different ones.
        for n in [20.0, 200.0, 2000.0] {
            let (a, b) = lead_range(n);
            assert!(a < b);
        }
        // Children of one parent mix well, the same models shuffled do not.
        let (a, b) = (child(0), child(1));
        let off = |m: &Tiny| (0..=50).map(|i| i as f32 / 50.0).map(|u| (draw_tiny(m, u) - (draw_tiny(&a, u) + draw_tiny(&b, u)) / 2.0).abs()).sum::<f32>() / 51.0;
        assert!((0..=50).all(|i| (draw_tiny(&b, i as f32 / 50.0) - draw_tiny(&shuffled(&b), i as f32 / 50.0)).abs() < 1e-4));
        assert!(off(&mixed(&a, &b, 0.5)) < 0.01, "{}", off(&mixed(&a, &b, 0.5)));
        assert!(off(&mixed(&a, &shuffled(&b), 0.5)) > 0.1, "{}", off(&mixed(&a, &shuffled(&b), 0.5)));
        // Training on the new job alone loses the old one; mixing keeps more of it.
        let end = |m: f32| *tune(30, m).last().unwrap();
        assert!(skill(&OLD, end(0.0)) < 0.35 && skill(&NEW, end(0.0)) > 0.9);
        assert!(skill(&OLD, end(0.4)) > skill(&OLD, end(0.0)) + 0.15);
        // The three ideas that are present are the first three found.
        let (l, share) = rebuild(3);
        assert!([0, 13, 21].iter().all(|i| l[*i] > 0.2) && share > 0.95, "{share} {l:?}");
        assert!((1..8).all(|k| rebuild(k + 1).1 >= rebuild(k).1 - 1e-4));
        // A line sorts better where the groups are apart.
        assert!(probe(4).2 > 0.8 && probe(0).2 < 0.7, "{} {}", probe(0).2, probe(4).2);
        // Parts 2 and 3 stand in for each other.
        assert!(without(0b0010) > 0.8 && without(0b0100) > 0.8 && without(0b0110) < 0.4 && without(1) < 0.55);
        assert_eq!(without(0b1000), without(0));
        assert_eq!(lens(11).iter().copied().fold(0.0, f32::max), lens(11)[3]);
    }
}
