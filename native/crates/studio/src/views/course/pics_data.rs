//! Preparing data, and the classic models that do the most work in practice. Lessons and their pictures side by side.

use super::calc;
use super::lessons::{l, Lesson};
use super::stage::*;
use crate::lang::{mark, tr, trf};
use crate::util::thousands;

/// What the Algorithms view shows for a lesson that ends there.
pub const RUNS: &[(&str, &str)] = &[
    ("features", "decision-tree"),
    ("logistic", "logistic-regression"),
    ("naive-bayes", "naive-bayes"),
    ("margin", "svm-smo"),
    ("forest", "random-forest"),
    ("boosting", "gradient-boosting"),
    ("pca", "pca"),
];

pub const LESSONS: &[Lesson] = &[
    // ---- 15 prepare your data ----
    l("look-first", 15, mark("Look before you train"),
        &[mark("Before any training, look at the data. How many rows are there? Is a cell empty, or strange?"), mark("Find the lowest and the highest value of every column. An age of 999 is a typing mistake."), mark("Then draw it. These four tables have the same mean and the same spread. Only a picture shows how different they are.")],
        look_first, mark("Choose a table. The numbers stay the same, the picture does not."), [0.0, 0.0, 0.0, 0.0],
        mark("Two columns have the same mean and the same spread. Are they alike?"),
        [(mark("Yes, the numbers say so"), mark("Four very different tables gave the same numbers here.")), (mark("Yes, if they are long enough"), mark("More rows do not make two shapes equal.")), (mark("Not always, so draw them"), mark("Right. A picture shows what the two numbers hide."))], 2, "Datasets", false),
    l("missing", 15, mark("Empty cells"),
        &[mark("Real tables have holes. Someone skipped a question, or a sensor was off."), mark("You can drop the rows with holes, or fill each hole with the value in the middle."), mark("Every repair changes the data a little. An extra column with a 1 remembers where the holes were.")],
        missing, mark("Choose a repair. Watch the mean and the spread."), [0.0, 0.0, 0.0, 0.0],
        mark("Many ages are missing and you write 0 for them. What happens?"),
        [(mark("The model sees many babies"), mark("Yes. Zero is a real age, so it tells a wrong story.")), (mark("Nothing, zero means empty"), mark("You know that. The model reads it as an age.")), (mark("The mean gets higher"), mark("Zeros pull the mean down."))], 0, "Data prep", false),
    l("outliers", 15, mark("One wild number"),
        &[mark("Nine people earn about the same. Then somebody very rich walks in."), mark("The mean runs after the one wild number. The median, the value in the middle, hardly moves."), mark("Is it a mistake or the truth? Repair a mistake. Keep the truth, it may be the row that matters most.")],
        outliers, mark("Drag the orange point. Which marker follows it?"), [520.0, 150.0, 0.0, 0.0],
        mark("You want to say what people in a street usually earn. One is a billionaire. What do you use?"),
        [(mark("The mean"), mark("One person would lift it far above everyone else.")), (mark("The median"), mark("Yes. It asks for the person in the middle.")), (mark("The highest value"), mark("That describes one person only."))], 1, "Datasets", false),
    l("scaling", 15, mark("The same ruler"),
        &[mark("Here ages run from 23 to 66, and incomes from 1,500 to 5,100. In a distance, income drowns age."), mark("So put both on the same ruler: take away the mean, then divide by the spread."), mark("Now both columns count the same, and the nearest neighbour is really the most similar person.")],
        scaling, mark("Move from raw numbers to the same ruler. The nearest person changes."), [0.0, 0.0, 0.0, 0.0],
        mark("Why put columns on the same ruler?"),
        [(mark("So the file gets smaller"), mark("The size stays the same.")), (mark("So large units do not win just by being large"), mark("Yes. Metres or millimetres should not change the answer.")), (mark("So all rows become equal"), mark("The rows still differ, only the units are gone."))], 1, "Data prep", false),
    l("categories", 15, mark("Words into columns"),
        &[mark("A model multiplies and adds. But this column holds words, and nobody can multiply red."), mark("Writing 1, 2, 3 invents an order: as if blue were twice as far from red as green is."), mark("So each word gets its own column. One cell in the row is 1, the others are 0. This is called one-hot.")],
        categories, mark("Choose a colour and see its row."), [1.0, 0.0, 0.0, 0.0],
        mark("A column holds four cities. How many one-hot columns does it become?"),
        [(mark("One"), mark("Then the cities would need an order.")), (mark("Two"), mark("Each city needs its own place for the 1.")), (mark("Four"), mark("Right, one for each city."))], 2, "Data prep", false),
    l("features", 15, mark("Better questions"),
        &[mark("A shop is full on some days. The date alone does not say why."), mark("Sort the same days by weekday, and the pattern is clear: the weekend."), mark("Or multiply width by height and get the area. One good new column can help more than a bigger model.")],
        features, mark("Choose a column. How well can one cut split the two kinds?"), [0.0, 0.0, 0.0, 0.0],
        mark("You guess how long a taxi ride takes at each time of the day. Which column helps most?"),
        [(mark("The hour of the day"), mark("Yes. It shows the model when the streets are full.")), (mark("The row number"), mark("It says nothing about the ride.")), (mark("The driver's name"), mark("That says little about the traffic."))], 0, "Algorithms", false),
    l("leakage", 15, mark("The answer in disguise"),
        &[mark("You want to find out who is ill. One column says who gets the medicine."), mark("But the medicine comes after the illness was found. The column already knows the answer, so the test looks perfect."), mark("For a new patient that column is still empty, and the model finds nobody. Ask of every column: will I know this in time?")],
        leakage, mark("Give the model the medicine column, or take it away."), [1.0, 0.0, 0.0, 0.0],
        mark("Your first model is right 100% of the time. What do you do?"),
        [(mark("Celebrate and release it"), mark("Perfect is rare. Look closer first.")), (mark("Make the model bigger"), mark("It is already perfect on the test, so size is not the problem.")), (mark("Search for a column that gives the answer away"), mark("Yes. A perfect score is most often a leak."))], 2, "Data prep", false),
    l("imbalance", 15, mark("One in a hundred"),
        &[mark("One payment in a hundred is a fraud. A model that always says fine is right 99 times, and useless."), mark("Help it notice: give the rare case more weight, or show it more often."), mark("And count what matters: how many of the rare cases were found?")],
        imbalance, mark("Change how rare the case is, and how much it weighs."), [1.0, 1.0, 0.0, 0.0],
        mark("What does more weight for the rare case do?"),
        [(mark("A miss costs more, so more are found"), mark("Yes. The price is a few more false alarms.")), (mark("It makes the case less rare"), mark("The world stays as it is. Only the training changes.")), (mark("It always raises the accuracy"), mark("Accuracy often falls a little, and that is fine."))], 0, "Eval", true),
    // ---- 16 stronger classic models ----
    l("logistic", 16, mark("A chance, not a yes"),
        &[mark("Who passes the exam? A straight line soon promises more than 100%, and less than nothing."), mark("So bend it into an S. Now the answer always stays between 0 and 1, and we read it as a chance."), mark("Where yes begins is your choice. This is the cut-off. Lower it when a missed case is worse than a false alarm.")],
        logistic, mark("Shape the S until it fits the points."), [0.5, 3.0, 0.0, 0.0],
        mark("The model says 0.8. What does it mean?"),
        [(mark("Of ten such cases, about eight are a yes"), mark("Yes, if the chances are honest.")), (mark("The answer is surely yes"), mark("Two of ten such cases still turn out as no.")), (mark("The model is 80% finished"), mark("It speaks about this case, not about itself."))], 0, "Algorithms", false),
    l("naive-bayes", 16, mark("Count the clues"),
        &[mark("Is this mail spam? First count how often each word was seen in spam and in normal mail."), mark("Every word is a clue. Bonus is 8 times more common in spam, so it multiplies the odds by 8."), mark("It treats the words as if they had nothing to do with each other. That is naive, but it often works well.")],
        bayes, mark("Click the words to put them in the mail."), [1.0, 0.0, 0.0, 0.0],
        mark("A word is just as common in spam as in normal mail. What does it do to the odds?"),
        [(mark("It doubles them"), mark("Only a word twice as common in spam does that.")), (mark("Nothing"), mark("Right. It multiplies them by 1.")), (mark("It sets them to zero"), mark("Only a word never seen in spam would do that."))], 1, "Algorithms", false),
    l("margin", 16, mark("The widest street"),
        &[mark("Many lines can split these two groups. Which one should you trust?"), mark("The one in the middle of the widest street. A new point a little to the side is still on the right side."), mark("Only the points at the edge hold the street. They are called support vectors. The others could move, and nothing would change.")],
        margin, mark("Turn the street and make it as wide as you can."), [20.0, 0.0, 0.0, 0.0],
        mark("A point far from the street moves a little. What happens to the line?"),
        [(mark("It turns towards the point"), mark("Only the points at the edge can move it.")), (mark("The street gets wider"), mark("Its width depends on the closest points.")), (mark("Nothing"), mark("Right. Only the closest points count."))], 2, "Algorithms", false),
    l("forest", 16, mark("Ask many trees"),
        &[mark("One decision tree is easily fooled. A few odd examples, and it draws strange corners."), mark("So grow many trees. Each one learns from its own random draw of the examples."), mark("Then they vote. Single mistakes cancel out, because the trees do not all make the same ones.")],
        forest, mark("Add trees and watch the border become calm."), [0.0, 0.0, 0.0, 0.0],
        mark("Why does each tree get different examples?"),
        [(mark("So they make different mistakes"), mark("Yes. Equal trees would all be wrong together.")), (mark("Because the data is too big"), mark("It works the same way with small data.")), (mark("So one of them is perfect"), mark("None is. The vote is what is good."))], 0, "Algorithms", false),
    l("boosting", 16, mark("Learn from the leftovers"),
        &[mark("Begin with a poor guess: the mean, for everyone. What is missing are the leftovers."), mark("A tiny tree learns only the leftovers. Add half of its answer to the guess, and less is left."), mark("Again and again, each new tree repairs a bit more. On tables few models do better. Stop before it learns by heart.")],
        boosting, mark("Add trees, one by one. How much is left over?"), [0.0, 0.0, 0.0, 0.0],
        mark("What does the third tree learn?"),
        [(mark("The whole task from the beginning"), mark("That is how the trees of a forest work.")), (mark("What the first two still get wrong"), mark("Yes, only the leftovers.")), (mark("Which of the first two is better"), mark("Nobody votes here. The answers are added up."))], 1, "Algorithms", false),
    l("pca", 16, mark("Fewer columns"),
        &[mark("Height and arm length tell almost the same story. Do we need both columns?"), mark("Turn a new axis until it runs along the longest side of the cloud. It keeps most of the spread."), mark("Now use only the place along this axis. One column instead of two, and little is lost. This is PCA.")],
        pca, mark("Turn the axis. How much of the spread can it keep?"), [100.0, 0.0, 0.0, 0.0],
        mark("When can PCA drop many columns and lose little?"),
        [(mark("When the columns are all independent"), mark("Then every column tells something new.")), (mark("When many columns say nearly the same"), mark("Yes. A few new axes hold it all.")), (mark("When there are few rows"), mark("It depends on how the columns move together."))], 1, "Algorithms", false),
    l("cross-validation", 16, mark("Everyone sits the exam"),
        &[mark("One small test pile can be lucky. Another draw, and the score looks quite different."), mark("So cut the data into five parts. Each part is the test once, while the other four teach."), mark("This gives five scores. Their mean is the result, and their spread says how far you can trust it.")],
        folds, mark("Choose which part is the test. The line learns from the rest."), [0.0, 0.0, 0.0, 0.0],
        mark("With five parts, how often is each example used for testing?"),
        [(mark("Five times"), mark("Four times it teaches, and only once it tests.")), (mark("Never"), mark("Every example gets its turn.")), (mark("Once"), mark("Right. Everyone sits the exam exactly once."))], 2, "Data prep", false),
    l("tuning", 16, mark("Turning the knobs"),
        &[mark("Training finds the parameters. A few settings you choose yourself, such as the depth of a tree. These are hyperparameters."), mark("Try several values and score each one on the validation pile. Too little is bad, and too much is bad as well."), mark("With two settings, random tries often beat a neat grid: every try tests a new value. Open the test pile once, at the end.")],
        tuning, mark("Choose the depth of the tree. Which one is best on new points?"), [0.0, 0.0, 0.0, 0.0],
        mark("Which of these is a hyperparameter?"),
        [(mark("A weight inside the network"), mark("Training finds that by itself.")), (mark("How deep the tree may grow"), mark("Yes. You choose it before training.")), (mark("The price of a flat"), mark("That is a value in the data."))], 1, "Training runs", false),
];

// ---- helpers ----

/// A number in thousands with commas; whole and never negative.
fn th(v: f32) -> String {
    thousands(v.max(0.0).round() as u64)
}
fn median(v: &[f32]) -> f32 {
    let mut q = v.to_vec();
    q.sort_by(f32::total_cmp);
    let n = q.len();
    if n % 2 == 1 { q[n / 2] } else { (q[n / 2 - 1] + q[n / 2]) / 2.0 }
}
/// A bar from the left with its rail.
fn meter(s: &mut Stage, x: f32, y: f32, w: f32, h: f32, v: f32, col: u32, a: f32) {
    s.fill(x, y, w, h, h * 0.3, white(0.06 * a));
    s.fill(x, y, (w * v.clamp(0.0, 1.0)).max(2.0), h, h * 0.3, dim(col, 0.9 * a));
}
/// The still hand value a "try it" picture and its scenes share: the slider, or `told`.
fn seconds_step(s: &Stage, start: f32, each: f32, top: usize) -> usize {
    (((s.t - start) / each).max(0.0) as usize).min(top)
}

// ---- 15 prepare your data ----

/// Anscombe's four tables (1973): same mean, same spread, same best line.
const FOUR_X: [[f32; 11]; 2] = [[10.0, 8.0, 13.0, 9.0, 11.0, 14.0, 6.0, 4.0, 12.0, 7.0, 5.0], [8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 19.0, 8.0, 8.0, 8.0]];
const FOUR_Y: [[f32; 11]; 4] = [
    [8.04, 6.95, 7.58, 8.81, 8.33, 9.96, 7.24, 4.26, 10.84, 4.82, 5.68],
    [9.14, 8.14, 8.74, 8.77, 9.26, 8.10, 6.13, 3.10, 9.13, 7.26, 4.74],
    [7.46, 6.77, 12.74, 7.11, 7.81, 8.84, 6.08, 5.39, 8.15, 6.42, 5.73],
    [6.58, 5.76, 7.71, 8.84, 8.47, 7.04, 5.25, 12.50, 5.56, 7.91, 6.89],
];
const FOUR_SHAPE: [&str; 4] = [mark("a loose cloud"), mark("a curve"), mark("a line and one odd point"), mark("one point holds the line")];

fn four(s: &mut Stage, set: usize, x: f32, y: f32, w: f32, h: f32, rad: f32, a: f32) {
    s.axes(x, y, w, h);
    let xs = &FOUR_X[usize::from(set == 3)];
    let at = |u: f32, v: f32| (x + (u - 3.0) / 17.0 * w, y + h - (v - 2.0) / 12.0 * h);
    s.line(at(3.4, 3.0 + 1.7), at(19.6, 3.0 + 9.8), 1.8, dim(GOLD, 0.6 * a));
    for i in 0..11 {
        let k = (a * 1.6 - 0.05 * i as f32).clamp(0.0, 1.0);
        let q = at(xs[i], FOUR_Y[set][i]);
        s.dot(q.0, q.1, rad * k.max(0.01), dim(HUES[set], k));
    }
}

fn look_first(s: &mut Stage) {
    if s.hands {
        let set = s.v[0].round().clamp(0.0, 3.0) as usize;
        let set = s.pick(0, 1, &tr("Table"), &(set + 1).to_string(), 3);
        four(s, set, 60.0, 22.0, 340.0, 236.0, 6.5, 1.0);
        let (m, sd) = calc::mean_sd(&FOUR_Y[set]);
        for (i, (w, v)) in [(mark("mean"), m), (mark("spread"), sd)].iter().enumerate() {
            let y = 62.0 + 104.0 * i as f32;
            s.txt(525.0, y, 180.0, &tr(w), 15.0, c(MUTED));
            s.mono(525.0, y + 34.0, 170.0, &n2(*v), 30.0, c(INK));
        }
        s.result = trf("Mean {}, spread {}. The picture: {}", &[&n2(m), &n2(sd), &tr(FOUR_SHAPE[set])]);
        return;
    }
    match s.n {
        0 => {
            let heads = [mark("age"), mark("height"), mark("income")];
            let rows = [["34", "172", "2,400"], ["27", "165", ""], ["999", "181", "3,100"], ["41", "17", "2,900"], ["58", "168", "2,700"], ["33", "176", "3,300"]];
            let odd = [(1, 2), (2, 0), (3, 1)];
            let (x, y, w, h) = (40.0, 26.0, 118.0, 36.0);
            for (j, t) in heads.iter().enumerate() {
                s.txt(x + (j as f32 + 0.5) * w, y + 10.0, w - 8.0, &tr(t), 15.0, c(TEAL));
            }
            let scan = s.on(0.6, 3.6) * 6.0;
            for (i, r) in rows.iter().enumerate() {
                for j in 0..3 {
                    let (cx, cy) = (x + j as f32 * w, y + 28.0 + i as f32 * (h + 3.0));
                    let bad = odd.contains(&(i, j)) && scan > i as f32 + 0.7;
                    s.fill(cx + 2.0, cy, w - 4.0, h, 6.0, if bad { dim(PINK, 0.22) } else { white(0.055) });
                    s.mono(cx + w / 2.0, cy + h / 2.0, w - 12.0, r[j], 17.0, c(INK));
                    if bad {
                        s.frame(cx + 2.0, cy, w - 4.0, h, 6.0, dim(PINK, 0.5 + 0.5 * s.beat(1.8)));
                    }
                }
            }
            if scan < 5.98 {
                let sy = y + 28.0 + scan * (h + 3.0);
                s.line((x - 8.0, sy), (x + 3.0 * w + 8.0, sy), 2.6, c(GOLD));
            }
            let seen = odd.iter().filter(|o| scan > o.0 as f32 + 0.7);
            let empty = seen.clone().filter(|o| o.1 == 2).count();
            let strange = seen.count() - empty;
            for (i, (w, v, col)) in [(mark("rows"), scan.floor() as usize, TEAL), (mark("empty"), empty, PINK), (mark("strange"), strange, PINK)].iter().enumerate() {
                let yy = 62.0 + 80.0 * i as f32;
                s.mono(470.0, yy, 56.0, &v.to_string(), 32.0, c(*col));
                s.left(506.0, yy, 116.0, &tr(w), 16.0, c(MUTED));
            }
        }
        1 => {
            let ages = [34.0f32, 27.0, 999.0, 41.0, 58.0, 33.0];
            for (row, top) in [(0, 1000.0f32), (1, 100.0)] {
                let a = if row == 0 { 1.0 } else { s.on(3.2, 0.7) };
                let y = 105.0 + 130.0 * row as f32;
                let at = |v: f32| 50.0 + v / top * 540.0;
                s.line((50.0, y), (590.0, y), 1.6, white(0.35 * a));
                for i in 0..=4 {
                    let v = top * i as f32 / 4.0;
                    s.line((at(v), y - 4.0), (at(v), y + 4.0), 1.2, white(0.35 * a));
                    s.mono(at(v), y + 20.0, 70.0, &th(v), 13.0, dim(MUTED, a));
                }
                for (i, v) in ages.iter().enumerate() {
                    let wild = *v > 900.0;
                    if wild && row == 1 {
                        continue;
                    }
                    let k = a * s.on(0.2 + 0.15 * i as f32, 0.4);
                    s.dot(at(*v), y - 11.0, 8.0, dim(if wild { PINK } else { TEAL }, k));
                    if wild {
                        s.ring(at(*v), y - 11.0, 13.0 + 3.0 * s.beat(1.5), 2.0, dim(PINK, k));
                    }
                }
                let hi = if row == 0 { 999.0 } else { 58.0 };
                let k = a * if row == 0 { s.on(1.4, 0.5) } else { 1.0 };
                s.txt(at(27.0).max(125.0) - if row == 1 { 30.0 } else { 0.0 }, y - 42.0, 180.0, &trf("lowest {}", &[&"27"]), 15.0, dim(TEAL, k));
                s.txt(at(hi).min(520.0), y - 42.0, 190.0, &trf("highest {}", &[&n0(hi)]), 15.0, dim(if row == 0 { PINK } else { TEAL }, k));
            }
        }
        _ => {
            for i in 0..4 {
                let a = s.on(0.3 + 0.7 * i as f32, 0.9);
                let (x, y) = (26.0 + (i % 2) as f32 * 306.0, 14.0 + (i / 2) as f32 * 146.0);
                four(s, i, x, y, 180.0, 118.0, 4.6, a);
                let (m, sd) = calc::mean_sd(&FOUR_Y[i]);
                s.txt(x + 240.0, y + 22.0, 92.0, &tr("mean"), 12.5, dim(MUTED, a));
                s.mono(x + 240.0, y + 42.0, 92.0, &n2(m), 17.0, dim(INK, a));
                s.txt(x + 240.0, y + 74.0, 92.0, &tr("spread"), 12.5, dim(MUTED, a));
                s.mono(x + 240.0, y + 94.0, 92.0, &n2(sd), 17.0, dim(INK, a));
            }
        }
    }
}

/// Ages with holes (negative = empty).
const HOLES: [f32; 12] = [22.0, 47.0, -1.0, 31.0, 52.0, 25.0, -1.0, 38.0, 29.0, 43.0, -1.0, 34.0];

fn missing(s: &mut Stage) {
    let known: Vec<f32> = HOLES.iter().copied().filter(|v| *v >= 0.0).collect();
    let mid = median(&known);
    if s.hands {
        let names = [mark("drop the rows"), mark("fill with the middle"), mark("fill with 0")];
        let way = s.v[0].round().clamp(0.0, 2.0) as usize;
        let way = s.pick(0, 1, &tr("Repair"), &tr(names[way]), 2);
        let put = [None, Some(mid), Some(0.0)][way];
        let all: Vec<f32> = HOLES.iter().filter_map(|v| if *v >= 0.0 { Some(*v) } else { put }).collect();
        let (m, sd) = calc::mean_sd(&all);
        let (m0, sd0) = calc::mean_sd(&known);
        let at = |v: f32| 60.0 + v / 60.0 * 520.0;
        s.fill(at(m - sd), 66.0, at(m + sd) - at(m - sd), 128.0, 12.0, dim(GOLD, 0.13));
        s.line((at(0.0) - 14.0, 194.0), (at(60.0), 194.0), 1.6, white(0.35));
        for i in 0..=6 {
            s.mono(at(i as f32 * 10.0), 212.0, 50.0, &(i * 10).to_string(), 13.0, c(MUTED));
        }
        let mut stack = 0;
        for v in HOLES {
            if v >= 0.0 {
                s.dot(at(v), 180.0, 8.5, c(TEAL));
            } else if let Some(p) = put {
                stack += 1;
                s.dot(at(p), 180.0 - if way == 1 { 20.0 * stack as f32 } else { 20.0 * (stack - 1) as f32 }, 8.5, c(GOLD));
            }
        }
        s.line((at(m), 58.0), (at(m), 194.0), 2.6, c(ORANGE));
        s.txt(at(m).clamp(130.0, 500.0), 40.0, 240.0, &trf("mean {}", &[&n1(m)]), 16.0, c(ORANGE));
        s.txt(320.0, 254.0, 560.0, &trf("known ages: mean {}, spread {}", &[&n1(m0), &n1(sd0)]), 14.0, c(MUTED));
        s.result = trf("{} rows, mean {}, spread {}", &[&all.len(), &n1(m), &n1(sd)]);
        return;
    }
    let w = 42.0;
    match s.n {
        0 => {
            for (i, v) in HOLES.iter().enumerate() {
                let x = 40.0 + i as f32 * 47.0;
                let a = s.on(0.06 * i as f32, 0.4);
                if *v >= 0.0 {
                    s.fill(x, 46.0, w, 46.0, 7.0, dim(TEAL, 0.2 * a));
                    s.mono(x + w / 2.0, 69.0, w - 4.0, &n0(*v), 18.0, dim(INK, a));
                } else {
                    s.frame(x, 46.0, w, 46.0, 7.0, dim(PINK, a * (0.45 + 0.55 * s.beat(1.8))));
                    s.mono(x + w / 2.0, 69.0, w - 4.0, "?", 18.0, dim(PINK, a));
                }
            }
            // A sensor's line that stops and comes back.
            let f = |u: f32| 200.0 - 34.0 * (u * 15.0).sin() - 16.0 * (u * 31.0 + 0.6).cos();
            let k = s.on(1.4, 2.6);
            for (from, to) in [(0.0f32, 0.38f32), (0.56, 1.0)] {
                if k > from {
                    let end = to.min(k);
                    let p: Vec<(f32, f32)> = (0..=60).map(|i| lerp(from, end, i as f32 / 60.0)).map(|u| (40.0 + u * 558.0, f(u))).collect();
                    s.poly(&p, 2.8, c(TEAL));
                }
            }
            let g = ((k - 0.38) / 0.18).clamp(0.0, 1.0);
            s.fill(40.0 + 0.38 * 558.0, 142.0, 0.18 * 558.0, 116.0, 8.0, dim(PINK, 0.12 * g));
            s.mono(40.0 + 0.47 * 558.0, 200.0, 60.0, "?", 26.0, dim(PINK, g));
        }
        1 => {
            let names = [mark("with holes"), mark("drop"), mark("fill")];
            for row in 0..3 {
                let y = 34.0 + 88.0 * row as f32;
                let a = s.on([0.0, 0.8, 2.6][row], 0.6);
                s.left(14.0, y + 21.0, 100.0, &tr(names[row]), 15.0, dim([MUTED, PINK, GOLD][row], a));
                let k = s.on([0.0, 1.5, 3.2][row], 1.0);
                let mut slot = 0.0;
                for (i, v) in HOLES.iter().enumerate() {
                    let hole = *v < 0.0;
                    let x = if row == 1 { lerp(i as f32, slot, k) } else { i as f32 } * 42.0 + 124.0;
                    if !hole {
                        slot += 1.0;
                    }
                    let fall = if row == 1 && hole { k } else { 0.0 };
                    let (col, text) = match (hole, row) { (false, _) => (TEAL, n0(*v)), (true, 2) if k > 0.4 => (GOLD, n0(mid)), _ => (PINK, "?".into()) };
                    s.fill(x, y + 26.0 * fall, 38.0, 42.0, 6.0, dim(col, if hole { 0.3 } else { 0.18 } * a * (1.0 - fall)));
                    s.mono(x + 19.0, y + 21.0 + 26.0 * fall, 37.0, &text, 16.0, dim(if hole { col } else { INK }, a * (1.0 - fall)));
                }
            }
        }
        _ => {
            for (i, v) in HOLES.iter().enumerate() {
                let x = 124.0 + i as f32 * 42.0;
                let hole = *v < 0.0;
                let k = s.on(1.0 + 0.16 * i as f32, 0.4);
                s.fill(x, 70.0, 38.0, 46.0, 6.0, dim(if hole { GOLD } else { TEAL }, if hole { 0.3 } else { 0.18 }));
                s.mono(x + 19.0, 93.0, 37.0, &n0(if hole { mid } else { *v }), 16.0, c(if hole { GOLD } else { INK }));
                s.fill(x, 164.0, 38.0, 46.0, 6.0, dim(if hole { GOLD } else { MUTED }, if hole { 0.45 } else { 0.12 } * k));
                s.mono(x + 19.0, 187.0, 37.0, if hole { "1" } else { "0" }, 17.0, dim(if hole { INK } else { MUTED }, k));
                if hole {
                    s.arrow((x + 19.0, 120.0), (x + 19.0, 160.0), k, 1.8, dim(GOLD, 0.8));
                }
            }
            s.left(14.0, 93.0, 100.0, &tr("age"), 15.0, c(TEAL));
            s.left(14.0, 187.0, 100.0, &tr("was empty"), 15.0, dim(GOLD, s.on(0.8, 0.5)));
        }
    }
}

/// What nine people earn a month, in thousands.
const NINE: [f32; 9] = [2.1, 2.3, 2.4, 2.6, 2.7, 2.9, 3.0, 3.2, 3.5];

fn outliers(s: &mut Stage) {
    if s.n == 2 && !s.hands {
        let k = s.on(2.0, 0.9);
        s.card(20.0, 24.0, 290.0, 250.0, PINK, 0.7);
        s.card(330.0, 24.0, 290.0, 250.0, TEAL, 0.7);
        // Heights: one has the point in the wrong place.
        for (i, h) in [1.62f32, 1.78, 1.75, 1.69].iter().enumerate() {
            let wild = i == 2;
            let x = 62.0 + 68.0 * i as f32;
            let size = 13.0 * h * if wild { lerp(3.6, 1.0, k) } else { 1.0 };
            s.person(x, 188.0 - size * 0.7, size, if wild { ORANGE } else { TEAL }, 0.9);
            s.mono(x, 208.0, 66.0, &if wild && k < 0.5 { "17.5 m".to_string() } else { format!("{h:.2} m") }, 13.0, c(if wild { ORANGE } else { MUTED }));
        }
        s.txt(165.0, 248.0, 270.0, &tr("a mistake: repair it"), 16.0, dim(PINK, s.on(1.2, 0.5)));
        // Rain in twelve weeks, one of them a real flood.
        let rain = [0.12, 0.2, 0.08, 0.16, 0.24, 0.1, 0.18, 0.96, 0.22, 0.14, 0.09, 0.17];
        let grown: Vec<f32> = rain.iter().enumerate().map(|(i, v)| v * s.on(0.6 + 0.1 * i as f32, 0.6)).collect();
        s.bars(350.0, 46.0, 250.0, 162.0, &grown, |i| if i == 7 { ORANGE } else { TEAL });
        s.txt(475.0, 248.0, 270.0, &tr("the truth: keep it"), 16.0, dim(TEAL, s.on(3.2, 0.5)));
        return;
    }
    let at = |v: f32| 50.0 + v / 20.0 * 540.0;
    let x = if s.hands {
        s.v[0].clamp(50.0, 590.0)
    } else if s.n == 0 {
        lerp(660.0, at(17.4), s.on(2.2, 1.4))
    } else {
        at(lerp(3.3, 17.4, s.on(1.0, 3.0)))
    };
    let wild = (x - 50.0) / 540.0 * 20.0;
    s.line((50.0, 188.0), (590.0, 188.0), 1.6, white(0.35));
    for i in 0..=5 {
        s.mono(at(i as f32 * 4.0), 206.0, 90.0, &th(i as f32 * 4000.0), 13.0, c(MUTED));
    }
    for (i, v) in NINE.iter().enumerate() {
        let a = s.on(0.12 * i as f32, 0.4);
        if s.n == 0 && !s.hands {
            s.person(at(*v) + (i as f32 - 4.0) * 5.0, 170.0 - (i % 3) as f32 * 38.0, 15.0, TEAL, a);
        } else {
            s.dot(at(*v), 172.0 - (i % 3) as f32 * 20.0, 7.5, dim(TEAL, 0.9));
        }
    }
    if s.n == 0 && !s.hands {
        if x < 636.0 {
            s.person(x, 164.0, 26.0, ORANGE, 1.0);
        }
        return;
    }
    let mut all = NINE.to_vec();
    all.push(wild);
    let (m, md) = (all.iter().sum::<f32>() / 10.0, median(&all));
    s.line((at(m), 84.0), (at(m), 188.0), 2.8, c(GOLD));
    s.line((at(md), 104.0), (at(md), 230.0), 2.8, c(BLUE));
    s.txt(at(m).max(150.0) + 40.0, 66.0, 260.0, &trf("mean {}", &[&th(m * 1000.0)]), 17.0, c(GOLD));
    s.txt(at(md).max(150.0) + 10.0, 246.0, 280.0, &trf("median {}", &[&th(md * 1000.0)]), 17.0, c(BLUE));
    if s.hands {
        s.drag(0, (50.0, 150.0), (590.0, 150.0), ORANGE);
    } else {
        s.dot(x, 150.0, 9.0, c(ORANGE));
    }
    s.result = trf("The point says {}. Mean {}, median {}", &[&th(wild * 1000.0), &th(m * 1000.0), &th(md * 1000.0)]);
}

/// (age, income) of thirteen people; the first is the one we look at.
const PEOPLE: [(f32, f32); 13] = [(28.0, 3000.0), (61.0, 3020.0), (30.0, 3350.0), (45.0, 4200.0), (52.0, 2200.0), (23.0, 2100.0), (35.0, 5100.0), (40.0, 1500.0), (58.0, 4700.0), (66.0, 3600.0), (25.0, 4500.0), (48.0, 3300.0), (33.0, 1800.0)];
/// Means and spreads of age and income.
fn people_scale() -> [(f32, f32); 2] {
    [calc::mean_sd(&PEOPLE.map(|p| p.0)), calc::mean_sd(&PEOPLE.map(|p| p.1))]
}
/// Who is nearest to the first person when each column is divided by its spread to the power `t`.
fn nearest(t: f32) -> usize {
    let [(_, sa), (_, si)] = people_scale();
    let d = |p: &(f32, f32)| ((p.0 - PEOPLE[0].0) / sa.powf(t)).powi(2) + ((p.1 - PEOPLE[0].1) / si.powf(t)).powi(2);
    (1..13).min_by(|a, b| d(&PEOPLE[*a]).total_cmp(&d(&PEOPLE[*b]))).unwrap_or(1)
}

fn scaling(s: &mut Stage) {
    let [(ma, sa), (mi, si)] = people_scale();
    if s.n < 2 && !s.hands {
        let k = if s.n == 1 { [s.on(1.0, 0.1), s.on(1.6, 1.8)] } else { [0.0, 0.0] };
        // One unit is 0.15 points wide in both rows.
        for (row, (name, m, sd, col)) in [(mark("age"), ma, sa, TEAL), (mark("income"), mi, si, BLUE)].iter().enumerate() {
            let y = 92.0 + 118.0 * row as f32;
            let a = s.on(0.3 + 0.8 * row as f32, 0.6);
            s.line((40.0, y + 16.0), (600.0, y + 16.0), 1.4, white(0.3));
            s.left(40.0, y - 40.0, 200.0, &tr(name), 17.0, dim(*col, a));
            if s.n == 0 {
                let v = if row == 0 { ("23", "66") } else { ("1,500", "5,100") };
                s.mono(500.0, y - 40.0, 200.0, &format!("{} – {}", v.0, v.1), 17.0, dim(INK, a));
            } else {
                s.txt(470.0, y - 40.0, 260.0, &trf("mean {}, spread {}", &[&if k[1] > 0.5 { "0".to_string() } else { th(*m) }, &if k[1] > 0.5 { "1".to_string() } else { th(*sd) }]), 15.0, c(if k[1] > 0.5 { GOLD } else { MUTED }));
            }
            for p in PEOPLE {
                let v = if row == 0 { p.0 } else { p.1 } - m;
                s.dot(320.0 + lerp(v * 0.15, v / sd * 95.0, k[1]), y, 8.0, dim(*col, 0.75 * a));
            }
        }
        return;
    }
    let t = if s.hands { s.slider(0, 1, &tr("Same ruler"), &pct(s.v[0]), 0.0, 1.0) } else { s.on(1.0, 2.6) };
    // Drawn so that lengths on the sheet are the distances the model measures.
    let f = (sa / si).powf(1.0 - t);
    let at = |p: (f32, f32)| (228.0 + (p.0 - ma) / sa * 70.0 * f, 152.0 - (p.1 - mi) / si * 62.0 * (1.0 + 0.129 * (1.0 - f)));
    s.frame(78.0, 14.0, 300.0, 256.0, 9.0, white(0.13));
    let best = nearest(t);
    s.line(at(PEOPLE[0]), at(PEOPLE[best]), 3.0, c(GOLD));
    for (i, p) in PEOPLE.iter().enumerate().rev() {
        let q = at(*p);
        s.dot(q.0, q.1, if i == 0 { 9.5 } else { 7.0 }, if i == 0 { c(ORANGE) } else if i == best { c(GOLD) } else { dim(TEAL, 0.8) });
    }
    s.txt(228.0, 286.0, 280.0, &tr("age"), 13.5, c(MUTED));
    s.txt(37.0, 142.0, 76.0, &tr("income"), 13.0, c(MUTED));
    for (row, (name, i, col)) in [(mark("you"), 0, ORANGE), (mark("nearest"), best, GOLD)].iter().enumerate() {
        let y = 22.0 + 124.0 * row as f32;
        s.card(396.0, y, 224.0, 110.0, *col, 0.8);
        s.person(430.0, y + 52.0, 24.0, *col, 1.0);
        s.txt(540.0, y + 20.0, 150.0, &tr(name), 14.0, c(*col));
        s.txt(540.0, y + 50.0, 150.0, &trf("age {}", &[&n0(PEOPLE[*i].0)]), 16.0, c(INK));
        s.txt(540.0, y + 80.0, 150.0, &trf("income {}", &[&th(PEOPLE[*i].1)]), 16.0, c(INK));
    }
    let gap = (PEOPLE[best].0 - PEOPLE[0].0).abs();
    s.result = trf("Nearest: {} years apart, {} more income", &[&n0(gap), &th(PEOPLE[best].1 - PEOPLE[0].1)]);
}

const COLOURS: [(&str, u32); 4] = [(mark("red"), PINK), (mark("green"), TEAL), (mark("blue"), BLUE), (mark("yellow"), GOLD)];

fn categories(s: &mut Stage) {
    if s.hands {
        let i = s.v[0].round().clamp(0.0, 3.0) as usize;
        let i = s.pick(0, 1, &tr("Colour"), &tr(COLOURS[i].0), 3);
        for (r, (w, col)) in COLOURS.iter().enumerate() {
            let y = 52.0 + r as f32 * 52.0;
            let on = r == i;
            s.dot(34.0, y + 21.0, 11.0, dim(*col, if on { 1.0 } else { 0.45 }));
            s.left(54.0, y + 21.0, 84.0, &tr(w), 15.0, c(if on { INK } else { MUTED }));
            s.dot(168.0 + r as f32 * 52.0, 34.0, 8.0, c(*col));
            for j in 0..4 {
                let x = 146.0 + j as f32 * 52.0;
                let hot = r == j;
                s.fill(x, y, 45.0, 42.0, 7.0, dim(if hot { *col } else { MUTED }, if hot { 0.75 } else { 0.12 } * if on { 1.0 } else { 0.45 }));
                s.mono(x + 22.5, y + 21.0, 40.0, if hot { "1" } else { "0" }, 18.0, c(if on { INK } else { MUTED }));
            }
            if on {
                s.frame(141.0, y - 5.0, 211.0, 52.0, 10.0, c(GOLD));
            }
        }
        // Distances to the other words, both ways.
        for (k, name) in [mark("as 1, 2, 3, 4"), mark("as columns")].iter().enumerate() {
            let x = 388.0 + 122.0 * k as f32;
            s.txt(x + 52.0, 34.0, 114.0, &tr(name), 13.0, c(MUTED));
            for (r, (_, col)) in COLOURS.iter().enumerate() {
                let y = 52.0 + r as f32 * 52.0;
                let d = if k == 0 { (r as f32 - i as f32).abs() } else if r == i { 0.0 } else { std::f32::consts::SQRT_2 };
                s.fill(x, y + 10.0, (d / 3.0 * 62.0).max(3.0), 22.0, 5.0, dim(*col, 0.85));
                s.mono(x + 88.0, y + 21.0, 44.0, &if k == 0 { n0(d) } else { n2(d) }, 14.0, c(INK));
            }
        }
        let row: Vec<&str> = (0..4).map(|j| if j == i { "1" } else { "0" }).collect();
        s.result = trf("{} becomes {}", &[&tr(COLOURS[i].0), &row.join(" ")]);
        return;
    }
    match s.n {
        0 => {
            for (i, (w, col)) in COLOURS[..3].iter().enumerate() {
                let y = 60.0 + 84.0 * i as f32;
                let a = s.on(0.3 + 0.7 * i as f32, 0.6);
                s.card(60.0, y - 28.0, 190.0, 56.0, *col, a);
                s.dot(94.0, y, 13.0, dim(*col, a));
                s.txt(172.0, y, 116.0, &tr(w), 18.0, dim(INK, a));
                let b = s.on(1.1 + 0.7 * i as f32, 0.6);
                s.mono(356.0, y, 150.0, "× 0.8  =", 22.0, dim(MUTED, b));
                s.mono(490.0, y, 60.0, "?", 30.0, dim(PINK, b * (0.5 + 0.5 * s.beat(1.8))));
            }
        }
        1 => {
            let at = |i: usize| 130.0 + 190.0 * i as f32;
            s.line((70.0, 170.0), (570.0, 170.0), 1.8, white(0.35));
            for (i, (w, col)) in COLOURS[..3].iter().enumerate() {
                let a = s.on(0.3 + 0.4 * i as f32, 0.5);
                s.dot(at(i), 170.0, 18.0, dim(*col, a));
                s.mono(at(i), 170.0, 30.0, &(i + 1).to_string(), 18.0, dim(BG, a));
                s.txt(at(i), 206.0, 150.0, &tr(w), 16.0, dim(INK, a));
            }
            for (to, h, d) in [(1usize, 34.0, 1.8f32), (2, 84.0, 2.8)] {
                let k = s.on(d, 0.9);
                let p: Vec<(f32, f32)> = (0..=40).map(|i| i as f32 / 40.0).map(|u| (lerp(at(0), at(to), u), 144.0 - h * 4.0 * u * (1.0 - u))).collect();
                s.grow(&p, k, 2.4, dim(PINK, 0.9));
                let (mx, my) = (lerp(at(0), at(to), 0.5), 144.0 - h - 15.0);
                s.mono(mx, my, 40.0, &to.to_string(), 18.0, dim(PINK, (k * 2.0 - 1.0).max(0.0)));
            }
            s.txt(320.0, 262.0, 560.0, &tr("an order that does not exist"), 16.0, dim(PINK, s.on(3.6, 0.5)));
        }
        _ => {
            let words = [0usize, 2, 1, 0];
            for (j, (w, col)) in COLOURS[..3].iter().enumerate() {
                let a = s.on(0.6 + 0.3 * j as f32, 0.5);
                s.txt(366.0 + 96.0 * j as f32, 34.0, 92.0, &tr(w), 15.0, dim(*col, a));
            }
            for (r, k) in words.iter().enumerate() {
                let y = 56.0 + 58.0 * r as f32;
                s.card(50.0, y, 170.0, 48.0, COLOURS[*k].1, 0.9);
                s.dot(78.0, y + 24.0, 10.0, c(COLOURS[*k].1));
                s.txt(150.0, y + 24.0, 108.0, &tr(COLOURS[*k].0), 16.0, c(INK));
                let a = s.on(1.2 + 0.7 * r as f32, 0.6);
                s.arrow((230.0, y + 24.0), (306.0, y + 24.0), a, 2.0, white(0.5));
                for j in 0..3 {
                    let hot = j == *k;
                    let x = 322.0 + 96.0 * j as f32;
                    s.fill(x, y, 88.0, 48.0, 8.0, dim(if hot { COLOURS[j].1 } else { MUTED }, if hot { 0.75 } else { 0.12 } * a));
                    s.mono(x + 44.0, y + 24.0, 60.0, if hot { "1" } else { "0" }, 21.0, dim(if hot { INK } else { MUTED }, a));
                }
            }
        }
    }
}

/// Guests of the shop on day `i`; the week begins on a Monday at `i` = 4.
fn guests(i: usize) -> f32 {
    let end = weekday(i) >= 5;
    (if end { 0.78 } else { 0.3 }) + (hash01(i as u32, 61) - 0.5) * 0.24
}
fn weekday(i: usize) -> usize {
    (i + 3) % 7
}
/// Sheets of (width, height) and whether their area is large.
fn sheets() -> Vec<(f32, f32, bool)> {
    (0..26u32).map(|i| (0.12 + 0.84 * hash01(i, 71), 0.12 + 0.84 * hash01(i, 72))).filter(|p| (p.0 * p.1 - 0.27).abs() > 0.018).map(|p| (p.0, p.1, p.0 * p.1 > 0.27)).collect()
}
/// The best single cut on `v`: (place, how many right).
fn best_cut(v: &[(f32, bool)]) -> (f32, usize) {
    let mut q = v.to_vec();
    q.sort_by(|a, b| a.0.total_cmp(&b.0));
    (1..q.len())
        .map(|i| {
            let cut = (q[i - 1].0 + q[i].0) / 2.0;
            let right = q.iter().filter(|p| (p.0 > cut) == p.1).count();
            (cut, right.max(q.len() - right))
        })
        .max_by_key(|p| p.1)
        .unwrap_or((0.0, 0))
}

fn features(s: &mut Stage) {
    if s.n < 2 && !s.hands {
        let k = if s.n == 1 { s.on(0.8, 1.8) } else { 0.0 };
        s.line((36.0, 232.0), (604.0, 232.0), 1.4, white(0.3));
        for i in 0..28 {
            let d = weekday(i);
            let from = 40.0 + i as f32 * 20.2;
            // Which of the four days of its kind this is.
            let nth = (0..i).filter(|j| weekday(*j) == d).count();
            let to = 42.0 + d as f32 * 81.0 + nth as f32 * 17.0;
            let a = s.on(0.04 * i as f32, 0.5);
            let h = guests(i) * 190.0 * a;
            let col = if d >= 5 && k > 0.5 { ORANGE } else { TEAL };
            s.fill(lerp(from, to, k), 232.0 - h, 15.0, h, 4.0, dim(col, 0.88));
            if s.n == 0 && i % 3 == 0 {
                s.mono(from + 7.5, 250.0, 44.0, &(i + 1).to_string(), 13.0, c(MUTED));
            }
        }
        if s.n == 1 {
            for (d, w) in [mark("Mon"), mark("Tue"), mark("Wed"), mark("Thu"), mark("Fri"), mark("Sat"), mark("Sun")].iter().enumerate() {
                s.txt(74.0 + d as f32 * 81.0, 252.0, 74.0, &tr(w), 15.0, dim(if d >= 5 { ORANGE } else { MUTED }, k));
            }
        } else {
            s.txt(320.0, 276.0, 300.0, &tr("day of the month"), 14.0, c(MUTED));
        }
        return;
    }
    let pts = sheets();
    let names = [mark("width"), mark("height"), mark("width × height")];
    let i = if s.hands {
        let i = s.v[0].round().clamp(0.0, 2.0) as usize;
        s.pick(0, 1, &tr("Column"), &tr(names[i]), 2)
    } else {
        2
    };
    let val = |p: &(f32, f32, bool)| [p.0, p.1, p.0 * p.1][i];
    let list: Vec<(f32, bool)> = pts.iter().map(|p| (val(p), p.2)).collect();
    let (cut, right) = best_cut(&list);
    let (x, y, w) = (80.0, 16.0, 232.0);
    s.axes(x, y, w, w);
    let k = s.on(0.6, 1.2);
    match i {
        0 => s.line((x + cut * w, y), (x + cut * w, y + w), 2.6, c(GOLD)),
        1 => s.line((x, y + w - cut * w), (x + w, y + w - cut * w), 2.6, c(GOLD)),
        _ => {
            let p: Vec<(f32, f32)> = (0..=50).map(|j| lerp(cut, 1.0, j as f32 / 50.0)).map(|u| (x + u * w, y + w - cut / u * w)).collect();
            s.grow(&p, k, 2.6, c(GOLD));
        }
    }
    for p in &pts {
        s.dot(x + p.0 * w, y + w - p.1 * w, 6.0, c(HUES[usize::from(p.2)]));
    }
    s.txt(x + w / 2.0, y + w + 20.0, 180.0, &tr(names[0]), 14.0, c(MUTED));
    s.txt(37.0, y + w / 2.0, 76.0, &tr(names[1]), 13.0, c(MUTED));
    // The chosen column alone.
    let top = if i == 2 { 0.9 } else { 1.0 };
    let at = |v: f32| 352.0 + v / top * 256.0;
    s.txt(480.0, 60.0, 260.0, &tr(names[i]), 17.0, c(INK));
    s.line((346.0, 162.0), (612.0, 162.0), 1.5, white(0.35));
    for (j, (v, big)) in list.iter().enumerate() {
        let a = s.on(1.2 + 0.05 * j as f32, 0.6);
        let from = (x + pts[j].0 * w, y + w - pts[j].1 * w);
        let to = (at(*v), 148.0 - 18.0 * (hash01(j as u32, 9) * 3.0).floor());
        if a > 0.01 {
            s.dot(lerp(from.0, to.0, a), lerp(from.1, to.1, a), 6.0, c(HUES[usize::from(*big)]));
            if (*v > cut) != *big && s.hands {
                s.ring(to.0, to.1, 9.5, 1.8, c(PINK));
            }
        }
    }
    let a = s.on(3.0, 0.6);
    s.line((at(cut), 88.0), (at(cut), 176.0), 2.8, dim(GOLD, a));
    s.txt(480.0, 214.0, 260.0, &trf("{} of {} right", &[&right, &pts.len()]), 19.0, dim(GOLD, a));
    s.result = trf("One cut on this column: {} of {} right", &[&right, &pts.len()]);
}

/// Ten ill and thirty healthy people: (temperature, ill). `group` 0 is the test, 1 is real life.
fn patients(group: u32) -> Vec<(f32, bool)> {
    (0..40u32).map(|i| {
        let ill = i % 4 == 0;
        (if ill { 38.0 } else { 36.9 } + (hash01(i, 131 + group) - 0.5) * if ill { 3.0 } else { 1.5 }, ill)
    }).collect()
}

fn leakage(s: &mut Stage) {
    let a_group = patients(0);
    match (s.hands, s.n) {
        (false, 0) => {
            let heads = [mark("temperature"), mark("medicine"), mark("ill?")];
            let show = [0usize, 1, 4, 7, 8];
            let xs = [130.0, 320.0, 510.0];
            for (j, h) in heads.iter().enumerate() {
                s.txt(xs[j], 34.0, 178.0, &tr(h), 16.0, c([TEAL, TEAL, ORANGE][j]));
            }
            for (r, i) in show.iter().enumerate() {
                let (t, ill) = a_group[*i];
                let y = 58.0 + 44.0 * r as f32;
                let a = s.on(0.3 + 0.35 * r as f32, 0.5);
                for (j, x) in xs.iter().enumerate() {
                    s.fill(x - 88.0, y, 176.0, 38.0, 7.0, if j == 2 { dim(ORANGE, 0.12 * a) } else { white(0.055 * a) });
                }
                s.mono(xs[0], y + 19.0, 120.0, &format!("{} °C", n1(t)), 17.0, dim(INK, a));
                for x in &xs[1..] {
                    if ill {
                        s.tick(*x, y + 19.0, true, a);
                    } else {
                        s.line((x - 6.0, y + 19.0), (x + 6.0, y + 19.0), 2.2, dim(MUTED, a));
                    }
                }
            }
            s.frame(226.0, 52.0, 378.0, 226.0, 10.0, dim(GOLD, s.on(3.0, 0.6) * (0.5 + 0.5 * s.beat(2.0))));
        }
        (false, 1) => {
            let xs = [100.0, 320.0, 540.0];
            s.arrow((50.0, 150.0), (606.0, 150.0), s.on(0.2, 1.6), 2.4, white(0.45));
            for (i, (w, col)) in [(mark("your guess"), TEAL), (mark("illness found"), PINK), (mark("medicine"), GOLD)].iter().enumerate() {
                let a = s.on(0.5 + 0.8 * i as f32, 0.6);
                s.dot(xs[i], 150.0, 15.0, dim(*col, a));
                s.txt(xs[i], 190.0, 190.0, &tr(w), 17.0, dim(INK, a));
            }
            // The column travels back in time.
            let k = s.on(3.0, 1.4);
            let p: Vec<(f32, f32)> = (0..=40).map(|i| i as f32 / 40.0).map(|u| (lerp(540.0, 108.0, u), 128.0 - 280.0 * u * (1.0 - u))).collect();
            s.grow(&p, k, 3.0, dim(PINK, 0.9));
            s.txt(320.0, 30.0, 420.0, &tr("known too early"), 17.0, dim(PINK, k));
            s.txt(320.0, 254.0, 520.0, &trf("in the test: {} of {} right", &[&40, &40]), 17.0, dim(GOLD, s.on(4.2, 0.6)));
        }
        _ => {
            let leak = if s.hands {
                let on = s.v[0].round() >= 1.0;
                s.pick(0, 1, &tr("Medicine column"), &if on { tr("on") } else { tr("off") }, 1) == 1
            } else {
                true
            };
            let cut = best_cut(&a_group).0;
            let mut found = [0; 2];
            for g in 0..2 {
                let x = 26.0 + 304.0 * g as f32;
                let list = patients(g as u32);
                let a = s.on(0.2 + 1.8 * g as f32, 0.6);
                s.card(x, 16.0, 284.0, 268.0, if g == 0 { TEAL } else { ORANGE }, 0.7 * a);
                s.txt(x + 142.0, 40.0, 262.0, &if g == 0 { tr("in the test") } else { tr("in real life") }, 17.0, dim(if g == 0 { TEAL } else { ORANGE }, a));
                for (j, (t, _)) in list.iter().filter(|p| p.1).enumerate() {
                    // The column is filled in the test and still empty in real life.
                    let hit = if leak { g == 0 } else { *t > cut };
                    found[g] += usize::from(hit);
                    let (px, py) = (x + 46.0 + (j % 5) as f32 * 48.0, 102.0 + (j / 5) as f32 * 78.0);
                    let b = a * s.on(0.5 + 1.8 * g as f32 + 0.12 * j as f32, 0.4);
                    s.person(px, py, 20.0, if hit { TEAL } else { MUTED }, b * if hit { 1.0 } else { 0.5 });
                    s.tick(px, py + 30.0, hit, b);
                }
                s.txt(x + 142.0, 256.0, 266.0, &trf("{} of {} ill people found", &[&found[g], &10]), 15.5, dim(INK, a * s.on(1.6 + 1.8 * g as f32, 0.5)));
            }
            s.result = trf("Found in the test: {} of 10. In real life: {} of 10.", &[&found[0], &found[1]]);
        }
    }
}

/// The best alarm level for scores N(0, 1) of the common and N(2.4, 1) of the rare case, when a
/// share `p` is rare and each rare one weighs `w`: (level, accuracy, share of rare ones found).
fn rare(p: f32, w: f32) -> (f32, f32, f32) {
    let gap = 2.4f32;
    let x = gap / 2.0 + ((1.0 - p) / (p * w)).ln() / gap;
    let found = 1.0 - calc::below(x - gap);
    (x, (1.0 - p) * calc::below(x) + p * found, found)
}

fn imbalance(s: &mut Stage) {
    if s.n == 0 && !s.hands {
        for i in 0..100 {
            let (x, y) = (62.0 + (i % 20) as f32 * 26.0, 40.0 + (i / 20) as f32 * 36.0);
            let bad = i == 67;
            let a = s.on(0.012 * i as f32, 0.3);
            s.fill(x, y, 21.0, 28.0, 4.0, dim(if bad { PINK } else { TEAL }, a * if bad { 1.0 } else { 0.35 }));
            s.fill(x + 4.0, y + 6.0, 13.0, 3.0, 1.0, white(0.35 * a));
            if bad {
                s.frame(x - 5.0, y - 5.0, 31.0, 38.0, 7.0, dim(PINK, 0.4 + 0.6 * s.beat(1.5)));
            }
        }
        s.txt(320.0, 252.0, 560.0, &tr("“always fine”: 99 of 100 right, 0 frauds found"), 17.0, dim(GOLD, s.on(2.2, 0.6)));
        return;
    }
    if s.n == 1 && !s.hands {
        // A balance: many light cards against one that grows heavy.
        let k = s.on(1.4, 2.0);
        let tilt = lerp(-30.0, 0.0, k);
        let (l_, r_) = ((160.0, 96.0 - tilt), (480.0, 96.0 + tilt));
        s.line((320.0, 96.0), (320.0, 262.0), 5.0, white(0.3));
        s.line((250.0, 264.0), (390.0, 264.0), 6.0, white(0.3));
        s.line(l_, r_, 4.0, white(0.55));
        s.dot(320.0, 96.0, 8.0, c(GOLD));
        for q in [l_, r_] {
            s.line(q, (q.0 - 74.0, q.1 + 96.0), 1.4, white(0.35));
            s.line(q, (q.0 + 74.0, q.1 + 96.0), 1.4, white(0.35));
            s.line((q.0 - 84.0, q.1 + 96.0), (q.0 + 84.0, q.1 + 96.0), 4.0, white(0.5));
        }
        for i in 0..99 {
            s.fill(l_.0 - 66.0 + (i % 17) as f32 * 7.9, l_.1 + 86.0 - (i / 17) as f32 * 8.0, 6.2, 6.2, 1.4, dim(TEAL, 0.8));
        }
        let b = lerp(9.0, 62.0, k);
        s.fill(r_.0 - b / 2.0, r_.1 + 93.0 - b, b, b, 7.0, c(PINK));
        s.mono(r_.0, r_.1 + 93.0 - b / 2.0, b, &format!("×{}", n0(lerp(1.0, 99.0, k))), 20.0, dim(INK, (k * 3.0 - 1.0).clamp(0.0, 1.0)));
        return;
    }
    let (share, w) = if s.hands {
        // Per cent of rare cases and their weight.
        let p = s.slider(0, 2, &tr("Rare cases"), &format!("{}%", n1(s.v[0])), 0.5, 50.0);
        (p / 100.0, s.slider(1, 2, &tr("Weight of a rare case"), &format!("× {}", n0(s.v[1])), 1.0, 100.0).round())
    } else {
        (0.01, lerp(1.0, 60.0, s.on(1.6, 2.6)))
    };
    let (level, acc, found) = rare(share, w);
    let (x, y, cw, h) = (30.0, 24.0, 330.0, 212.0);
    let at = |v: f32| x + (v + 3.2) / 9.0 * cw;
    let bell = |m: f32| -> Vec<(f32, f32)> { (0..=80).map(|i| -3.2 + 9.0 * i as f32 / 80.0).map(|v| (at(v), y + h - calc::bell(v, m, 1.0) / 0.42 * h)).collect() };
    // The rare bell keeps its full height here, or nobody would see it.
    for (m, col) in [(0.0, TEAL), (2.4, PINK)] {
        let p = bell(m);
        s.under(&p, y + h, dim(col, 0.2));
        s.poly(&p, 2.4, c(col));
    }
    s.line((x, y + h), (x + cw, y + h), 1.4, white(0.3));
    s.txt(at(0.0) - 10.0, 256.0, 150.0, &tr("common"), 14.0, c(TEAL));
    s.txt(at(2.4) + 20.0, 256.0, 150.0, &tr("rare"), 14.0, c(PINK));
    let lx = at(level.clamp(-3.2, 5.8));
    s.line((lx, 14.0), (lx, y + h), 2.8, c(GOLD));
    s.arrow((lx, 26.0), (lx + 34.0, 26.0), 1.0, 2.2, c(GOLD));
    for (i, (name, v, col)) in [(mark("right in all"), acc, BLUE), (mark("rare ones found"), found, PINK)].iter().enumerate() {
        let yy = 62.0 + 96.0 * i as f32;
        s.left(396.0, yy, 220.0, &tr(name), 15.0, c(*col));
        meter(s, 396.0, yy + 18.0, 150.0, 26.0, *v, *col, 1.0);
        s.mono(586.0, yy + 31.0, 72.0, &pct(*v), 19.0, c(INK));
    }
    s.result = trf("Right {}, rare cases found {}", &[&format!("{:.1}%", acc * 100.0), &pct(found)]);
}

// ---- 16 stronger classic models ----

/// Hours of study and whether the exam was passed.
const EXAM: [(f32, bool); 16] = [(0.4, false), (1.1, false), (1.7, false), (2.3, false), (2.8, false), (3.4, true), (3.8, false), (4.4, false), (4.9, true), (5.3, false), (5.8, true), (6.4, true), (7.1, true), (7.9, true), (8.7, true), (9.5, true)];

/// Average log loss of the S with this steepness and middle.
fn exam_loss(k: f32, mid: f32) -> f32 {
    EXAM.iter().map(|(h, ok)| { let p = calc::sigmoid(k * (h - mid)).clamp(1e-6, 1.0 - 1e-6); -if *ok { p } else { 1.0 - p }.ln() }).sum::<f32>() / EXAM.len() as f32
}

fn logistic(s: &mut Stage) {
    let (k, mid) = if s.hands { (s.slider(0, 2, &tr("Steepness"), &n2(s.v[0]), 0.1, 3.0), s.slider(1, 2, &tr("Middle"), &n1(s.v[1]), 0.0, 10.0)) } else { (1.15, 4.7) };
    let (x, y, w, h) = (76.0, 48.0, 500.0, 180.0);
    let at = |u: f32, v: f32| (x + u / 10.0 * w, y + h - v * h);
    for (v, t) in [(0.0, "0%"), (0.5, "50%"), (1.0, "100%")] {
        s.line(at(0.0, v), at(10.0, v), 1.2, white(if v == 0.5 { 0.1 } else { 0.28 }));
        s.mono(38.0, at(0.0, v).1, 60.0, t, 13.5, c(MUTED));
    }
    let line = |u: f32| 0.5 + 0.155 * (u - 4.7);
    let bend = if s.hands || s.n == 2 { 1.0 } else if s.n == 1 { s.on(0.8, 1.8) } else { 0.0 };
    let p: Vec<(f32, f32)> = (0..=100).map(|i| i as f32 / 10.0).map(|u| at(u, lerp(line(u), calc::sigmoid(k * (u - mid)), bend))).collect();
    if s.n == 0 && !s.hands {
        let a = s.on(2.4, 0.6) * (0.6 + 0.4 * s.beat(1.8));
        s.fill(at(7.92, 0.0).0, y - 40.0, x + w - at(7.92, 0.0).0, 40.0, 6.0, dim(PINK, 0.25 * a));
        s.fill(x, y + h, at(1.47, 0.0).0 - x, 40.0, 6.0, dim(PINK, 0.25 * a));
    }
    s.grow(&p, if s.n == 0 { s.on(0.9, 1.4) } else { 1.0 }, 3.2, c(GOLD));
    let cut = if s.n == 2 && !s.hands { 0.5 - 0.25 * s.on(2.4, 1.2) } else { 0.5 };
    let mut right = 0;
    for (i, (u, ok)) in EXAM.iter().enumerate() {
        let a = s.on(0.05 * i as f32, 0.4);
        let q = at(*u, if *ok { 1.0 } else { 0.0 });
        let yes = calc::sigmoid(k * (u - mid)) >= cut;
        right += usize::from(yes == *ok);
        if s.hands || (s.n == 2 && s.t > 1.0) {
            let e = at(*u, calc::sigmoid(k * (u - mid)));
            s.line(q, e, 1.4, dim(if yes == *ok { TEAL } else { PINK }, 0.45));
        }
        s.dot(q.0, q.1, 7.0, dim(if *ok { TEAL } else { PINK }, a));
    }
    if s.n == 2 && !s.hands {
        // Where the S reaches the cut-off.
        let u = mid + (cut / (1.0 - cut)).ln() / k;
        s.dashed(at(0.0, cut), at(u, cut), c(BLUE));
        s.dashed(at(u, cut), at(u, 0.0), c(BLUE));
        s.fill(at(u, 0.0).0, y, x + w - at(u, 0.0).0, h, 4.0, dim(BLUE, 0.1));
        s.txt(500.0, y + h / 2.0 + 18.0, 100.0, &tr("yes"), 20.0, c(BLUE));
        s.txt(150.0, y + 26.0, 130.0, &tr("no"), 20.0, c(MUTED));
        s.mono(125.0, at(0.0, cut).1 - 14.0, 70.0, &pct(cut), 16.0, c(BLUE));
    }
    s.txt(x + w / 2.0, 280.0, 300.0, &tr("hours of study"), 14.0, c(MUTED));
    s.txt(150.0, 24.0, 150.0, &tr("passed"), 14.0, c(TEAL));
    s.result = trf("{} of {} right, loss {}", &[&right, &EXAM.len(), &n2(exam_loss(k, mid))]);
}

/// Words and in how many of 20 spam and 20 normal mails each was seen.
const CLUES: [(&str, f32, f32); 4] = [(mark("bonus"), 16.0, 2.0), (mark("winner"), 12.0, 2.0), (mark("meeting"), 2.0, 10.0), (mark("thanks"), 4.0, 16.0)];

fn bayes(s: &mut Stage) {
    // One spam mail for every four normal ones.
    let prior = 0.25f32;
    if s.n == 0 && !s.hands {
        s.txt(330.0, 26.0, 190.0, &tr("20 spam mails"), 14.0, c(PINK));
        s.txt(530.0, 26.0, 190.0, &tr("20 normal mails"), 14.0, c(TEAL));
        for (i, (w, a, b)) in CLUES.iter().enumerate() {
            let y = 74.0 + 58.0 * i as f32;
            s.chip(114.0, y, 160.0, &tr(w), GOLD, s.on(0.3 * i as f32, 0.4));
            for (j, (n, col)) in [(a, PINK), (b, TEAL)].iter().enumerate() {
                let x = 240.0 + 200.0 * j as f32;
                for q in 0..20 {
                    let on = (q as f32) < **n;
                    let k = s.on(0.4 + 0.5 * i as f32 + 0.03 * q as f32, 0.3);
                    s.fill(x + (q % 10) as f32 * 18.0, y - 19.0 + (q / 10) as f32 * 20.0, 14.5, 16.0, 3.0, if on { dim(*col, 0.9 * k) } else { white(0.07) });
                }
            }
        }
        return;
    }
    if s.n == 2 && !s.hands {
        let at = [(170.0, 42.0), (170.0, 111.0), (170.0, 180.0), (170.0, 249.0)];
        let cut = s.on(1.8, 0.6);
        for i in 0..3 {
            let y = (at[i].1 + at[i + 1].1) / 2.0;
            s.line((170.0, at[i].1), (170.0, at[i + 1].1), 3.0, white(0.4 * s.on(0.4, 0.5) * (1.0 - 0.75 * cut)));
            s.tick(170.0, y, false, cut);
        }
        for (i, (w, ..)) in CLUES.iter().enumerate() {
            s.fill(at[i].0 - 66.0, at[i].1 - 13.0, 132.0, 26.0, 7.0, c(PANEL));
            s.chip(at[i].0, at[i].1, 132.0, &tr(w), if CLUES[i].1 > CLUES[i].2 { PINK } else { TEAL }, 1.0);
            let k = s.on(2.8 + 0.25 * i as f32, 0.6);
            s.arrow((at[i].0 + 70.0, at[i].1), (468.0, 145.0 + (at[i].1 - 145.0) * 0.35), k, 1.8, dim(if CLUES[i].1 > CLUES[i].2 { PINK } else { TEAL }, 0.8));
        }
        let k = s.on(3.8, 0.6);
        s.card(476.0, 100.0, 136.0, 90.0, PINK, k);
        s.txt(544.0, 145.0, 120.0, &tr("spam?"), 20.0, dim(INK, k));
        return;
    }
    let on: Vec<bool> = if s.hands { (0..4).map(|i| s.v[i] >= 0.5).collect() } else { vec![true, true, false, false] };
    s.card(24.0, 22.0, 592.0, 84.0, BLUE, 0.7);
    for (i, (w, a, b)) in CLUES.iter().enumerate() {
        let x = 98.0 + 148.0 * i as f32;
        let k = if on[i] { 1.0 } else { 0.3 };
        s.fill(x - 64.0, 46.0, 128.0, 36.0, 9.0, dim(if a > b { PINK } else { TEAL }, if on[i] { 0.35 } else { 0.06 }));
        s.txt(x, 64.0, 118.0, &tr(w), 16.0, dim(INK, k));
        if s.click(x - 64.0, 46.0, 128.0, 36.0, &tr(w)) {
            s.v[i] = if on[i] { 0.0 } else { 1.0 };
        }
    }
    let mut odds = prior;
    s.txt(72.0, 142.0, 120.0, &tr("odds"), 14.0, c(MUTED));
    s.mono(72.0, 168.0, 100.0, &n2(prior), 20.0, c(INK));
    for (i, (_, a, b)) in CLUES.iter().enumerate() {
        let x = 170.0 + 84.0 * i as f32;
        let k = s.on(0.8 + 1.1 * i as f32, 0.6);
        let f = if on[i] { a / b } else { 1.0 };
        odds *= f;
        s.arrow((98.0 + 148.0 * i as f32, 86.0), (x, 146.0), if on[i] { k } else { 0.0 }, 1.6, dim(if a > b { PINK } else { TEAL }, 0.7));
        s.mono(x, 168.0, 82.0, &if f >= 1.0 { format!("× {}", n0(f)) } else { format!("× {}", n2(f)) }, 18.0, if on[i] { dim(if a > b { PINK } else { TEAL }, k) } else { dim(MUTED, 0.45) });
    }
    let e = s.on(3.0, 0.7);
    let chance = odds / (1.0 + odds);
    s.mono(516.0, 168.0, 24.0, "=", 20.0, c(MUTED));
    s.mono(576.0, 168.0, 90.0, &n2(odds), 21.0, dim(GOLD, e));
    s.txt(98.0, 238.0, 150.0, &tr("chance of spam"), 15.0, c(MUTED));
    meter(s, 186.0, 222.0, 330.0, 32.0, chance * e, if chance > 0.5 { PINK } else { TEAL }, 1.0);
    s.mono(576.0, 238.0, 90.0, &pct(chance), 24.0, dim(INK, e));
    s.result = trf("Odds {} to 1: chance of spam {}", &[&n2(odds), &pct(chance)]);
}

/// Two groups with a free street between them, in sheet points.
const LEFT: [(f32, f32); 9] = [(120.0, 72.0), (165.0, 118.0), (96.0, 150.0), (205.0, 170.0), (150.0, 196.0), (238.0, 232.0), (112.0, 236.0), (188.0, 248.0), (72.0, 200.0)];
const RIGHT: [(f32, f32); 9] = [(300.0, 58.0), (366.0, 40.0), (420.0, 92.0), (352.0, 112.0), (398.0, 156.0), (470.0, 60.0), (500.0, 136.0), (446.0, 206.0), (386.0, 202.0)];

/// The street whose normal points at `deg`: (right edge of the left group, left edge of the
/// right group) along the normal.
fn street(deg: f32) -> (f32, f32) {
    let g = deg.to_radians();
    let pr = |p: &(f32, f32)| p.0 * g.cos() - p.1 * g.sin();
    (LEFT.iter().map(pr).fold(f32::MIN, f32::max), RIGHT.iter().map(pr).fold(f32::MAX, f32::min))
}
fn widest() -> f32 {
    let w = |i: usize| { let q = street(i as f32 * 0.25 - 60.0); q.1 - q.0 };
    (0..=480).max_by(|a, b| w(*a).total_cmp(&w(*b))).map_or(0.0, |i| i as f32 * 0.25 - 60.0)
}

fn margin(s: &mut Stage) {
    let best = widest();
    let deg = if s.hands { s.slider(0, 1, &tr("Turn"), &format!("{}°", n0(s.v[0])), -40.0, 60.0) } else { best };
    let (a, b) = street(deg);
    let (bw, w) = (street(best).1 - street(best).0, b - a);
    let g = deg.to_radians();
    let (nx, ny) = (g.cos(), -g.sin());
    s.frame(30.0, 12.0, 520.0, 276.0, 10.0, white(0.12));
    // A line across the box at distance d along the normal.
    let across = |d: f32, nx: f32, ny: f32| -> Option<[(f32, f32); 2]> {
        let v: Vec<(f32, f32)> = (-1200..=1200).map(|i| i as f32 * 0.5).map(|k| (nx * d - ny * k, ny * d + nx * k)).filter(|p| (30.0..=550.0).contains(&p.0) && (12.0..=288.0).contains(&p.1)).collect();
        Some([*v.first()?, *v.last()?])
    };
    if s.n == 0 && !s.hands {
        for (i, turn) in [-2.0f32, 8.0, 17.0, 27.0].iter().enumerate() {
            let q = street(*turn);
            let r = turn.to_radians();
            let d = lerp(q.0, q.1, [0.15, 0.85, 0.3, 0.7][i]);
            if let Some([p, e]) = across(d, r.cos(), -r.sin()) {
                let k = s.on(0.8 + 0.7 * i as f32, 0.7);
                s.line(p, (lerp(p.0, e.0, k), lerp(p.1, e.1, k)), 2.4, dim(GOLD, 0.8 * k));
            }
        }
    } else if w > 0.0 {
        let k = if s.n == 1 { s.on(0.8, 1.8) } else { 1.0 };
        let (mid, half) = ((a + b) / 2.0, w / 2.0 * k);
        // The street, filled with thin strips.
        let n = (half * 2.0 / 2.0).ceil() as usize;
        for i in 0..n {
            if let Some([p, e]) = across(mid - half + (i as f32 + 0.5) * 2.0 * half / n as f32, nx, ny) {
                s.line(p, e, 2.0 * half / n as f32, dim(GOLD, 0.12));
            }
        }
        for (d, t) in [(mid - half, 1.6), (mid, 2.8), (mid + half, 1.6)] {
            if let Some([p, e]) = across(d, nx, ny) {
                s.line(p, e, t, dim(GOLD, if t > 2.0 { 1.0 } else { 0.6 }));
            }
        }
    }
    for (side, list) in [LEFT, RIGHT].iter().enumerate() {
        for (i, p) in list.iter().enumerate() {
            let d = p.0 * nx + p.1 * ny;
            let edge = if side == 0 { (d - a).abs() < 1.2 } else { (d - b).abs() < 1.2 };
            // The others move about; the street stays, as they never reach its edge.
            let far = if side == 0 { a - d } else { d - b };
            let mv = if s.n == 2 && !s.hands && far > 16.0 { s.on(2.4, 0.6) * 9.0 } else { 0.0 };
            let ph = s.t * 2.2 + i as f32;
            let q = (p.0 + mv * ph.sin(), p.1 + mv * (ph * 0.8).cos());
            let k = s.on(0.04 * i as f32, 0.4);
            s.dot(q.0, q.1, 7.5, dim(HUES[side], k));
            if edge && (s.hands || s.n == 2) && w > 0.0 {
                s.ring(q.0, q.1, 13.0 + 2.0 * s.beat(1.6), 2.2, c(INK));
            }
        }
    }
    if s.n == 1 && !s.hands {
        // A new point close to an old one falls on the right side.
        let k = s.on(3.4, 0.6);
        s.dot(262.0, 214.0, 7.5, dim(TEAL, k));
        s.ring(262.0, 214.0, 12.0, 1.8, dim(INK, k));
    }
    if s.hands {
        let v = (w / bw).clamp(0.0, 1.0);
        s.fill(578.0, 60.0, 34.0, 180.0, 8.0, white(0.06));
        s.fill(578.0, 240.0 - 180.0 * v, 34.0, (180.0 * v).max(2.0), 8.0, c(GOLD));
        s.txt(594.0, 262.0, 84.0, &tr("width"), 13.0, c(MUTED));
        s.mono(594.0, 42.0, 80.0, &n0(w.max(0.0)), 18.0, c(INK));
    }
    s.result = if w > 0.0 { trf("The street is {} wide. The widest possible is {}.", &[&n0(w), &n0(bw)]) } else { tr("No street fits at this angle") };
}

/// One node of a small decision tree on two numbers; `feat` 2 marks a leaf.
struct Node {
    feat: usize,
    cut: f32,
    kids: (usize, usize),
    share: f32,
}
type Pt = (f32, f32, bool);

/// Points under and over a wave; one in seven has the wrong label when `noisy`.
fn wavy_kinds(n: u32, seed: u32, noisy: bool) -> Vec<Pt> {
    (0..n).map(|i| {
        let (x, y) = (hash01(i, seed), hash01(i, seed + 1));
        let over = y > 0.5 + 0.4 * (x * 6.3).sin();
        (x, y, over != (noisy && hash01(i, seed + 2) < 0.14))
    }).collect()
}
/// Grow a tree by the Gini rule. With `seed`, each question looks at one random column.
fn grow(p: &[Pt], idx: Vec<usize>, depth: usize, seed: Option<u32>, out: &mut Vec<Node>) -> usize {
    let me = out.len();
    let n = idx.len() as f32;
    let share = idx.iter().filter(|i| p[**i].2).count() as f32 / n.max(1.0);
    out.push(Node { feat: 2, cut: 0.0, kids: (0, 0), share });
    if depth == 0 || idx.len() < 2 || share == 0.0 || share == 1.0 {
        return me;
    }
    let val = |i: usize, f: usize| if f == 0 { p[i].0 } else { p[i].1 };
    let mut best = (f32::MAX, 2, 0.0);
    for f in 0..2 {
        if seed.is_some_and(|q| (hash01(q, me as u32 + 90) < 0.5) != (f == 0)) {
            continue;
        }
        let mut o = idx.clone();
        o.sort_by(|a, b| val(*a, f).total_cmp(&val(*b, f)));
        let all = share * n;
        let mut left = 0.0;
        for i in 1..o.len() {
            left += f32::from(u8::from(p[o[i - 1]].2));
            let (a, b) = (val(o[i - 1], f), val(o[i], f));
            if b - a < 1e-6 {
                continue;
            }
            let (nl, nr) = (i as f32, n - i as f32);
            let gini = |k: f32, m: f32| 2.0 * k * (1.0 - k / m);
            let g = gini(left, nl) + gini(all - left, nr);
            if g < best.0 {
                best = (g, f, (a + b) / 2.0);
            }
        }
    }
    if best.1 == 2 {
        return me;
    }
    let (l_, r_): (Vec<usize>, Vec<usize>) = idx.into_iter().partition(|i| val(*i, best.1) <= best.2);
    let a = grow(p, l_, depth - 1, seed, out);
    let b = grow(p, r_, depth - 1, seed, out);
    out[me] = Node { feat: best.1, cut: best.2, kids: (a, b), share };
    me
}
fn one_tree(p: &[Pt], depth: usize) -> Vec<Node> {
    let mut t = Vec::new();
    grow(p, (0..p.len()).collect(), depth, None, &mut t);
    t
}
/// Tree `k` of the forest: its own draw with repeats, its own columns.
fn wood(p: &[Pt], k: usize) -> Vec<Node> {
    let mut t = Vec::new();
    grow(p, draw_of(p.len(), k), 7, Some(k as u32), &mut t);
    t
}
fn draw_of(n: usize, k: usize) -> Vec<usize> {
    (0..n).map(|i| ((hash01(i as u32, 300 + k as u32) * n as f32) as usize).min(n - 1)).collect()
}
fn ask(t: &[Node], x: f32, y: f32) -> f32 {
    let mut i = 0;
    while t[i].feat < 2 {
        i = if [x, y][t[i].feat] <= t[i].cut { t[i].kids.0 } else { t[i].kids.1 };
    }
    t[i].share
}
/// Share of the trees that vote yes.
fn vote(f: &[Vec<Node>], x: f32, y: f32) -> f32 {
    f.iter().filter(|t| ask(t, x, y) > 0.5).count() as f32 / f.len().max(1) as f32
}
fn right_of(f: &[Vec<Node>], p: &[Pt]) -> usize {
    p.iter().filter(|q| (vote(f, q.0, q.1) > 0.5) == q.2).count()
}
/// The land of each answer, `nx` × `ny` cells.
#[allow(clippy::too_many_arguments)]
fn land(s: &mut Stage, f: &[Vec<Node>], x: f32, y: f32, w: f32, h: f32, nx: usize, ny: usize, a: f32) {
    let (cw, ch) = (w / nx as f32, h / ny as f32);
    for j in 0..ny {
        for i in 0..nx {
            let v = vote(f, (i as f32 + 0.5) / nx as f32, 1.0 - (j as f32 + 0.5) / ny as f32);
            let sure = (v - 0.5).abs() * 2.0;
            s.fill(x + i as f32 * cw, y + j as f32 * ch, cw + 0.5, ch + 0.5, 0.0, c(HUES[usize::from(v > 0.5)]).mix(c(BG), 1.0 - (0.08 + 0.3 * sure)).with_alpha(a));
        }
    }
    s.frame(x, y, w, h, 3.0, white(0.16 * a));
}
fn kinds_on(s: &mut Stage, p: &[Pt], x: f32, y: f32, w: f32, h: f32, rad: f32, a: f32) {
    for q in p {
        s.dot((x + q.0 * w).clamp(x + rad, x + w - rad), (y + (1.0 - q.1) * h).clamp(y + rad, y + h - rad), rad, dim(HUES[usize::from(q.2)], a));
    }
}

fn forest(s: &mut Stage) {
    let pts = wavy_kinds(70, 182, true);
    let new = wavy_kinds(300, 200, false);
    if s.n == 1 && !s.hands {
        kinds_on(s, &pts, 20.0, 60.0, 150.0, 170.0, 4.2, 0.95);
        s.frame(14.0, 54.0, 162.0, 182.0, 8.0, white(0.16));
        for k in 0..3 {
            let y = 8.0 + 97.0 * k as f32;
            let a = s.on(0.5 + 0.8 * k as f32, 0.7);
            s.arrow((182.0, 145.0), (246.0, y + 44.0), a, 1.8, white(0.5));
            s.frame(254.0, y, 130.0, 90.0, 6.0, white(0.16 * a));
            let mine: Vec<Pt> = draw_of(pts.len(), k).into_iter().map(|i| pts[i]).collect();
            kinds_on(s, &mine, 260.0, y + 5.0, 118.0, 80.0, 3.2, a);
            let b = s.on(1.3 + 0.8 * k as f32, 0.7);
            s.arrow((392.0, y + 45.0), (446.0, y + 45.0), b, 1.8, white(0.5));
            if b > 0.02 {
                land(s, &[wood(&pts, k)], 456.0, y, 150.0, 90.0, 25, 15, b);
            }
        }
        return;
    }
    if s.n == 2 && !s.hands {
        let trees: Vec<_> = (0..25).map(|k| wood(&pts, k)).collect();
        for k in 0..6 {
            let (x, y) = (16.0 + (k % 2) as f32 * 122.0, 12.0 + (k / 2) as f32 * 94.0);
            let a = s.on(0.25 * k as f32, 0.5);
            land(s, &trees[k..k + 1], x, y, 112.0, 82.0, 22, 16, a);
        }
        let k = s.on(1.9, 0.8);
        s.arrow((264.0, 150.0), (312.0, 150.0), k, 2.6, c(GOLD));
        if k > 0.02 {
            land(s, &trees, 324.0, 12.0, 296.0, 270.0, 40, 36, k);
            // The true border the labels came from.
            let p = s.plot(324.0, 12.0, 296.0, 270.0, |u| 0.5 + 0.4 * (u * 6.3).sin());
            s.grow(&p, s.on(3.0, 1.2), 2.4, white(0.8));
        }
        return;
    }
    let n = if s.hands { 1 + s.pick(0, 1, &tr("Trees"), &n0(s.v[0] + 1.0), 24) } else { 1 };
    let trees: Vec<_> = (0..n).map(|k| wood(&pts, k)).collect();
    let (x, y, w, h) = (20.0, 12.0, 400.0, 272.0);
    let a = s.on(1.6, 0.9);
    if a > 0.02 {
        land(s, &trees, x, y, w, h, 44, 32, a);
    }
    kinds_on(s, &pts, x, y, w, h, 5.2, 0.95);
    let p = s.plot(x, y, w, h, |u| 0.5 + 0.4 * (u * 6.3).sin());
    if s.hands {
        s.poly(&p, 2.2, white(0.8));
    }
    let ok = right_of(&trees, &new);
    if s.hands {
        s.txt(530.0, 66.0, 190.0, &tr("300 new points"), 15.0, c(MUTED));
        s.mono(530.0, 112.0, 180.0, &pct(ok as f32 / 300.0), 40.0, c(GOLD));
        s.txt(530.0, 152.0, 160.0, &tr("sorted right"), 15.0, c(MUTED));
        s.line((470.0, 212.0), (500.0, 212.0), 2.6, white(0.8));
        s.left(510.0, 212.0, 118.0, &tr("true border"), 14.0, c(MUTED));
        s.result = if n == 1 { trf("1 tree: {} of {} new points right", &[&ok, &300]) } else { trf("{} trees: {} of {} new points right", &[&n, &ok, &300]) };
    } else {
        // The tree beside its land.
        let at = [(530.0, 60.0), (482.0, 130.0), (578.0, 130.0), (458.0, 200.0), (506.0, 200.0), (554.0, 200.0), (602.0, 200.0)];
        for i in 0..3 {
            let k = s.on(0.3 + 0.4 * i as f32, 0.5);
            for j in [2 * i + 1, 2 * i + 2] {
                s.line(at[i], at[j], 2.2, white(0.35 * k));
            }
        }
        for (i, q) in at.iter().enumerate() {
            let k = s.on(0.2 + 0.2 * i as f32, 0.4);
            s.dot(q.0, q.1, if i < 3 { 13.0 } else { 11.0 }, dim(if i < 3 { GOLD } else { HUES[i % 2] }, k));
            if i < 3 {
                s.mono(q.0, q.1, 22.0, "?", 15.0, dim(BG, k));
            }
        }
    }
}

/// Sixteen points on a bent line.
fn bent() -> Vec<(f32, f32)> {
    (0..16u32).map(|i| { let x = (i as f32 + 0.5) / 16.0; (x, 0.46 + 0.27 * (x * 5.0 + 0.4).sin() + 0.18 * x + (hash01(i, 77) - 0.5) * 0.11) }).collect()
}
/// Boosted stumps, each taken at half strength: the guess at every point after 0, 1, 2… rounds.
fn boost(p: &[(f32, f32)], rounds: usize) -> Vec<Vec<f32>> {
    let n = p.len();
    let m = p.iter().map(|q| q.1).sum::<f32>() / n as f32;
    let mut out = vec![vec![m; n]];
    for r in 0..rounds {
        let left: Vec<f32> = p.iter().zip(&out[r]).map(|(q, g)| q.1 - g).collect();
        // The best single cut: the mean of the leftovers on each side.
        let split = |i: usize| {
            let (a, b) = (left[..i].iter().sum::<f32>() / i as f32, left[i..].iter().sum::<f32>() / (n - i) as f32);
            (left.iter().enumerate().map(|(j, v)| (v - if j < i { a } else { b }).powi(2)).sum::<f32>(), a, b)
        };
        let i = (1..n).min_by(|a, b| split(*a).0.total_cmp(&split(*b).0)).unwrap_or(1);
        let (_, a, b) = split(i);
        let next = out[r].iter().enumerate().map(|(j, g)| g + 0.5 * if j < i { a } else { b }).collect();
        out.push(next);
    }
    out
}

fn boosting(s: &mut Stage) {
    let p = bent();
    let top = 12;
    let steps = boost(&p, top);
    let r = if s.hands { s.pick(0, 1, &tr("Trees"), &n0(s.v[0]), top) } else { match s.n { 0 => 0, 1 => usize::from(s.t > 3.0), _ => seconds_step(s, 0.4, 0.5, top) } };
    let g = &steps[r];
    let gap = |r: usize| p.iter().zip(&steps[r]).map(|(q, v)| (q.1 - v).abs()).sum::<f32>() / 16.0;
    let (x, y, w) = (36.0, 14.0, 390.0);
    let h = if s.n == 1 && !s.hands { 128.0 } else { 170.0 };
    s.axes(x, y, w, h);
    let at = |u: f32, v: f32| (x + u * w, y + h - ((v - 0.1) / 0.9).clamp(0.0, 1.0) * h);
    let e = s.on(1.8, 0.8);
    for (q, v) in p.iter().zip(g) {
        s.line(at(q.0, q.1), at(q.0, *v), 2.0, dim(PINK, 0.8 * if s.n == 0 { e } else { 1.0 }));
    }
    let path: Vec<(f32, f32)> = g.iter().enumerate().flat_map(|(i, v)| [at(i as f32 / 16.0, *v), at((i + 1) as f32 / 16.0, *v)]).collect();
    s.grow(&path, if s.n == 0 { s.on(0.7, 1.0) } else { 1.0 }, 3.0, c(GOLD));
    for q in &p {
        let q = at(q.0, q.1);
        s.dot(q.0, q.1, 5.5, c(TEAL));
    }
    // Under it, the leftovers on their own.
    let base = if s.n == 1 && !s.hands { 222.0 } else { 242.0 };
    let a = if s.n == 0 { s.on(2.4, 0.8) } else { 1.0 };
    s.line((x, base), (x + w, base), 1.4, white(0.3 * a));
    let zoom = 100.0;
    for (i, q) in p.iter().enumerate() {
        let d = (q.1 - g[i]) * zoom * a;
        s.fill(x + (i as f32 + 0.22) / 16.0 * w, base - d.max(0.0), w / 16.0 * 0.56, d.abs().max(1.0), 2.0, dim(PINK, 0.85 * a));
    }
    if s.n == 1 && !s.hands {
        // The stump that learns them: twice what the next round adds.
        let k = s.on(1.0, 1.4) * (1.0 - s.on(2.9, 0.5));
        let st: Vec<(f32, f32)> = (0..16).flat_map(|i| { let v = (steps[1][i] - steps[0][i]) * 2.0 * zoom; [(x + i as f32 / 16.0 * w, base - v), (x + (i + 1) as f32 / 16.0 * w, base - v)] }).collect();
        s.grow(&st, k.max(0.001), 3.0, dim(BLUE, k));
    }
    s.txt(530.0, base, 160.0, &tr("leftovers"), 15.0, dim(PINK, a));
    s.txt(530.0, 34.0, 180.0, &tr("trees"), 15.0, c(MUTED));
    s.mono(530.0, 72.0, 120.0, &r.to_string(), 36.0, c(GOLD));
    if s.n != 0 || s.hands {
        // How much was left after each round.
        s.txt(530.0, 122.0, 190.0, &tr("still left"), 14.0, c(MUTED));
        s.mono(530.0, 148.0, 130.0, &pct(gap(r) / gap(0)), 22.0, c(PINK));
    }
    s.result = trf("After {} trees {} of the leftovers remain", &[&r, &pct(gap(r) / gap(0))]);
}

/// Height and arm length of forty people, around their means, in sheet points.
fn bodies() -> Vec<(f32, f32)> {
    let v: Vec<(f32, f32)> = (0..44u32).map(|i| {
        let (a, b) = ((hash01(i, 3) + hash01(i, 13) - 1.0) * 135.0, (hash01(i, 4) - 0.5) * 48.0);
        (a * 0.82 - b * 0.57, a * 0.57 + b * 0.82)
    }).collect();
    let n = v.len() as f32;
    let m = (v.iter().map(|p| p.0).sum::<f32>() / n, v.iter().map(|p| p.1).sum::<f32>() / n);
    v.iter().map(|p| (p.0 - m.0, p.1 - m.1)).collect()
}
/// Share of the spread kept along the direction `deg`.
fn kept(p: &[(f32, f32)], deg: f32) -> f32 {
    let (dx, dy) = (deg.to_radians().cos(), deg.to_radians().sin());
    p.iter().map(|q| (q.0 * dx + q.1 * dy).powi(2)).sum::<f32>() / p.iter().map(|q| q.0 * q.0 + q.1 * q.1).sum::<f32>()
}

fn pca(s: &mut Stage) {
    let p = bodies();
    let best = (0..720).map(|i| i as f32 * 0.25).max_by(|a, b| kept(&p, *a).total_cmp(&kept(&p, *b))).unwrap_or(0.0);
    let deg = if s.hands { s.slider(0, 1, &tr("Turn"), &format!("{}°", n0(s.v[0])), 0.0, 180.0) } else if s.n == 1 { lerp(118.0, best, s.on(0.8, 2.6)) } else { best };
    let (dx, dy) = (deg.to_radians().cos(), deg.to_radians().sin());
    let o = (222.0, 142.0);
    let show = s.n > 0 || s.hands;
    if !show {
        s.arrow((52.0, 258.0), (406.0, 258.0), 1.0, 1.6, white(0.35));
        s.arrow((52.0, 258.0), (52.0, 18.0), 1.0, 1.6, white(0.35));
        s.txt(230.0, 278.0, 240.0, &tr("height"), 15.0, c(MUTED));
        s.txt(120.0, 24.0, 116.0, &tr("arm length"), 15.0, c(MUTED));
    }
    if show {
        s.line((o.0 - dx * 134.0, o.1 + dy * 134.0), (o.0 + dx * 134.0, o.1 - dy * 134.0), 2.8, c(GOLD));
    }
    let slide = if s.hands { 0.0 } else if s.n == 2 { s.on(0.9, 1.6) } else { 0.0 };
    for (i, q) in p.iter().enumerate() {
        let a = s.on(0.03 * i as f32, 0.4);
        let t = q.0 * dx + q.1 * dy;
        let foot = (o.0 + t * dx, o.1 - t * dy);
        let at = (o.0 + q.0, o.1 - q.1);
        if show && slide < 0.98 {
            s.line(at, foot, 1.1, white(0.2));
        }
        s.dot(lerp(at.0, foot.0, slide), lerp(at.1, foot.1, slide), 5.6, dim(TEAL, 0.9 * a));
        if s.hands || s.n == 1 {
            s.dot(foot.0, foot.1, 3.8, c(ORANGE));
        }
    }
    let k = kept(&p, deg);
    if !show {
        // Two persons, the same story twice.
        for (i, z) in [0.78f32, 1.18].iter().enumerate() {
            let (x, y) = (478.0 + 100.0 * i as f32, 236.0);
            let a = s.on(1.0 + 0.6 * i as f32, 0.6);
            let h = 130.0 * z;
            s.dot(x, y - h, 13.0 * z, dim(BLUE, a));
            s.line((x, y - h + 12.0), (x, y - h * 0.42), 15.0 * z, dim(BLUE, a));
            s.line((x - 5.0, y - h * 0.42), (x - 10.0 * z, y), 6.0 * z, dim(BLUE, a));
            s.line((x + 5.0, y - h * 0.42), (x + 10.0 * z, y), 6.0 * z, dim(BLUE, a));
            s.line((x - 37.0 * z, y - h * 0.8), (x + 37.0 * z, y - h * 0.8), 6.0 * z, dim(ORANGE, a));
        }
        return;
    }
    if s.n == 2 && !s.hands {
        let b = s.on(2.6, 0.6);
        s.txt(520.0, 52.0, 200.0, &tr("two columns"), 15.0, c(MUTED));
        for j in 0..2 {
            s.fill(478.0 + 46.0 * j as f32, 70.0, 38.0, 60.0, 6.0, dim(if j == 0 { TEAL } else { ORANGE }, 0.7 - 0.45 * b));
        }
        s.arrow((520.0, 138.0), (520.0, 172.0), b, 2.2, white(0.6));
        s.fill(501.0, 180.0, 38.0, 60.0, 6.0, dim(GOLD, 0.9 * b));
        s.txt(520.0, 260.0, 210.0, &trf("one column, {} kept", &[&pct(k)]), 15.0, dim(GOLD, b));
    } else {
        s.fill(478.0, 56.0, 48.0, 172.0, 8.0, white(0.06));
        s.fill(478.0, 228.0 - 172.0 * k, 48.0, 172.0 * k, 8.0, c(ORANGE));
        s.mono(578.0, 142.0, 84.0, &pct(k), 25.0, c(INK));
        s.txt(520.0, 254.0, 200.0, &tr("spread kept"), 15.0, c(MUTED));
    }
    s.result = trf("It keeps {} of the spread. The best is {}.", &[&pct(k), &pct(kept(&p, best))]);
}

/// Twenty flats: size and price, 0..1.
fn flats() -> Vec<(f32, f32)> {
    (0..20u32).map(|i| { let x = (i as f32 + 0.5) / 20.0; (x, 0.18 + 0.6 * x + (hash01(i, 55) + hash01(i, 56) - 1.0) * 0.32) }).collect()
}
/// Which of the five parts example `i` belongs to: shuffled, four in each.
fn part(i: usize) -> usize {
    (i * 7 + i / 5 * 2) % 5
}
/// Learn a line without part `f` and test it there: (line, mean error).
fn fold(p: &[(f32, f32)], f: usize) -> ((f32, f32), f32) {
    let (test, train): (Vec<_>, Vec<_>) = p.iter().enumerate().partition(|(i, _)| part(*i) == f);
    let train: Vec<(f32, f32)> = train.into_iter().map(|q| *q.1).collect();
    let line = calc::least_squares(&train);
    (line, test.iter().map(|(_, q)| (line.0 + line.1 * q.0 - q.1).abs()).sum::<f32>() / test.len().max(1) as f32)
}

fn folds(s: &mut Stage) {
    let p = flats();
    let e: Vec<f32> = (0..5).map(|f| fold(&p, f).1).collect();
    let (m, sd) = calc::mean_sd(&e);
    // Errors are shown in thousands: the whole height of the chart is 500.
    let k = |v: f32| n0(v * 500.0);
    if s.n == 1 && !s.hands {
        for f in 0..5 {
            let y = 28.0 + 50.0 * f as f32;
            let a = s.on(0.3 + 0.7 * f as f32, 0.6);
            for j in 0..5 {
                let test = j == f;
                s.fill(40.0 + 88.0 * j as f32, y, 80.0, 38.0, 7.0, dim(if test { ORANGE } else { TEAL }, if test { 0.9 } else { 0.3 } * a));
            }
            s.arrow((488.0, y + 19.0), (528.0, y + 19.0), a, 2.0, white(0.5));
            s.mono(574.0, y + 19.0, 80.0, &k(e[f]), 18.0, dim(ORANGE, a));
        }
        s.txt(150.0, 284.0, 200.0, &tr("teaches"), 14.0, c(TEAL));
        s.txt(370.0, 284.0, 200.0, &tr("tests"), 14.0, c(ORANGE));
        s.txt(574.0, 284.0, 110.0, &tr("error"), 14.0, c(MUTED));
        return;
    }
    if s.n == 2 && !s.hands {
        let at = |v: f32| 60.0 + (v * 500.0 / 100.0).min(1.0) * 520.0;
        s.line((60.0, 170.0), (580.0, 170.0), 1.6, white(0.35));
        for i in 0..=5 {
            s.mono(60.0 + 104.0 * i as f32, 190.0, 60.0, &(i * 20).to_string(), 13.5, c(MUTED));
        }
        let b = s.on(2.2, 0.8);
        s.fill(at(m - sd), 104.0, (at(m + sd) - at(m - sd)) * b, 66.0, 8.0, dim(GOLD, 0.2));
        for (i, v) in e.iter().enumerate() {
            let a = s.on(0.3 + 0.3 * i as f32, 0.5);
            s.dot(at(*v), lerp(60.0, 152.0, a), 9.0, dim(ORANGE, a));
        }
        s.line((at(m), 92.0), (at(m), 170.0), 3.0, dim(GOLD, s.on(1.8, 0.5)));
        s.txt(at(m).clamp(200.0, 440.0), 70.0, 360.0, &trf("error {} ± {}", &[&k(m), &k(sd)]), 20.0, dim(GOLD, b));
        s.txt(320.0, 226.0, 500.0, &tr("five scores, one honest answer"), 15.0, dim(MUTED, s.on(3.0, 0.6)));
        return;
    }
    let f = if s.hands {
        let f = s.v[0].round().clamp(0.0, 4.0) as usize;
        s.pick(0, 1, &tr("Test part"), &(f + 1).to_string(), 4)
    } else {
        // Two draws, one lucky and one not.
        let far = (0..5).max_by(|a, b| e[*a].total_cmp(&e[*b])).unwrap_or(0);
        let near = (0..5).min_by(|a, b| e[*a].total_cmp(&e[*b])).unwrap_or(0);
        if s.t > 3.4 { far } else { near }
    };
    let (line, err) = fold(&p, f);
    let (x, y, w, h) = (56.0, 14.0, 340.0, 232.0);
    s.axes(x, y, w, h);
    let at = |u: f32, v: f32| (x + u * w, y + h - v.clamp(0.0, 1.0) * h);
    s.line(at(0.0, line.0), at(1.0, line.0 + line.1), 2.8, c(GOLD));
    for (i, q) in p.iter().enumerate() {
        let test = part(i) == f;
        if test {
            s.line(at(q.0, q.1), at(q.0, line.0 + line.1 * q.0), 2.2, dim(PINK, 0.85));
        }
        let q = at(q.0, q.1);
        s.dot(q.0, q.1, if test { 7.5 } else { 5.0 }, dim(if test { ORANGE } else { TEAL }, if test { 1.0 } else { 0.7 }));
    }
    s.txt(x + w / 2.0, 268.0, 220.0, &tr("size"), 14.0, c(MUTED));
    s.txt(28.0, 20.0, 52.0, &tr("price"), 13.0, c(MUTED));
    if s.hands {
        for (i, v) in e.iter().enumerate() {
            let bh = (v * 500.0 / 90.0).min(1.0) * 150.0;
            let bx = 432.0 + 38.0 * i as f32;
            s.fill(bx, 214.0 - bh, 28.0, bh, 5.0, dim(ORANGE, if i == f { 1.0 } else { 0.35 }));
            s.mono(bx + 14.0, 228.0, 38.0, &k(*v), 14.0, c(if i == f { INK } else { MUTED }));
        }
        let my = 214.0 - (m * 500.0 / 90.0).min(1.0) * 150.0;
        s.dashed((426.0, my), (620.0, my), c(GOLD));
        s.txt(524.0, 252.0, 190.0, &tr("error of each part"), 14.0, c(MUTED));
        s.txt(524.0, 24.0, 190.0, &trf("mean {}", &[&k(m)]), 16.0, c(GOLD));
    } else {
        s.txt(520.0, 92.0, 200.0, &tr("error in the test"), 16.0, c(MUTED));
        s.mono(520.0, 142.0, 160.0, &k(err), 46.0, c(ORANGE));
        s.txt(520.0, 200.0, 200.0, &if s.t > 3.4 { tr("another draw") } else { tr("one draw") }, 16.0, c(INK));
    }
    s.result = trf("Error in part {}: {}. Mean of all five: {} ± {}", &[&(f + 1), &k(err), &k(m), &k(sd)]);
}

/// Errors on the 70 known and on 140 new points for depths 1 to 9.
fn depths() -> Vec<(f32, f32)> {
    let (p, new) = (wavy_kinds(70, 182, true), wavy_kinds(140, 240, true));
    (1..=9).map(|d| {
        let t = [one_tree(&p, d)];
        (1.0 - right_of(&t, &p) as f32 / 70.0, 1.0 - right_of(&t, &new) as f32 / 140.0)
    }).collect()
}

fn tuning(s: &mut Stage) {
    if s.n == 0 && !s.hands {
        // Many small knobs turn by themselves, two big ones wait for you.
        for i in 0..40u32 {
            let (x, y) = (48.0 + (i % 8) as f32 * 37.0, 60.0 + (i / 8) as f32 * 40.0);
            let end = hash01(i, 8) * 5.0 - 2.5;
            let g = lerp(hash01(i, 6) * 5.0 - 2.5, end, s.on(0.3 + 0.03 * i as f32, 2.2)) + 0.12 * (s.t * 2.0 + i as f32).sin();
            s.dot(x, y, 14.0, dim(BLUE, 0.3));
            s.line((x, y), (x + 11.0 * g.sin(), y - 11.0 * g.cos()), 2.4, c(BLUE));
        }
        s.txt(178.0, 268.0, 290.0, &tr("found by training"), 16.0, c(BLUE));
        for i in 0..2 {
            let y = 86.0 + 106.0 * i as f32;
            let a = s.on(1.8 + 0.6 * i as f32, 0.6);
            let g = [0.9, -0.7][i] * s.on(2.6 + 0.8 * i as f32, 0.8);
            s.dot(480.0, y, 42.0, dim(GOLD, 0.2 * a));
            s.ring(480.0, y, 42.0, 2.6, dim(GOLD, a));
            s.line((480.0, y), (480.0 + 32.0 * g.sin(), y - 32.0 * g.cos()), 4.5, dim(GOLD, a));
        }
        s.txt(480.0, 268.0, 270.0, &tr("chosen by you"), 16.0, dim(GOLD, s.on(1.8, 0.6)));
        return;
    }
    if s.n == 2 && !s.hands {
        // Along x the setting that matters, along y one that hardly does.
        let good = |u: f32| (-(u - 0.63f32).powi(2) / 0.012).exp();
        for g in 0..2 {
            let x = 50.0 + 300.0 * g as f32;
            let (y, w) = (86.0, 180.0);
            let p = s.plot(x, 24.0, 240.0, 54.0, |u| 0.06 + 0.9 * good(u));
            s.under(&p, 78.0, dim(TEAL, 0.2));
            s.poly(&p, 2.0, c(TEAL));
            s.frame(x, y, 240.0, w, 6.0, white(0.18));
            let mut top = 0.0f32;
            for i in 0..9u32 {
                let a = s.on(0.5 + 1.6 * g as f32 + 0.15 * i as f32, 0.4);
                let (u, v) = if g == 0 { ((i % 3) as f32 * 0.33 + 0.17, (i / 3) as f32 * 0.33 + 0.17) } else { ((i as f32 + 0.15 + 0.7 * hash01(i, 31)) / 9.0, 0.08 + 0.84 * hash01(i, 34)) };
                top = top.max(good(u));
                let q = (x + u * 240.0, y + v * w);
                s.line((q.0, q.1), (q.0, 78.0 - (0.06 + 0.9 * good(u)) * 54.0), 1.0, dim(GOLD, 0.35 * a));
                s.dot(q.0, q.1, 6.5, dim(GOLD, a));
                s.dot(q.0, 78.0 - (0.06 + 0.9 * good(u)) * 54.0, 4.0, dim(ORANGE, a));
            }
            s.txt(x + 120.0, 284.0, 270.0, &if g == 0 { tr("a grid: 3 values tried") } else { tr("random: 9 values tried") }, 15.0, c(if g == 0 { MUTED } else { GOLD }));
        }
        return;
    }
    let d = depths();
    let best = (0..9).min_by(|a, b| d[*a].1.total_cmp(&d[*b].1)).unwrap_or(0);
    let i = if s.hands { s.pick(0, 1, &tr("Depth"), &n0(s.v[0] + 1.0), 8) } else { seconds_step(s, 0.6, 0.45, 8) };
    let (x, y, w, h) = if s.hands { (330.0, 22.0, 286.0, 210.0) } else { (76.0, 22.0, 500.0, 210.0) };
    s.axes(x, y, w, h);
    let at = |i: usize, v: f32| (x + (i as f32 + 0.5) / 9.0 * w, y + h - v / 0.4 * h);
    for (col, new) in [(TEAL, false), (PINK, true)] {
        let p: Vec<(f32, f32)> = (0..9).map(|j| at(j, if new { d[j].1 } else { d[j].0 })).collect();
        let upto = if s.hands { 8 } else { i };
        s.poly(&p[..=upto], 2.8, c(col));
        for q in &p[..=upto] {
            s.dot(q.0, q.1, 4.6, c(col));
        }
        s.ring(p[i].0, p[i].1, 9.0, 2.0, c(col));
    }
    for j in 0..9 {
        s.mono(at(j, 0.0).0, y + h + 14.0, w / 9.0, &(j + 1).to_string(), 13.0, c(if j == i { INK } else { MUTED }));
    }
    s.txt(x + w / 2.0, y + h + 38.0, 240.0, &tr("depth of the tree"), 14.0, c(MUTED));
    s.txt(x + w - 74.0, y + 16.0, 146.0, &tr("new points"), 14.0, c(PINK));
    s.txt(x + w - 74.0, y + h - 66.0, 146.0, &tr("training"), 14.0, c(TEAL));
    if s.hands {
        let p = wavy_kinds(70, 182, true);
        land(s, &[one_tree(&p, i + 1)], 16.0, 22.0, 270.0, 240.0, 36, 32, 1.0);
        kinds_on(s, &p, 16.0, 22.0, 270.0, 240.0, 4.4, 1.0);
    } else if i == 8 {
        let q = at(best, d[best].1);
        s.dashed((q.0, q.1 + 10.0), (q.0, y + h), dim(GOLD, s.on(5.0, 0.5)));
        s.ring(q.0, q.1, 13.0 + 2.0 * s.beat(1.5), 2.4, dim(GOLD, s.on(5.0, 0.5)));
    }
    s.result = trf("Wrong on known points {}, on new points {}", &[&pct(d[i].0), &pct(d[i].1)]);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_told_numbers_are_true() {
        for y in FOUR_Y {
            let (m, sd) = calc::mean_sd(&y);
            assert!((m - 7.5).abs() < 0.01 && (sd - 1.94).abs() < 0.01, "{m} {sd}");
        }
        assert_eq!((nearest(0.0), nearest(1.0)), (1, 2));
        let v = sheets();
        let cut = |i: usize| best_cut(&v.iter().map(|p| ([p.0, p.1, p.0 * p.1][i], p.2)).collect::<Vec<_>>()).1;
        println!("features {} {} {} of {}", cut(0), cut(1), cut(2), v.len());
        assert!(cut(2) == v.len() && cut(0) < v.len() && cut(1) < v.len());
        // Weight 1 at 1% finds few; weight 60 finds many.
        let (a, b) = (rare(0.01, 1.0), rare(0.01, 60.0));
        println!("rare {a:?} {b:?}");
        assert!(a.2 < 0.4 && b.2 > 0.8 && a.1 > 0.98);
        let c = best_cut(&patients(0)).0;
        println!("patients cut {c}: {:?}", [0, 1].map(|g| patients(g).iter().filter(|p| p.1 && p.0 > c).count()));
        assert!([0, 1].iter().all(|g| (7..10).contains(&patients(*g).iter().filter(|p| p.1 && p.0 > c).count())), "without the leak some are missed");
        let w = widest();
        println!("street {w} {:?}", street(w));
        let p = wavy_kinds(70, 182, true);
        let new = wavy_kinds(300, 200, false);
        let f: Vec<_> = (0..25).map(|k| wood(&p, k)).collect();
        let r: Vec<usize> = (1..=25).map(|n| right_of(&f[..n], &new)).collect();
        println!("forest {r:?}");
        assert!(r[24] > r[0]);
        println!("depths {:?}", depths());
        let b = boost(&bent(), 12);
        println!("boost {:?}", b.iter().map(|g| bent().iter().zip(g).map(|(q, v)| (q.1 - v).abs()).sum::<f32>() / 16.0).collect::<Vec<_>>());
        let e: Vec<f32> = (0..5).map(|f| fold(&flats(), f).1 * 500.0).collect();
        println!("folds {e:?} {:?}", (0..20).map(part).collect::<Vec<_>>());
        for f in 0..5 {
            assert_eq!((0..20).filter(|i| part(*i) == f).count(), 4);
        }
        let low = (1..30).flat_map(|k| (0..100).map(move |m| (exam_loss(k as f32 * 0.1, m as f32 * 0.1), k, m))).min_by(|a, b| a.0.total_cmp(&b.0));
        println!("exam {low:?} pca {:?}", (0..18).map(|i| kept(&bodies(), i as f32 * 10.0)).collect::<Vec<_>>());
    }
}
