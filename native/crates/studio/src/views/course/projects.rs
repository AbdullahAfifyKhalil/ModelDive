//! Projects: real work from the first model to one that answers over the network. Each step is done
//! in the app's own views, and the app looks at what really happened (`crate::journal`, the open
//! model, the files written) before it ticks the step. A slim strip over every view carries the
//! project that is on.

use std::cell::{Cell, RefCell};
use std::path::Path;

use super::practice::read_number;
use crate::journal;
use crate::lang::{mark, tr, trf};
use crate::settings::Settings;
use crate::workspace::Target;
use crate::Ctx;
use modeldive_core::{obj, Json};
use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::{id, ButtonKind, Cursor, Font, Ui};

/// How the app knows that a step is done.
pub enum Check {
    /// The view was on the screen for a few seconds, with a model open where it needs one.
    Look,
    /// Something true about the app and what happened since the project began.
    Real(fn(&Ctx, &[Json]) -> bool),
    /// A number read off the screen; the app knows it too. Second: how far off it may be (share).
    Number(fn(&Ctx, &[Json]) -> Option<f64>, f64),
}

pub struct Step {
    pub title: &'static str,
    pub how: &'static str,
    pub view: &'static str,
    /// An action of the view to do on arrival.
    go: fn() -> Option<(String, Json)>,
    pub check: Check,
}

pub struct Project {
    pub id: &'static str,
    pub title: &'static str,
    pub about: &'static str,
    /// Lessons that help, by id.
    pub learn: &'static [&'static str],
    pub steps: &'static [Step],
}

fn nothing() -> Option<(String, Json)> {
    None
}
/// Open one of the practice files in the view.
fn file(name: &str) -> Option<(String, Json)> {
    let p = crate::practice_data::path(name).ok()?;
    Some(("open".into(), obj! { "path" => p.to_string_lossy().to_string() }))
}
fn recipe(model: &str, name: &str) -> Option<(String, Json)> {
    let p = crate::practice_data::path(name).ok()?;
    // Enough for a good first result in a minute or two on a laptop.
    let mut r = obj! { "model" => model, "dataset" => p.to_string_lossy().to_string() };
    let set: &[(&str, f64)] = match model {
        "mlp" if name == "sales.csv" => &[("lr", 0.005), ("batch", 32.0), ("epochs", 60.0), ("warmup", 20.0)],
        "mlp" => &[("lr", 0.01), ("batch", 16.0), ("epochs", 40.0), ("warmup", 10.0)],
        _ => &[("lr", 0.003), ("batch", 16.0), ("epochs", 8.0), ("max_steps", 400.0), ("seq_len", 128.0), ("warmup", 20.0)],
    };
    for (k, v) in set {
        r.insert(*k, *v);
    }
    if name == "sales.csv" {
        r.insert("label", "sales");
    }
    Some(("recipe".into(), r))
}
/// Open an exercise of the Code lab.
fn task(id: &str) -> Option<(String, Json)> {
    Some(("exercise".into(), obj! { "id" => id }))
}
fn solved(seen: &[Json], id: &str) -> bool {
    of(seen, journal::CODE_SOLVED).any(|e| s(e, "id") == id)
}
fn tab(t: &str) -> Option<(String, Json)> {
    Some(("tab".into(), obj! { "tab" => t }))
}

// ---- what happened ----

fn s<'a>(e: &'a Json, k: &str) -> &'a str {
    e.get(k).and_then(Json::as_str).unwrap_or("")
}
fn n(e: &Json, k: &str) -> Option<f64> {
    e.get(k).and_then(Json::as_f64)
}
fn of<'a>(seen: &'a [Json], kind: &'a str) -> impl DoubleEndedIterator<Item = &'a Json> {
    seen.iter().filter(move |e| s(e, "kind") == kind)
}
fn practice(path: &str, name: &str) -> bool {
    crate::practice_data::of(Path::new(path)).is_some_and(|p| p.name == name)
}
fn own(path: &str) -> bool {
    !path.is_empty() && crate::practice_data::of(Path::new(path)).is_none()
}
/// A finished run that learned something.
fn trained<'a>(seen: &'a [Json], tasks: &'a [&'a str]) -> impl DoubleEndedIterator<Item = &'a Json> {
    of(seen, journal::TRAINED).filter(move |e| tasks.contains(&s(e, "task")) && n(e, "steps").is_some_and(|k| k >= 1.0))
}
const TUNES: [&str; 5] = ["lora", "qlora", "dpo", "simpo", "orpo"];

/// Is the open model the one in (or under) this place?
fn open_is(ctx: &Ctx, place: &str) -> bool {
    ctx.model.as_ref().is_some_and(|m| !place.is_empty() && (m.path.starts_with(place) || Path::new(place).starts_with(&m.path)))
}
fn text_model(ctx: &Ctx) -> bool {
    ctx.model.as_ref().is_some_and(|m| m.kind == crate::ModelKind::TextGeneration)
}
fn answers(seen: &[Json]) -> usize {
    of(seen, journal::SERVED).filter(|e| n(e, "status") == Some(200.0) && (s(e, "route").contains("completions") || s(e, "route").contains("responses") || s(e, "route").contains("messages"))).count()
}
/// Rows of a table that repeat an earlier one, and rows with a hole.
fn flaws(path: &str) -> Option<(usize, usize, usize)> {
    let f = modeldive_core::datatk::frame::read(Path::new(path), 100_000, &|_, _| true).ok()?;
    let rows = f.to_rows(f.rows());
    let mut seen = std::collections::HashSet::new();
    let (mut twice, mut holes) = (0, 0);
    for r in &rows {
        twice += usize::from(!seen.insert(r.to_compact()));
        holes += usize::from(r.as_object().is_some_and(|o| o.iter().any(|(_, v)| match v {
            Json::Null => true,
            v => v.as_str().is_some_and(|t| t.trim().is_empty() || t.trim().eq_ignore_ascii_case("n/a")),
        })));
    }
    Some((rows.len(), twice, holes))
}
fn messy() -> Option<(usize, usize, usize)> {
    flaws(&crate::practice_data::path("messy.csv").ok()?.to_string_lossy())
}
fn small(seen: &[Json]) -> impl DoubleEndedIterator<Item = &Json> {
    of(seen, journal::EXPORTED).filter(|e| s(e, "how") == "quantise" && Path::new(s(e, "path")).exists())
}
fn tests(seen: &[Json]) -> impl DoubleEndedIterator<Item = &Json> {
    of(seen, journal::EVALUATED).filter(|e| n(e, "score").is_some())
}

pub const PROJECTS: &[Project] = &[
    Project {
        id: "meet",
        title: mark("Look inside your first model"),
        about: mark("Open a real language model, find its parts, and watch it write a word."),
        learn: &["what-is-ai", "tokens", "looking-back"],
        steps: &[
            Step { title: mark("Open a language model"), how: mark("Open any text model you have. If you have none, choose the small demo model on the Models page. It comes with the app. It is a toy: every part works, but what it writes makes no sense."), view: "Models", go: nothing, check: Check::Real(|c, _| text_model(c)) },
            Step { title: mark("How many weights does it have?"), how: mark("The Overview calls them parameters. Type the number as you see it, for example 20K or 1.5M."), view: "Overview", go: nothing, check: Check::Number(|c, _| c.model.as_ref().and_then(|m| m.summary.get("params")).and_then(Json::as_f64), 0.06) },
            Step { title: mark("Walk through its layers"), how: mark("Under Logical layers you see the parts in their order: first words become numbers, then layer after layer passes its result on, and at the end the next word is chosen. Click a layer to see where it lies in the file."), view: "Architecture map", go: nothing, check: Check::Look },
            Step { title: mark("Watch it think"), how: mark("Type a sentence and press Go. You see every layer work until the next word is chosen."), view: "Live", go: nothing, check: Check::Look },
            Step { title: mark("See what looks at what"), how: mark("Bright cells show which earlier words the model uses for each word. If the page says there is no attention, your model works in another way: open the small demo model to see it."), view: "Attention", go: nothing, check: Check::Look },
        ],
    },
    Project {
        id: "program",
        title: mark("Write your first programs"),
        about: mark("Five small programs in Python, from one line to a word counter. Nothing to install."),
        learn: &["py-first", "py-if", "py-for", "py-function"],
        steps: &[
            Step { title: mark("Say hello"), how: mark("Write two lines, press Run to see what they print, then press Check."), view: "Code lab", go: || task("hello"), check: Check::Real(|_, e| solved(e, "hello")) },
            Step { title: mark("Repair a broken program"), how: mark("Everyone gets errors, all the time. Read the red box: it names the line and says what to do."), view: "Code lab", go: || task("repair"), check: Check::Real(|_, e| solved(e, "repair")) },
            Step { title: mark("Let a loop do the work"), how: mark("A hundred additions in three lines. Look at Step by step to see the loop turn."), view: "Code lab", go: || task("sum-to"), check: Check::Real(|_, e| solved(e, "sum-to")) },
            Step { title: mark("Count the words of a text"), how: mark("This is how every language model begins: which words are there, and how often?"), view: "Code lab", go: || task("count-words"), check: Check::Real(|_, e| solved(e, "count-words")) },
            Step { title: mark("Write a function that judges a model"), how: mark("It compares what a model said with the truth. You will meet this number on every page about tests."), view: "Code lab", go: || task("accuracy"), check: Check::Real(|_, e| solved(e, "accuracy")) },
        ],
    },
    Project {
        id: "clean",
        title: mark("Clean a messy table"),
        about: mark("Real data is never tidy. Find the holes and the doubles, and repair them."),
        learn: &["look-first", "missing", "outliers"],
        steps: &[
            Step { title: mark("Open the messy table"), how: mark("It is a small table of flowers with mistakes in it. The button opens it for you."), view: "Datasets", go: || file("messy.csv"), check: Check::Real(|_, e| of(e, journal::DATASET_OPENED).any(|d| practice(s(d, "path"), "messy.csv"))) },
            Step { title: mark("How many rows does it have?"), how: mark("Read it above the table and type the number."), view: "Datasets", go: nothing, check: Check::Number(|_, _| messy().map(|m| m.0 as f64), 0.0) },
            Step { title: mark("How many rows are doubles?"), how: mark("Data prep counts rows that repeat an earlier one. Read it above the table and type the number."), view: "Data prep", go: || file("messy.csv"), check: Check::Number(|_, _| messy().map(|m| m.1 as f64), 0.0) },
            Step { title: mark("Repair it and save a clean copy"), how: mark("On the Clean and change tab add Remove repeated rows, then Drop rows with empty cells. On the Recipe tab type a file name that ends in .csv and press Run. The app opens your file and checks it."), view: "Data prep", go: || tab("steps"), check: Check::Real(|_, e| of(e, journal::DATASET_CLEANED).any(|d| practice(s(d, "from"), "messy.csv") && flaws(s(d, "path")).is_some_and(|f| f.0 >= 40 && f.1 == 0 && f.2 == 0))) },
        ],
    },
    Project {
        id: "flowers",
        title: mark("Teach a model to name flowers"),
        about: mark("Train your first own model on a table, make it better, and use it."),
        learn: &["learning", "splits", "loss-curves"],
        steps: &[
            Step { title: mark("Look at the data first"), how: mark("Three sizes, the number of leaves, and the name of the flower. The name is what the model must learn."), view: "Datasets", go: || file("flowers.csv"), check: Check::Real(|_, e| of(e, journal::DATASET_OPENED).any(|d| practice(s(d, "path"), "flowers.csv"))) },
            Step { title: mark("Train"), how: mark("The recipe is filled in. Press Start Training and watch the loss go down."), view: "Train", go: || recipe("mlp", "flowers.csv"), check: Check::Real(|_, e| trained(e, &["classify"]).any(|r| practice(s(r, "dataset"), "flowers.csv"))) },
            Step { title: mark("Reach 85 of 100"), how: mark("If it is right less often, change one thing and train again: more epochs, or another learning rate."), view: "Train", go: || tab("recipe"), check: Check::Real(|_, e| trained(e, &["classify"]).any(|r| practice(s(r, "dataset"), "flowers.csv") && n(r, "accuracy").is_some_and(|a| a >= 0.85))) },
            Step { title: mark("Open what you made"), how: mark("Press Open this model. It is a real model file, as any other."), view: "Train", go: || tab("training"), check: Check::Real(|c, e| trained(e, &["classify"]).any(|r| open_is(c, s(r, "folder")) || open_is(c, s(r, "checkpoint")))) },
            Step { title: mark("Watch it decide"), how: mark("Give it the sizes of a flower and see the numbers run through your own network."), view: "Live", go: nothing, check: Check::Look },
        ],
    },
    Project {
        id: "sales",
        title: mark("Predict tomorrow's sales"),
        about: mark("Predict a number instead of a name, and be better than the simplest rule."),
        learn: &["forecast", "season", "lags"],
        steps: &[
            Step { title: mark("Look at the bakery's days"), how: mark("Each row is one day: the weekday, how warm it was, whether there was an offer, the sales of yesterday and of a week ago. The last column is what to predict."), view: "Datasets", go: || file("sales.csv"), check: Check::Real(|_, e| of(e, journal::DATASET_OPENED).any(|d| practice(s(d, "path"), "sales.csv"))) },
            Step { title: mark("Measure the simplest rule"), how: mark("Tomorrow is like today: that costs nothing. A model is worth its work only if it misses by less. Write the program that measures it."), view: "Code lab", go: || task("beat-yesterday"), check: Check::Real(|_, e| solved(e, "beat-yesterday")) },
            Step { title: mark("Train on the table"), how: mark("The recipe is filled in, with sales as the column to predict. Press Start Training. A loss of 1 is no better than always saying the average, 0 is perfect."), view: "Train", go: || recipe("mlp", "sales.csv"), check: Check::Real(|_, e| trained(e, &["regress"]).any(|r| practice(s(r, "dataset"), "sales.csv"))) },
            Step { title: mark("Get the loss below 0.2"), how: mark("The rule same as a week ago reaches about 0.45 here. If you are not below 0.2, change one thing and train again: more epochs, or another learning rate."), view: "Train", go: || tab("recipe"), check: Check::Real(|_, e| trained(e, &["regress"]).any(|r| practice(s(r, "dataset"), "sales.csv") && n(r, "val_loss").is_some_and(|l| l < 0.2))) },
            Step { title: mark("Open it"), how: mark("Press Open this model when the run is over."), view: "Train", go: || tab("training"), check: Check::Real(|c, e| trained(e, &["regress"]).any(|r| open_is(c, s(r, "folder")) || open_is(c, s(r, "checkpoint")))) },
            Step { title: mark("Ask it about a day"), how: mark("Put in a warm Saturday with an offer, then a cold Tuesday without one. Does the answer change the way you expect?"), view: "Live", go: nothing, check: Check::Look },
        ],
    },
    Project {
        id: "writer",
        title: mark("Build a language model from nothing"),
        about: mark("Start with random numbers and end with a small model that writes simple stories."),
        learn: &["bpe", "train-own", "stuck"],
        steps: &[
            Step { title: mark("Read what it will read"), how: mark("Simple short stories. A small model can learn only what is simple and comes often."), view: "Datasets", go: || file("stories.txt"), check: Check::Real(|_, e| of(e, journal::DATASET_OPENED).any(|d| practice(s(d, "path"), "stories.txt"))) },
            Step { title: mark("Train it"), how: mark("The recipe is filled in. Start, and read the samples: first noise, then words, then sentences."), view: "Train", go: || recipe("decoder", "stories.txt"), check: Check::Real(|_, e| trained(e, &["language"]).any(|r| practice(s(r, "dataset"), "stories.txt"))) },
            Step { title: mark("Open your model"), how: mark("Press Open this model when the run is over."), view: "Train", go: || tab("training"), check: Check::Real(|c, e| trained(e, &["language"]).any(|r| open_is(c, s(r, "folder")))) },
            Step { title: mark("Let it write"), how: mark("Begin a story as in the training text, and let it go on."), view: "Live", go: nothing, check: Check::Look },
            Step { title: mark("How many weights did you train?"), how: mark("The Overview calls them parameters. Compare: a big model has many billions."), view: "Overview", go: nothing, check: Check::Number(|c, _| c.model.as_ref().and_then(|m| m.summary.get("params")).and_then(Json::as_f64), 0.06) },
        ],
    },
    Project {
        id: "tune",
        title: mark("Make a model answer your way"),
        about: mark("Fine-tune an open model with a small adapter, compare, and save the result."),
        learn: &["finetuning", "lora"],
        steps: &[
            Step { title: mark("Open a small language model"), how: mark("Choose one that can chat and is small enough for your computer. The demo model works for practice, but it cannot really talk."), view: "Models", go: nothing, check: Check::Real(|c, _| text_model(c)) },
            Step { title: mark("Read the examples"), how: mark("120 questions with answers in one style. Every answer ends with a sentence that starts with Remember."), view: "Datasets", go: || file("chat.jsonl"), check: Check::Real(|_, e| of(e, journal::DATASET_OPENED).any(|d| practice(s(d, "path"), "chat.jsonl"))) },
            Step { title: mark("Fine-tune it"), how: mark("Choose the practice data Questions and answers, then press Start. Only the small adapter is trained."), view: "Train", go: || tab("finetune"), check: Check::Real(|_, e| trained(e, &TUNES).next().is_some()) },
            Step { title: mark("Merge and save"), how: mark("Compare the answers before and after. Then press Export merged model."), view: "Train", go: || tab("finetune"), check: Check::Real(|_, e| of(e, journal::EXPORTED).any(|x| s(x, "how") == "merge" && Path::new(s(x, "path")).exists())) },
        ],
    },
    Project {
        id: "judge",
        title: mark("Give a model a fair test"),
        about: mark("Run a quiz, compare the score with plain guessing, and read the mistakes."),
        learn: &["benchmarks", "plan-model", "splits"],
        steps: &[
            Step { title: mark("Open a language model"), how: mark("Any text model on your computer will do."), view: "Models", go: nothing, check: Check::Real(|c, _| text_model(c)) },
            Step { title: mark("What does guessing get?"), how: mark("Every question has three possible answers. How many percent does someone get who only guesses?"), view: "Eval", go: nothing, check: Check::Number(|_, _| Some(100.0 / 3.0), 0.02) },
            Step { title: mark("Run the quiz"), how: mark("Choose the practice data Quiz and press Run."), view: "Eval", go: nothing, check: Check::Real(|_, e| tests(e).any(|t| practice(s(t, "set"), "eval.jsonl"))) },
            Step { title: mark("Read the mistakes"), how: mark("The score says how often it fails. The mistakes say why."), view: "Failures", go: nothing, check: Check::Look },
            Step { title: mark("Test a second model"), how: mark("Open another model and run the same quiz. Now you can say which one is better."), view: "Eval", go: nothing, check: Check::Real(|_, e| {
                let mut m: Vec<&str> = tests(e).filter(|t| practice(s(t, "set"), "eval.jsonl")).map(|t| s(t, "model")).collect();
                m.sort_unstable();
                m.dedup();
                m.len() >= 2
            }) },
        ],
    },
    Project {
        id: "pages",
        title: mark("Answer from your own pages"),
        about: mark("Build a small search in three programs, then let a model answer from the page it finds."),
        learn: &["rag", "chunks", "vector-search", "rag-test"],
        steps: &[
            Step { title: mark("Score a page"), how: mark("Count how many words of the question a page shares. That is already a search, only not a good one."), view: "Code lab", go: || task("overlap"), check: Check::Real(|_, e| solved(e, "overlap")) },
            Step { title: mark("Give rare words more weight"), how: mark("The word the is on every page and says nothing. A word that stands on one page only says a lot."), view: "Code lab", go: || task("rare-words"), check: Check::Real(|_, e| solved(e, "rare-words")) },
            Step { title: mark("Find the right page"), how: mark("Put both together: one score for every page, and the best one wins."), view: "Code lab", go: || task("search"), check: Check::Real(|_, e| solved(e, "search")) },
            Step { title: mark("Open a language model"), how: mark("One that can chat gives real answers. The small demo model works for the steps, but it cannot really talk."), view: "Models", go: nothing, check: Check::Real(|c, _| text_model(c)) },
            Step { title: mark("Let it answer from the page"), how: mark("Write: Answer only from this text. Paste the page you found, then ask. Ask also something that is not on the page: does it admit that?"), view: "Chat", go: nothing, check: Check::Look },
        ],
    },
    Project {
        id: "helper",
        title: mark("Build a helper that uses tools"),
        about: mark("Write the loop behind every AI agent yourself, then watch a real one at work."),
        learn: &["agents", "tool-call", "planning", "limits"],
        steps: &[
            Step { title: mark("Call a tool by its name"), how: mark("The model writes a name and some values. Your program finds the function and runs it."), view: "Code lab", go: || task("one-tool"), check: Check::Real(|_, e| solved(e, "one-tool")) },
            Step { title: mark("Let one result feed the next"), how: mark("Most work needs several steps, and each one builds on the one before."), view: "Code lab", go: || task("tool-chain"), check: Check::Real(|_, e| solved(e, "tool-chain")) },
            Step { title: mark("Set a limit"), how: mark("A helper that never gives up can cost a lot of money. Yours stops after ten steps."), view: "Code lab", go: || task("tool-limit"), check: Check::Real(|_, e| solved(e, "tool-limit")) },
            Step { title: mark("Watch a real one"), how: mark("This is a recorded run of a coding agent. Press Replay. Find the loop you wrote: the model asks, a tool answers, the model goes on."), view: "Agent lab", go: || Some(("source".into(), obj! { "run" => "sample:claude-code" })), check: Check::Look },
        ],
    },
    Project {
        id: "shrink",
        title: mark("Make a model small"),
        about: mark("Quantise a model, measure how much smaller it is, and see what it costs."),
        learn: &["quantising", "hardware", "export"],
        steps: &[
            Step { title: mark("Open a language model"), how: mark("Best is one with full numbers: a folder with safetensors files."), view: "Models", go: nothing, check: Check::Real(|c, _| text_model(c)) },
            Step { title: mark("Quantise it"), how: mark("Choose a smaller number format, such as Q8_0 or Q4_K_M, and write the new file."), view: "Convert", go: || tab("quantise"), check: Check::Real(|_, e| small(e).next().is_some()) },
            Step { title: mark("How many times smaller is it?"), how: mark("Divide the old size by the new size. The green line on the Convert page shows both."), view: "Convert", go: nothing, check: Check::Number(|_, e| small(e).next_back().map(|x| crate::util::model_bytes(Path::new(s(x, "from"))) as f64 / crate::util::model_bytes(Path::new(s(x, "path"))).max(1) as f64).filter(|v| *v > 0.0), 0.12) },
            Step { title: mark("Open the small one"), how: mark("Open the new file and check that it still answers well."), view: "Models", go: nothing, check: Check::Real(|c, e| small(e).any(|x| open_is(c, s(x, "path")))) },
            Step { title: mark("See how fast it is"), how: mark("Run the benchmark. Less to read for each token means more tokens in a second."), view: "Benchmark", go: nothing, check: Check::Look },
        ],
    },
    Project {
        id: "serve",
        title: mark("Put a model to work"),
        about: mark("Start a server on your computer, send it questions from a program, and watch the calls."),
        learn: &["code-call", "serve", "guardrails"],
        steps: &[
            Step { title: mark("Open a language model"), how: mark("The server answers with the model that is open."), view: "Models", go: nothing, check: Check::Real(|c, _| text_model(c)) },
            Step { title: mark("Turn the server on"), how: mark("It listens on your own computer only. Nobody outside can reach it."), view: "Serve", go: nothing, check: Check::Real(|c, _| c.server.is_some()) },
            Step { title: mark("Ask it from outside the app"), how: mark("Press Copy cURL, paste it into a terminal, and press Enter. The answer comes from your model."), view: "Serve", go: || tab("clients"), check: Check::Real(|_, e| answers(e) >= 1) },
            Step { title: mark("Use it three times and watch"), how: mark("Send more questions, or press Quick test. In Advanced mode the Calls tab lists each one with its time."), view: "Serve", go: || tab("calls"), check: Check::Real(|_, e| answers(e) >= 3) },
        ],
    },
    Project {
        id: "yours",
        title: mark("Your own project"),
        about: mark("The whole road with your own data: clean, train, test, use. This one is yours to show."),
        learn: &["plan-model", "leakage", "model-card", "improve"],
        steps: &[
            Step { title: mark("Bring your own data"), how: mark("Open a table or a text file of your own. 200 rows or more is a good start."), view: "Datasets", go: nothing, check: Check::Real(|_, e| of(e, journal::DATASET_OPENED).any(|d| own(s(d, "path")))) },
            Step { title: mark("Prepare it"), how: mark("Remove doubles, repair holes, and save the clean copy."), view: "Data prep", go: nothing, check: Check::Real(|_, e| of(e, journal::DATASET_CLEANED).any(|d| own(s(d, "from")) && Path::new(s(d, "path")).exists())) },
            Step { title: mark("Train on it"), how: mark("Start small. First beat the simplest rule, then make it bigger."), view: "Train", go: || tab("recipe"), check: Check::Real(|_, e| of(e, journal::TRAINED).any(|r| own(s(r, "dataset")) && n(r, "steps").is_some_and(|k| k >= 1.0))) },
            Step { title: mark("Improve it once"), how: mark("Change one thing, train again, and compare the two runs."), view: "Train", go: || tab("runs"), check: Check::Real(|_, e| of(e, journal::TRAINED).filter(|r| own(s(r, "dataset"))).count() >= 2) },
            Step { title: mark("Open it and use it"), how: mark("Open the better one. Give it new examples it has never seen."), view: "Train", go: || tab("training"), check: Check::Real(|c, e| of(e, journal::TRAINED).filter(|r| own(s(r, "dataset"))).any(|r| open_is(c, s(r, "folder")))) },
            Step { title: mark("Tell the truth about it"), how: mark("Read the model card and say what it is for, how well it does, and where it fails."), view: "Model card", go: nothing, check: Check::Look },
        ],
    },
];

pub fn find(id: &str) -> Option<&'static Project> {
    PROJECTS.iter().find(|p| p.id == id)
}

/// Every project with the step it is at, in the reader's language (for the headset).
pub fn list(set: &Settings) -> Json {
    Json::Array(PROJECTS.iter().map(|p| {
        let k = at(set, p).map_or(0, |a| a.0);
        let now = p.steps.get(k);
        obj! { "id" => p.id, "title" => tr(p.title), "about" => tr(p.about), "step" => k, "of" => p.steps.len(),
            "now" => now.map_or(String::new(), |x| tr(x.title)), "how" => now.map_or(String::new(), |x| tr(x.how)), "world" => now.and_then(|x| super::world_for(x.view)).map_or(Json::Null, Json::from) }
    }).collect())
}

// ---- where I am ----

/// Step reached (`steps.len()` = finished) and when the project began (ms); `None` = not begun.
pub fn at(set: &Settings, p: &Project) -> Option<(usize, i64)> {
    set.projects.iter().find_map(|l| {
        let mut f = l.split(':');
        (f.next() == Some(p.id)).then_some(())?;
        Some((f.next()?.parse::<usize>().ok()?.min(p.steps.len()), f.next()?.parse().ok()?))
    })
}
pub fn done(set: &Settings, p: &Project) -> bool {
    at(set, p).is_some_and(|a| a.0 == p.steps.len())
}
fn put(set: &mut Settings, p: &Project, step: usize, since: i64) {
    set.projects.retain(|l| l.split(':').next() != Some(p.id));
    set.projects.push(format!("{}:{step}:{since}", p.id));
}
/// Begin (or go on with) a project: its strip shows over every view.
pub fn begin(set: &mut Settings, p: &Project, afresh: bool) {
    if afresh || at(set, p).is_none() {
        put(set, p, 0, journal::now());
    }
    set.project_on = p.id.to_string();
}
fn on(set: &Settings) -> Option<(&'static Project, usize, i64)> {
    let p = find(&set.project_on)?;
    let (k, since) = at(set, p)?;
    Some((p, k, since))
}

/// What the strip knows between frames.
#[derive(Default)]
struct Mind {
    /// The view on the screen and since when.
    view: &'static str,
    since: f64,
    /// How long it has been there.
    long: f64,
    typed: String,
    wrong: bool,
    pressed: bool,
}
thread_local! {
    static MIND: RefCell<Mind> = RefCell::new(Mind::default());
    static LOOKED: Cell<Option<std::time::Instant>> = const { Cell::new(None) };
    /// When a step was last finished, and its title.
    static PASSED: Cell<Option<(std::time::Instant, &'static str)>> = const { Cell::new(None) };
}
/// Seconds on a view that count as having looked.
const LOOK: f64 = 6.0;

/// Called each frame: is the step that is on done?
pub fn follow(ctx: &mut Ctx) {
    if ctx.settings.project_on.is_empty() {
        return;
    }
    let now = std::time::Instant::now();
    let press = MIND.with(|m| std::mem::take(&mut m.borrow_mut().pressed));
    if !press && LOOKED.with(|l| l.get()).is_some_and(|l| now.duration_since(l).as_millis() < 900) {
        return;
    }
    LOOKED.with(|l| l.set(Some(now)));
    let Some((p, k, since)) = on(&ctx.settings) else { return };
    let Some(step) = p.steps.get(k) else { return };
    let ok = match &step.check {
        Check::Look => MIND.with(|m| same(m.borrow().view, step.view) && m.borrow().long >= LOOK),
        Check::Real(f) => f(ctx, &journal::since(since)),
        Check::Number(f, tol) => {
            press && {
                let typed = MIND.with(|m| m.borrow().typed.clone());
                let ok = f(ctx, &journal::since(since)).is_some_and(|want| fits(&typed, want, *tol));
                MIND.with(|m| m.borrow_mut().wrong = !ok);
                ok
            }
        }
    };
    if ok {
        put(&mut ctx.settings, p, k + 1, since);
        MIND.with(|m| *m.borrow_mut() = Mind::default());
        // Said in the strip itself, above the next step, where the eyes already are.
        PASSED.with(|l| l.set(Some((now, step.title))));
        modeldive_ui::wake();
    }
}
fn fits(typed: &str, want: f64, tol: f64) -> bool {
    let near = |v: f64| (v - want).abs() <= (tol * want.abs()).max(1e-6);
    // "20K", "1.5M", "7B", as the views write big numbers.
    let low = typed.trim().to_lowercase();
    for (mark, by) in [('k', 1e3), ('m', 1e6), ('b', 1e9)] {
        if let Some(v) = low.strip_suffix(mark).and_then(read_number) {
            return near(v * by);
        }
    }
    read_number(typed).is_some_and(near) || read_number(&typed.replace([',', '٬'], "")).is_some_and(near)
}

/// Plain networks have a live view of their own.
fn same(here: &str, wanted: &str) -> bool {
    here == wanted || (wanted == "Live" && here == "Live network")
}

/// Take the reader to a step's view.
fn go(ctx: &mut Ctx, step: &Step) {
    let ready = ctx.model.is_some() || !super::needs_model(step.view);
    if ready {
        ctx.open_in(step.view, Target { action: (step.go)(), ..Default::default() });
    } else {
        ctx.open_in("Models", Target::default());
    }
}

/// The strip of the project that is on, over the view `name`. Returns what is left for the view.
pub fn strip(ui: &mut Ui, ctx: &mut Ctx, area: Rect, name: &'static str) -> Rect {
    let Some((p, k, _)) = on(&ctx.settings) else { return area };
    if area.h < 260.0 || area.w < 300.0 || name == "Start here" {
        return area;
    }
    let now = ui.input.time;
    let here = MIND.with(|m| {
        let mut m = m.borrow_mut();
        if m.view != name {
            m.view = name;
            m.since = now;
        }
        m.long = now - m.since;
        m.long
    });
    let t = ui.theme.clone();
    let end = k >= p.steps.len();
    let step = p.steps.get(k);
    // For a few seconds the step just finished stands ticked off over the new one.
    let passed = PASSED.with(|l| l.get()).filter(|(at, _)| !end && at.elapsed().as_secs_f32() < 6.0).map(|(_, title)| title);
    if passed.is_some() {
        ui.wake_in(0.5);
    }
    let head = if let Some(done) = passed { format!("✓ {}", tr(done)) } else if end { trf("Project finished: {}", &[&tr(p.title)]) } else { trf("{} · step {} of {}", &[&tr(p.title), &(k + 1), &p.steps.len()]) };
    let title = step.map_or_else(|| tr("Well done. Choose the next project, or do this one with your own data."), |x| tr(x.title));
    let how = step.map_or(String::new(), |x| tr(x.how));
    let button = if end { Some(tr("All projects")) } else { step.filter(|x| !same(name, x.view)).map(|_| tr("Take me there")) };
    let number = step.is_some_and(|x| matches!(x.check, Check::Number(..)));
    let bw = button.as_ref().map_or(0.0, |b| ui.button_width(b) + 12.0);
    let check = tr("Check");
    let cw = if number { ui.button_width(&check) + 126.0 } else { 0.0 };
    let wide = area.w >= 620.0;
    let side = if wide { bw + cw } else { 0.0 };
    let tw = area.w - 24.0 - side - 30.0;
    let hh = if how.is_empty() { 0.0 } else { ui.paragraph_height(tw, &how, 12.0, Font::Regular) + 3.0 };
    let th = ui.paragraph_height(tw, &title, 13.5, Font::Bold);
    let below = if !wide && bw + cw > 0.0 { 40.0 } else { 0.0 };
    let h = 9.0 + 16.0 + th + 2.0 + hh + below + 9.0;
    let (top, rest) = area.take_top(h + 10.0);
    let r = Rect::new(top.x, top.y, top.w, h);
    let col = if end { t.good } else { t.series };
    ui.canvas.fill_round_rect(r, 10.0, col.with_alpha(if t.dark { 0.15 } else { 0.09 }));
    ui.canvas.stroke_round_rect(r, 10.0, 1.0, col.with_alpha(if t.dark { 0.4 } else { 0.3 }));
    let mut y = r.y + 9.0;
    let head = super::stage::fit(ui, &head, tw, 11.0);
    ui.label(ui.at(r, 12.0, tw, y, 15.0), &head, 11.0, if passed.is_some() { Font::Bold } else { Font::Medium }, if passed.is_some() || end { t.good } else { t.series_strong });
    y += 16.0;
    ui.paragraph(ui.at(r, 12.0, tw, y, th), &title, 13.5, Font::Bold, t.ink);
    y += th + 2.0;
    if !how.is_empty() {
        ui.paragraph(ui.at(r, 12.0, tw, y, hh), &how, 12.0, Font::Regular, t.ink2);
        y += hh;
    }
    // Close: the place in the project is kept.
    let x = ui.at(r, r.w - 28.0, 22.0, r.y + 6.0, 22.0);
    if ui.hover(x) {
        ui.canvas.fill_round_rect(x, 6.0, t.wash);
        ui.set_cursor(Cursor::Hand);
    }
    let (cx, cy, d) = (x.x + 11.0, x.y + 11.0, 3.5);
    ui.canvas.line(cx - d, cy - d, cx + d, cy + d, 1.4, t.ink2);
    ui.canvas.line(cx + d, cy - d, cx - d, cy + d, 1.4, t.ink2);
    let tip = tr("Put the project aside. Your place is kept in Start here, under Projects.");
    ui.tooltip(x, tip.clone());
    if ui.clicked(x) | ui.a11y_control(modeldive_ui::a11y::Role::Button, x, &tip, false) {
        ctx.settings.project_on.clear();
        return rest;
    }
    let by = if wide { r.y + (r.h - 30.0) / 2.0 + 4.0 } else { y + 5.0 };
    let mut bx = if wide { r.w - 34.0 - side } else { 12.0 };
    if number {
        let wid = id("project-number");
        let (mut typed, wrong) = MIND.with(|m| (m.borrow().typed.clone(), m.borrow().wrong));
        let enter = ui.state.focus == Some(wid) && ui.input.key(modeldive_ui::Key::Enter);
        let was = typed.clone();
        let f = ui.at(r, bx, 110.0, by, 30.0);
        ui.text_field(wid, f, &mut typed, &tr("Your answer"));
        if wrong && was == typed {
            ui.canvas.stroke_round_rect(f, 8.0, 1.6, t.critical);
            ui.tooltip(f, tr("Not yet. Look again."));
        }
        let press = ui.button(ui.at(r, bx + 116.0, cw - 126.0, by, 30.0), &check, ButtonKind::Primary);
        MIND.with(|m| {
            let mut m = m.borrow_mut();
            m.wrong &= was == typed;
            m.pressed = (press || enter) && !typed.trim().is_empty();
            m.typed = typed;
        });
        bx += cw;
    }
    if let Some(b) = &button {
        if ui.button(ui.at(r, bx, bw - 12.0, by, 30.0), b, if number { ButtonKind::Normal } else { ButtonKind::Primary }) {
            match step {
                Some(x) => go(ctx, x),
                None => {
                    ctx.settings.project_on.clear();
                    super::show_projects(ctx);
                }
            }
        }
    }
    if let (Some(x), false) = (step, end) {
        ui.wake_in(1.0);
        // Looking counts after a few seconds: a thin line fills up.
        if matches!(x.check, Check::Look) && same(name, x.view) {
            let w = (r.w - 24.0) * (here / LOOK).min(1.0) as f32;
            ui.canvas.fill_round_rect(ui.at(r, 12.0, w.max(1.0), r.bottom() - 4.0, 2.0), 1.0, t.good);
            ui.wake_in(0.1);
        }
    }
    rest
}

/// What the page asks for.
pub enum Ask {
    None,
    Lesson(&'static super::Lesson),
}

/// The page: every project, the open one with its steps.
#[derive(Default)]
pub struct Page {
    open: Option<&'static str>,
}
impl Page {
    pub fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, area: Rect) -> Ask {
        let t = ui.theme.clone();
        let mut ask = Ask::None;
        let mut leave: Option<&'static Step> = None;
        let current = self.open.or_else(|| find(&ctx.settings.project_on).map(|p| p.id));
        ui.scroll(id("course-projects"), area, |ui, a| {
            let w = a.w - 10.0;
            let mut y = a.y;
            let intro = tr("Work on something real. The app checks each step by looking at what you really did.");
            let h = ui.paragraph_height(w, &intro, 13.0, Font::Regular);
            ui.paragraph(ui.at(a, 0.0, w, y, h), &intro, 13.0, Font::Regular, t.ink2);
            y += h + 10.0;
            // The one that is open tells its steps at the top; the others are tiles below it.
            for (i, p) in PROJECTS.iter().enumerate().filter(|(_, p)| current == Some(p.id)) {
                let place = at(&ctx.settings, p);
                let k = place.map_or(0, |x| x.0);
                let open = true;
                let label = match place {
                    Some((k, _)) if k == p.steps.len() => tr("Once more"),
                    Some(_) => tr("Go on"),
                    None => tr("Start"),
                };
                let bw = ui.button_width(&label).max(84.0);
                let tw = w - 66.0 - bw - 14.0;
                let title = tr(p.title);
                let about = tr(p.about);
                let th = ui.paragraph_height(tw, &title, 14.5, Font::Bold);
                let ah = ui.paragraph_height(tw, &about, 12.5, Font::Regular);
                let head = (th + ah + 26.0).max(58.0);
                // The steps, when it is open.
                let sw = w - 78.0;
                let mut rows = Vec::new();
                let mut body = 0.0;
                if open {
                    for (j, x) in p.steps.iter().enumerate() {
                        let a = ui.paragraph_height(sw, &tr(x.title), 13.0, Font::Medium);
                        let b = if j == k { ui.paragraph_height(sw, &tr(x.how), 12.5, Font::Regular) + 3.0 } else { 0.0 };
                        rows.push((a, b));
                        body += a + b + 9.0;
                    }
                    body += 46.0;
                }
                let card = ui.at(a, 0.0, w, y, head + body);
                ui.canvas.fill_round_rect(card, 12.0, t.surface);
                ui.canvas.stroke_round_rect(card, 12.0, 1.0, if open { t.series.with_alpha(0.6) } else { t.border });
                let top = Rect::new(card.x, card.y, card.w, head);
                // The number, or a tick; around it how far.
                let c = ui.at(card, 14.0, 36.0, card.y + 12.0, 36.0);
                let (cx, cy) = (c.x + 18.0, c.y + 18.0);
                let share = k as f32 / p.steps.len() as f32;
                ui.canvas.fill_circle(cx, cy, 18.0, t.series.with_alpha(if t.dark { 0.2 } else { 0.12 }));
                if share > 0.0 {
                    let ring: Vec<(f32, f32)> = (0..=40).map(|q| {
                        let g = q as f32 / 40.0 * share * std::f32::consts::TAU - std::f32::consts::FRAC_PI_2;
                        (cx + 17.0 * g.cos(), cy + 17.0 * g.sin())
                    }).collect();
                    ui.canvas.polyline(&ring, 2.4, t.good);
                }
                if share >= 1.0 {
                    ui.canvas.polyline(&[(cx - 6.0, cy), (cx - 1.5, cy + 5.0), (cx + 7.0, cy - 5.5)], 2.4, t.good);
                } else {
                    ui.label_center(c, &(i + 1).to_string(), 15.0, Font::Bold, t.series_strong);
                }
                ui.paragraph(ui.at(card, 62.0, tw, card.y + 12.0, th), &title, 14.5, Font::Bold, t.ink);
                ui.paragraph(ui.at(card, 62.0, tw, card.y + 15.0 + th, ah), &about, 12.5, Font::Regular, t.ink2);
                let b = ui.at(card, w - bw - 14.0, bw, card.y + 14.0, 32.0);
                let kind = if open && share < 1.0 { ButtonKind::Primary } else { ButtonKind::Normal };
                if ui.button(b, &label, kind) {
                    begin(&mut ctx.settings, p, share >= 1.0);
                    self.open = Some(p.id);
                    leave = p.steps.get(at(&ctx.settings, p).map_or(0, |x| x.0));
                } else if ui.clicked(top) && !ui.hover(b) {
                    self.open = Some(if open { "" } else { p.id });
                }
                if ui.hover(top) && !ui.hover(b) {
                    ui.set_cursor(Cursor::Hand);
                }
                let mut sy = card.y + head;
                for (j, (th, hh)) in rows.iter().enumerate() {
                    let x = &p.steps[j];
                    let c = ui.at(card, 24.0, 16.0, sy + 1.0, 16.0);
                    let (cx, cy) = (c.x + 8.0, c.y + 8.0);
                    if j < k {
                        ui.canvas.fill_circle(cx, cy, 8.0, t.good);
                        ui.canvas.polyline(&[(cx - 3.5, cy), (cx - 1.0, cy + 2.8), (cx + 4.0, cy - 3.2)], 1.7, Color::WHITE);
                    } else {
                        ui.canvas.stroke_round_rect(c, 8.0, 1.4, if j == k { t.series } else { t.border });
                    }
                    ui.paragraph(ui.at(card, 62.0, sw, sy, *th), &tr(x.title), 13.0, Font::Medium, if j <= k { t.ink } else { t.ink2 });
                    if j == k {
                        ui.paragraph(ui.at(card, 62.0, sw, sy + th + 3.0, *hh), &tr(x.how), 12.5, Font::Regular, t.ink2);
                    }
                    sy += th + hh + 9.0;
                }
                if open {
                    // Lessons that help, as many as fit.
                    let mut bx = 62.0;
                    let first = tr("Learn first");
                    let fw = ui.text_width(&first, 12.0, Font::Regular) + 10.0;
                    ui.label(ui.at(card, bx, fw, sy + 6.0, 24.0), &first, 12.0, Font::Regular, t.muted);
                    bx += fw;
                    for l in p.learn.iter().filter_map(|l| super::find(l)) {
                        let name = tr(l.title);
                        let bw = ui.button_width(&name);
                        if bx + bw > w - 14.0 {
                            break;
                        }
                        if ui.button(ui.at(card, bx, bw, sy + 4.0, 28.0), &name, ButtonKind::Ghost) {
                            ask = Ask::Lesson(l);
                        }
                        bx += bw + 6.0;
                    }
                }
                y += head + body + 14.0;
            }
            let cols = ((w + 14.0) / 254.0).floor().max(1.0) as usize;
            let cw = (w - 14.0 * (cols - 1) as f32) / cols as f32;
            let ch = (cw * 300.0 / 640.0).round() + 48.0;
            let mut n = 0;
            for (i, p) in PROJECTS.iter().enumerate().filter(|(_, p)| current != Some(p.id)) {
                let Some(l) = p.learn.iter().find_map(|l| super::find(l)) else { continue };
                let card = ui.at(a, (n % cols) as f32 * (cw + 14.0), cw, y + (n / cols) as f32 * (ch + 14.0), ch);
                n += 1;
                let share = at(&ctx.settings, p).map_or(0.0, |x| x.0 as f32 / p.steps.len() as f32);
                let name = format!("{} · {}", crate::lang::digits(&(i + 1).to_string()), tr(p.title));
                if super::picture_tile(ui, card, area, l, &name, share, &tr(p.about)) {
                    self.open = Some(p.id);
                    ui.scroll_to_top(id("course-projects"));
                }
            }
            y + n.div_ceil(cols) as f32 * (ch + 14.0) - a.y
        });
        if let Some(step) = leave {
            go(ctx, step);
        }
        ask
    }
    pub fn show(&mut self, id: &str) -> bool {
        self.open = find(id).map(|p| p.id);
        self.open.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ctx() -> Ctx {
        Ctx::new(Settings::default(), Vec::new())
    }

    #[test]
    fn projects_are_sound() {
        let views: Vec<&str> = crate::views::all().iter().map(|v| v.name()).collect();
        for p in PROJECTS {
            assert!(p.steps.len() >= 4 && !p.id.contains(':'), "{}", p.id);
            assert!(PROJECTS.iter().filter(|x| x.id == p.id).count() == 1);
            for l in p.learn {
                assert!(super::super::find(l).is_some(), "{}: no lesson {l}", p.id);
            }
            for x in p.steps {
                assert!(views.contains(&x.view), "{}: no view {}", p.id, x.view);
                for s in [x.title, x.how] {
                    assert!(!s.contains(['—', '!']) && s.len() <= 260, "{s}");
                }
            }
        }
    }

    #[test]
    fn the_place_is_kept() {
        let mut set = Settings::default();
        let p = find("clean").unwrap();
        assert!(at(&set, p).is_none() && !done(&set, p));
        begin(&mut set, p, false);
        let since = at(&set, p).unwrap().1;
        put(&mut set, p, 2, since);
        begin(&mut set, p, false);
        assert_eq!(at(&set, p), Some((2, since)));
        put(&mut set, p, 99, since);
        assert!(done(&set, p));
        begin(&mut set, p, true);
        assert_eq!(at(&set, p).unwrap().0, 0);
        assert_eq!(set.projects.len(), 1);
    }

    #[test]
    fn nothing_is_done_before_it_is_done() {
        let c = ctx();
        for p in PROJECTS {
            for x in p.steps {
                if let Check::Real(f) = x.check {
                    assert!(!f(&c, &[]), "{}: {}", p.id, x.title);
                }
            }
        }
    }

    #[test]
    fn real_work_is_seen() {
        let dir = std::env::temp_dir().join(format!("modeldive-projects-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let at = |f: &str, text: &str| {
            let p = dir.join(f);
            std::fs::write(&p, text).unwrap();
            p.to_string_lossy().to_string()
        };
        assert_eq!(flaws(&at("a.csv", "x,y\n1,a\n1,a\n2,\n3,c\n")), Some((4, 1, 1)));
        assert_eq!(flaws(&at("b.csv", "x,y\n1,a\n2,b\n")), Some((2, 0, 0)));
        let run = |acc: f64| obj! { "kind" => journal::TRAINED, "task" => "classify", "steps" => 20, "accuracy" => acc, "dataset" => "/x/other.csv", "folder" => "/x" };
        assert!(trained(&[run(0.5)], &["classify"]).next().is_some());
        assert!(trained(&[run(0.5)], &["language"]).next().is_none());
        assert!(own("/x/other.csv") && !own(""));
        let call = |route: &str, status: i64| obj! { "kind" => journal::SERVED, "route" => route, "status" => status };
        assert_eq!(answers(&[call("/v1/chat/completions", 200), call("/v1/chat/completions", 400), call("/v1/models", 200)]), 1);
        assert!(fits("1,500,000", 1_480_000.0, 0.06) && fits("20K", 20_224.0, 0.06) && fits("1.5 M", 1_500_000.0, 0.06) && fits("33", 100.0 / 3.0, 0.02) && !fits("25", 100.0 / 3.0, 0.02) && !fits("", 1.0, 0.1));
        std::fs::remove_dir_all(&dir).ok();
    }
}
