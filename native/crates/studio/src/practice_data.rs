//! Practice data that comes with the app: a table, a messy table, simple stories, questions and
//! answers, and an eval set, so a first model can be trained, judged and served offline.
//! The files are embedded and written to the data folder when they are chosen.

use std::path::{Path, PathBuf};

use modeldive_core::{bail, Result};

use crate::lang::mark;

pub struct Practice {
    /// The file's name, which is also how it is asked for (`path("flowers.csv")`, or "flowers").
    pub name: &'static str,
    /// What it is, in a few words.
    pub title: &'static str,
    /// What to do with it, in a sentence.
    pub about: &'static str,
    /// The kinds of work it is for: "table", "text", "chat", "eval", "clean".
    pub uses: &'static [&'static str],
    bytes: &'static [u8],
}

macro_rules! file {
    ($f:literal) => {
        include_bytes!(concat!("../assets/practice/", $f)) as &[u8]
    };
}

pub const ALL: [Practice; 7] = [
    Practice { name: "flowers.csv", title: mark("Flowers (table)"), about: mark("300 measured flowers of three kinds: train a network to name the flower"), uses: &["table"], bytes: file!("flowers.csv") },
    Practice { name: "messy.csv", title: mark("Messy flowers (table to clean)"), about: mark("The same kind of table with empty cells, wrong values and rows that appear twice"), uses: &["clean"], bytes: file!("messy.csv") },
    Practice { name: "predictions.csv", title: mark("Flower predictions"), about: mark("What a simple classifier says about 200 flowers it never saw, and what they really were: see whether its confidence can be trusted"), uses: &["predictions"], bytes: file!("predictions.csv") },
    Practice { name: "sales.csv", title: mark("Bread sales (table with numbers to predict)"), about: mark("600 days of a bakery: weekday, warmth, offer, the sales of yesterday and of a week ago, and the kilos sold. Train a network to predict a number"), uses: &["table"], bytes: file!("sales.csv") },
    Practice { name: "stories.txt", title: mark("Simple stories (text)"), about: mark("Short simple stories made by a program: train a tiny language model from nothing"), uses: &["text"], bytes: file!("stories.txt") },
    Practice { name: "chat.jsonl", title: mark("Questions and answers (chat)"), about: mark("120 short answers in one style: fine-tune a language model to answer like that"), uses: &["chat"], bytes: file!("chat.jsonl") },
    Practice { name: "eval.jsonl", title: mark("Quiz (eval set)"), about: mark("40 multiple-choice questions to judge a language model"), uses: &["eval"], bytes: file!("eval.jsonl") },
];

pub fn find(name: &str) -> Option<&'static Practice> {
    ALL.iter().find(|p| p.name == name || p.name.split('.').next() == Some(name))
}

/// The practice sets for one kind of work, in the order they are offered.
pub fn for_use(use_: &str) -> Vec<&'static Practice> {
    ALL.iter().filter(|p| p.uses.contains(&use_)).collect()
}

/// The example a page of pictures or sounds opens with: "picture" (drawn by the app) or "sound"
/// (a short sentence). Written to the data folder on first use.
pub fn example(kind: &str) -> Option<String> {
    let (name, bytes) = match kind {
        "picture" => {
            let (w, h) = (480usize, 360usize);
            let px = crate::views::tutorial_data::test_picture(w, h);
            ("example-picture.png", modeldive_core::datatk::media::encode_png(&modeldive_core::datatk::media::Img { w, h, c: 3, px: px.iter().map(|v| v.clamp(0.0, 255.0) as u8).collect() }))
        }
        _ => ("example-sentence.wav", crate::views::tutorial_seq::CLIP.to_vec()),
    };
    let p = dir().join(name);
    if std::fs::metadata(&p).map(|m| m.len()) .ok() != Some(bytes.len() as u64) {
        std::fs::create_dir_all(dir()).ok()?;
        modeldive_core::map::atomic_write(&p, &bytes).ok()?;
    }
    Some(p.to_string_lossy().into_owned())
}

pub fn dir() -> PathBuf {
    crate::settings::dir().join("practice")
}

/// The file on disk by name ("flowers.csv" or "flowers"), written on first use and again when its
/// content is not what it should be.
pub fn path(name: &str) -> Result<PathBuf> {
    write_to(&dir(), name)
}

fn write_to(dir: &Path, name: &str) -> Result<PathBuf> {
    let Some(p) = find(name) else {
        bail!("There is no practice data called \"{name}\" (there is: {})", ALL.iter().map(|p| p.name).collect::<Vec<_>>().join(", "));
    };
    let file = dir.join(p.name);
    if !std::fs::read(&file).is_ok_and(|b| b == p.bytes) {
        modeldive_core::map::atomic_write(&file, p.bytes)?;
    }
    Ok(file)
}

/// The practice set a path belongs to.
pub fn of(path: &Path) -> Option<&'static Practice> {
    (path.parent() == Some(dir().as_path())).then(|| find(path.file_name()?.to_str()?)).flatten()
}

#[cfg(test)]
mod tests {
    use super::*;
    use modeldive_core::Json;

    #[test]
    fn every_set_is_written_whole_and_reads_as_what_it_is_for() {
        let d = std::env::temp_dir().join(format!("modeldive-practice-{}", std::process::id()));
        for p in &ALL {
            let f = write_to(&d, p.name).unwrap();
            std::fs::write(&f, "spoiled").unwrap();
            assert_eq!(write_to(&d, p.name).unwrap(), f);
            assert_eq!(std::fs::read(&f).unwrap(), p.bytes);
        }
        assert!(write_to(&d, "nothing").unwrap_err().to_string().contains("flowers.csv"));
        let rows = modeldive_core::datasets::open(&d.join("flowers.csv"), 1000).unwrap().rows;
        assert_eq!(rows.len(), 300);
        assert!(rows.iter().all(|r| r.get("petal_length_cm").and_then(Json::as_f64).is_some() && r.get("flower").and_then(Json::as_str).is_some()));
        let p = crate::pro::calibration::parse(&std::fs::read_to_string(d.join("predictions.csv")).unwrap()).unwrap();
        assert_eq!((p.probs.len(), p.classes.len()), (200, 3));
        let set = crate::pro::eval::load(&d.join("eval.jsonl").to_string_lossy(), None, 0).unwrap();
        assert_eq!((set.rows.len(), set.task), (40, crate::pro::eval::Task::Choice));
        let chat = std::fs::read_to_string(d.join("chat.jsonl")).unwrap();
        assert!(chat.lines().count() == 120 && chat.lines().all(|l| Json::parse(l).unwrap().get("messages").and_then(Json::as_array).is_some_and(|m| m.len() == 2)));
        std::fs::remove_dir_all(&d).unwrap();
    }
}
