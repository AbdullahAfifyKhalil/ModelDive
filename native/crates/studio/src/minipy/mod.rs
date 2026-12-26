//! A small Python for learners: enough of the language to write and run first programs inside the
//! app. It reads no files, starts nothing and has no network; the modules `math`, `random` and
//! `statistics` are the only ones there are. What it prints is what Python 3.12 prints.

mod calls;
mod parse;
mod run;
#[cfg(test)]
mod tests;
mod text;

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

/// An error as Python names it. Kind [`HALT`] is a stop from outside and is never caught.
#[derive(Debug, Clone, PartialEq)]
pub struct PyErr {
    pub kind: String,
    pub msg: String,
    pub line: usize,
}
pub type Res<T> = Result<T, PyErr>;
pub const HALT: &str = "Stopped";

pub(crate) fn err<T>(kind: &str, msg: impl Into<String>) -> Res<T> {
    Err(PyErr { kind: kind.into(), msg: msg.into(), line: 0 })
}

/// A value while a program runs.
#[derive(Clone)]
enum Val {
    None,
    Bool(bool),
    Int(i128),
    Float(f64),
    Str(Rc<str>),
    List(Rc<RefCell<Vec<Val>>>),
    Tuple(Rc<[Val]>),
    Dict(Rc<RefCell<Table>>),
    Set(Rc<RefCell<Table>>),
    Range(i128, i128, i128),
    /// What `zip`, `map`, `dict.keys()`… give: a name, the values, and where reading stands
    /// (`None`: it can be read again and again).
    Items(Rc<(&'static str, Vec<Val>, Option<Cell<usize>>)>),
    Func(Rc<Func>),
    /// A function, type or error class that comes with the language.
    Builtin(&'static str),
    Method(Box<Val>, Rc<str>),
    Module(&'static str),
    Exc(Rc<(String, String)>),
}

struct Func {
    def: Rc<parse::Def>,
    defaults: Vec<Option<Val>>,
    env: Rc<Env>,
}

/// Names and their values: the program's, one call's, or a comprehension's.
struct Env {
    vars: RefCell<Vec<(Rc<str>, Val)>>,
    def: Option<Rc<parse::Def>>,
    up: Option<Rc<Env>>,
    /// Of a comprehension: only its own `for` puts names here.
    comp: bool,
}

#[derive(PartialEq, Eq, Hash, Clone)]
enum Key {
    None,
    Int(i128),
    Float(u64),
    Str(Rc<str>),
    Tuple(Vec<Key>),
    Name(&'static str),
    At(usize),
}

/// A dict or a set: values in the order they came.
#[derive(Default)]
struct Table {
    rows: Vec<Option<(Val, Val)>>,
    at: HashMap<Key, usize>,
}

impl Table {
    fn len(&self) -> usize {
        self.at.len()
    }
    fn get(&self, k: &Key) -> Option<&Val> {
        self.at.get(k).and_then(|&i| self.rows[i].as_ref()).map(|r| &r.1)
    }
    fn put(&mut self, k: Key, key: Val, v: Val) {
        if let Some(&i) = self.at.get(&k) {
            if let Some(r) = &mut self.rows[i] {
                r.1 = v;
            }
            return;
        }
        self.at.insert(k, self.rows.len());
        self.rows.push(Some((key, v)));
    }
    fn remove(&mut self, k: &Key) -> Option<(Val, Val)> {
        let i = self.at.remove(k)?;
        let r = self.rows[i].take();
        // Squeeze the holes out once they are the greater part.
        if self.rows.len() > 32 && self.at.len() * 2 < self.rows.len() {
            let mut to = vec![0; self.rows.len()];
            let mut n = 0;
            for (i, r) in self.rows.iter().enumerate() {
                to[i] = n;
                n += usize::from(r.is_some());
            }
            self.rows.retain(Option::is_some);
            self.at.values_mut().for_each(|i| *i = to[*i]);
        }
        r
    }
    fn iter(&self) -> impl DoubleEndedIterator<Item = &(Val, Val)> {
        self.rows.iter().flatten()
    }
}

/// How to run a program.
#[derive(Clone, Default)]
pub struct Opts {
    /// What `input()` reads, line by line.
    pub inputs: Vec<String>,
    /// Record each step for the step-by-step view.
    pub watch: bool,
    /// Expressions worked out after the program, in its own names (how an exercise is checked).
    pub asks: Vec<String>,
    /// Seconds a program may take (0: ten).
    pub seconds: f64,
    pub stop: Arc<AtomicBool>,
}

/// One step: the line about to run, the function it is in, the names there, and how much was
/// printed so far (bytes).
#[derive(Clone, Debug, PartialEq)]
pub struct Step {
    pub line: usize,
    pub inside: String,
    pub vars: Vec<(String, String)>,
    pub printed: usize,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Outcome {
    pub out: String,
    pub err: Option<PyErr>,
    /// The calls that led to the error, outermost first: function and the line it was called on.
    pub back: Vec<(String, usize)>,
    /// Name, kind and value of what the program made.
    pub vars: Vec<(String, String, String)>,
    pub steps: Vec<Step>,
    /// More happened than `steps` holds.
    pub cut: bool,
    /// The value of each of `asks`, as `repr` writes it.
    pub answers: Vec<Result<String, PyErr>>,
    pub ran: u64,
    pub seconds: f64,
}

/// Run a program and wait for it.
pub fn run(src: &str, opts: Opts) -> Outcome {
    let slot = start(src, opts, || {});
    loop {
        if let Some(o) = slot.lock().unwrap_or_else(|e| e.into_inner()).take() {
            return o;
        }
        std::thread::sleep(std::time::Duration::from_micros(200));
    }
}

/// Where a program that was started leaves what came out.
pub type Slot = Arc<Mutex<Option<Outcome>>>;

/// Run a program on a thread of its own; `done` is called when its outcome is in the slot.
pub fn start(src: &str, opts: Opts, done: impl FnOnce() + Send + 'static) -> Slot {
    let slot: Slot = Arc::default();
    let (to, src) = (slot.clone(), src.to_string());
    let put = |to: &Slot, o: Outcome| *to.lock().unwrap_or_else(|e| e.into_inner()) = Some(o);
    let fell = to.clone();
    // A function that calls itself a thousand times needs far more stack than a thread has.
    let made = std::thread::Builder::new().name("python".into()).stack_size(512 << 20).spawn(move || {
        let o = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run::program(&src, &opts)));
        put(&to, o.unwrap_or_else(|_| Outcome { err: Some(PyErr { kind: "SystemError".into(), msg: "the Code lab itself failed on this program".into(), line: 0 }), ..Default::default() }));
        done();
    });
    if made.is_err() {
        put(&fell, Outcome { err: Some(PyErr { kind: "SystemError".into(), msg: "no memory to start the program".into(), line: 0 }), ..Default::default() });
    }
    slot
}

/// The code as a list of (line, colour group) pieces for the editor: 'k' keyword, 's' text,
/// 'n' number, 'c' comment, 'f' a name that comes with the language, ' ' the rest.
pub fn colours(line: &str) -> Vec<(char, String)> {
    let c: Vec<char> = line.chars().collect();
    let mut out: Vec<(char, String)> = Vec::new();
    let mut i = 0;
    while i < c.len() {
        let a = i;
        let kind = if c[i] == '#' {
            i = c.len();
            'c'
        } else if c[i] == '"' || c[i] == '\'' {
            i += 1;
            while i < c.len() && c[i] != c[a] {
                i += if c[i] == '\\' { 2 } else { 1 };
            }
            i = (i + 1).min(c.len());
            's'
        } else if c[i].is_ascii_digit() {
            while i < c.len() && (c[i].is_ascii_alphanumeric() || c[i] == '.' || c[i] == '_') {
                i += 1;
            }
            'n'
        } else if c[i].is_alphabetic() || c[i] == '_' {
            while i < c.len() && (c[i].is_alphanumeric() || c[i] == '_') {
                i += 1;
            }
            let w: String = c[a..i].iter().collect();
            if parse::KEYWORDS.contains(&w.as_str()) { 'k' } else if calls::builtin(&w).is_some() { 'f' } else { ' ' }
        } else {
            i += 1;
            ' '
        };
        let s: String = c[a..i].iter().collect();
        match out.last_mut() {
            Some(l) if l.0 == kind => l.1.push_str(&s),
            _ => out.push((kind, s)),
        }
    }
    out
}
