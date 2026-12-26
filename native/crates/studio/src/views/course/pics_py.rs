//! Python from zero: the first line, values, choices, loops, functions, errors, and a small
//! program at the end. What the code on the stage prints is worked out from the values shown.

use super::lessons::{l, Lesson};
use super::practice::{choice, drill, exact, n, plus, Drill};
use super::stage::*;
use crate::lang::{mark, tr, trf};
use modeldive_ui::Font;

pub const RUNS: &[(&str, &str)] = &[];

pub const LESSONS: &[Lesson] = &[
    l("py-first", 24, mark("Your first line"),
        &[mark("Python is a language for telling a computer what to do. The word print means: show this on the screen."), mark("The computer reads the lines from top to bottom, one at a time. Each print starts a new line on the screen."), mark("Text stands in quotes and is shown as it is. Numbers stand without quotes, and the computer can calculate with them.")],
        py_first, mark("Choose the number. See what each line shows."), [7.0, 0.0, 0.0, 0.0],
        mark("What does print(\"2 + 3\") show?"),
        [(mark("5"), mark("The quotes make it text. Python does not calculate inside a text.")), (mark("2 + 3"), mark("Yes. What stands in quotes is shown as it is.")), (mark("Nothing"), mark("print always shows what stands in its brackets."))], 1, "Code lab", false),
    l("py-variable", 24, mark("A name for a value"),
        &[mark("A variable is a name for a value. The line x = 3 puts the 3 into a box called x."), mark("In code, = does not mean equal. It means: work out the right side, then store it under the name on the left."), mark("So x = x + 1 makes x one bigger. The new value takes the place of the old one.")],
        py_variable, mark("Choose the first value, and how many times 1 is added."), [3.0, 2.0, 0.0, 0.0],
        mark("First x = 5, then x = x + 2. What is in x now?"),
        [(mark("5"), mark("The second line stored a new value in x.")), (mark("Both 5 and 7"), mark("A name holds one value. The old one is gone.")), (mark("7"), mark("Yes. 5 + 2 is worked out first, then stored in x."))], 2, "Code lab", false),
    l("py-types", 24, mark("Numbers and texts"),
        &[mark("Python keeps numbers and texts apart. Between two numbers, + adds."), mark("Between two texts, + joins them. So \"3\" + \"4\" becomes the text \"34\"."), mark("int() makes a whole number from a text, and float() a number with a decimal point. str() makes a text from a number.")],
        py_types, mark("Set both values. Click a card to switch between number and text."), [3.0, 4.0, 1.0, 1.0],
        mark("What does print(\"5\" + \"5\") show?"),
        [(mark("55"), mark("Yes. Both are texts, so they are joined.")), (mark("10"), mark("That needs numbers: 5 + 5, without quotes.")), (mark("An error"), mark("Two texts fit together. Only a text and a number do not."))], 0, "Code lab", false),
    l("py-list", 24, mark("Many things in a row"),
        &[mark("A list keeps many values in a row, under one name. It stands in square brackets, with commas between the values."), mark("Each value has a position, and counting starts at 0. So temps[0] is the first value. temps[-1] is the last."), mark("append() puts one more value at the end. len() tells how many values there are.")],
        py_list, mark("Move the position, also below zero and past the end."), [1.0, 0.0, 0.0, 0.0],
        mark("The list is [5, 8, 2]. Which value is at position 1?"),
        [(mark("5"), mark("5 is at position 0, because counting starts at 0.")), (mark("8"), mark("Yes. Position 0 is 5, position 1 is 8.")), (mark("2"), mark("2 is at position 2, the last one."))], 1, "Code lab", false),
    l("py-if", 24, mark("Choose a way"),
        &[mark("if asks a question. The lines moved to the right below it belong to it. They run only when the answer is yes."), mark("Compare with < for smaller, > for bigger and == for equal. The answer is always True or False."), mark("elif asks the next question when the first answer was no. else takes everything that is left. Only one way runs.")],
        py_if, mark("Move the temperature and watch which line runs."), [18.0, 0.0, 0.0, 0.0],
        mark("t is 25. The code asks: if t > 25. Does the line moved to the right below it run?"),
        [(mark("Yes, 25 is enough"), mark("25 is not bigger than 25. For that you write >=, bigger or equal.")), (mark("Python reports an error"), mark("The question is fine. Its answer is simply False.")), (mark("No"), mark("Right. 25 is equal to 25, not bigger."))], 2, "Code lab", false),
    l("py-for", 24, mark("Do it for each"),
        &[mark("for takes the values of a list one after another. The lines moved to the right run once for each value."), mark("The name after for is a variable. In every round it holds the next value of the list."), mark("range(5) gives the numbers 0, 1, 2, 3, 4. It stops before 5. Use it when you want to count.")],
        py_for, mark("Choose how far to count, then go through the loop step by step."), [4.0, 2.0, 0.0, 0.0],
        mark("What is the last number that range(10) gives?"),
        [(mark("9"), mark("Yes. It starts at 0 and stops before 10. That makes ten numbers.")), (mark("10"), mark("range stops just before the number in the brackets.")), (mark("11"), mark("It never goes past the number in the brackets."))], 0, "Code lab", false),
    l("py-while", 24, mark("Until it is enough"),
        &[mark("while asks its question before every round. As long as the answer is yes, it goes round once more."), mark("Something inside the loop must change. Here x doubles in every round, until it is no longer below 20."), mark("If nothing changes, the loop never ends. Then you stop the program yourself. On most computers the keys are Ctrl and C.")],
        py_while, mark("Move the target. Then set the multiplier to 1."), [20.0, 1.0, 0.0, 0.0],
        mark("x starts at 1. The loop runs while x > 0 and adds 1 to x each time. When does it end?"),
        [(mark("After one round"), mark("After one round x is 2, and 2 is still bigger than 0.")), (mark("When x is 10"), mark("Nothing in the loop asks about 10.")), (mark("Never"), mark("Right. x only grows, so it always stays above 0."))], 2, "Code lab", false),
    l("py-function", 24, mark("Give work a name"),
        &[mark("def gives a name to a piece of work. The lines below it say what to do. Nothing runs yet."), mark("Write the name with a value in brackets, and the work is done with this value. return gives the result back."), mark("print only shows a value on the screen. return hands it back, so the program can go on calculating with it.")],
        py_function, mark("Choose what goes in, and how many times the function is used."), [5.0, 1.0, 0.0, 0.0],
        mark("A function shows its result with print, but has no return. Can the next line calculate with the result?"),
        [(mark("Yes, it is on the screen"), mark("The screen is for people. The program itself got nothing back.")), (mark("No, nothing came back"), mark("Yes. Only return hands a value back to the program.")), (mark("Only if it is a number"), mark("The kind of value does not matter. It was never handed back."))], 1, "Code lab", false),
    l("py-dict", 24, mark("Look it up by name"),
        &[mark("A dictionary keeps each value under a name instead of a position. This name is called the key."), mark("Write the key in square brackets and you get its value. The word in asks whether a key is there."), mark("This is how a program counts words. A word it has seen goes up by one. A new word starts at 1.")],
        py_dict, mark("Click the words to add them to the text. Then choose which one to look up."), [2.0, 1.0, 0.0, 0.0],
        mark("Which question is a dictionary made for?"),
        [(mark("What does the cake cost?"), mark("Yes. The name is the key, the price is its value.")), (mark("What is the third value?"), mark("That is a position. A list is made for it.")), (mark("Which number is the biggest?"), mark("For that you must look at every value, in a list or in a dictionary."))], 0, "Code lab", false),
    l("py-errors", 24, mark("Read the red text"),
        &[mark("When Python cannot go on, it stops and shows an error. This happens to everyone, every day, and nothing is broken."), mark("Read the last line first: it says what is wrong. Then look for the line number: it says where."), mark("Four errors come again and again. Each name tells you what to look for.")],
        py_errors, mark("Choose an error. Find its line and see how it is repaired."), [0.0, 0.0, 0.0, 0.0],
        mark("The last line says: NameError: name 'prise' is not defined. What do you check first?"),
        [(mark("How big the number is"), mark("The error is about a name, not about a number.")), (mark("Whether Python is installed"), mark("It is. Python itself wrote this message.")), (mark("The spelling of the name"), mark("Yes. The variable is probably called price."))], 2, "Code lab", false),
    l("py-text", 24, mark("Take a text apart"),
        &[mark("Functions that belong to a text follow after a dot. strip() removes the space at both ends, lower() makes all letters small."), mark("split() cuts a text into a list of words. join() makes one text from a list, with a sign of your choice between."), mark("replace() swaps one piece for another. Step by step, a messy text becomes a clean list of words.")],
        py_text, mark("Choose a text and go through the steps."), [0.0, 2.0, 0.0, 0.0],
        mark("What does \"red green blue\".split() give?"),
        [(mark("The text without spaces"), mark("That would be replace(\" \", \"\").")), (mark("A list of three texts"), mark("Yes. It cuts at the spaces.")), (mark("The number 3"), mark("len() would count them. split() gives the words themselves."))], 1, "Code lab", false),
    l("py-table", 24, mark("Rows of records"),
        &[mark("A table can be a list in which every row is a dictionary. The keys are the names of the columns."), mark("To filter, go through the rows with for, and keep those where the answer to if is yes."), mark("For the mean of a column, add up its values and divide by the number of rows.")],
        py_table, mark("Move the limit. The filter and the mean follow."), [15.0, 0.0, 0.0, 0.0],
        mark("A filter keeps 4 of 10 rows. You want the mean of the kept rows. What do you divide their sum by?"),
        [(mark("4"), mark("Yes. Only the kept rows are in the sum.")), (mark("10"), mark("The other 6 rows are not in the sum, so they do not count.")), (mark("6"), mark("These are the rows that were thrown away."))], 0, "Code lab", false),
    l("py-arrays", 24, mark("All numbers at once"),
        &[mark("A library is ready code that others wrote. NumPy is the library for arrays: many numbers of the same kind."), mark("With a list you write a loop. With an array you write a * 3 once, and every number is multiplied."), mark("An array knows its shape, here 2 rows and 3 columns. The work runs in fast machine code, much quicker than a Python loop.")],
        py_arrays, mark("Set the two numbers. The whole array follows."), [3.0, 1.0, 0.0, 0.0],
        mark("a is a NumPy array with 1,000 numbers. What does a + 1 do?"),
        [(mark("It puts a 1 at the end"), mark("That is what append does with a list.")), (mark("It adds 1 to every number"), mark("Yes. One short line, 1,000 additions.")), (mark("It adds 1 to the first number"), mark("The operation is for the whole array, not for one place."))], 1, "Code lab", false),
    l("py-program", 24, mark("A small program"),
        &[mark("Now put it together. This function gets the weight of an animal and answers cat or dog, with one if."), mark("Then test it. A loop goes through animals whose answer you know, and counts the right guesses."), mark("Try other limits and count again. When the computer looks for the best limit itself, that is machine learning.")],
        py_program, mark("Move the limit and find the best score."), [3.0, 0.0, 0.0, 0.0],
        mark("Your program is right for all 8 animals of your test. What does that tell you?"),
        [(mark("It is right for every animal"), mark("Eight animals are few. A heavy cat can still fool it.")), (mark("The test was useless"), mark("It would have shown big mistakes. It is only small.")), (mark("It is a good sign, but try new ones"), mark("Yes. More and different cases tell you more."))], 2, "Code lab", false),
];

/// For the Code lab: a program that shows the idea of each lesson.
pub const CODE: &[(&str, &str)] = &[
    ("py-first", "# Change a line and run it again.\nprint(\"Hello\")\nprint(7)\nprint(7 + 1)\nprint(\"7 + 1\")\nprint(\"Goodbye\")\n"),
    ("py-variable", "x = 3\nprint(x)\nx = x + 1\nprint(x)\nx = x + 1\nprint(x)\ny = x * 10\nprint(y)\n"),
    ("py-types", "a = 3\nb = 4\nprint(a + b)\n\na = \"3\"\nb = \"4\"\nprint(a + b)\nprint(int(a) + int(b))\nprint(float(\"3.5\") + 1)\nprint(\"I am \" + str(12))\n"),
    ("py-list", "temps = [12, 18, 25, 9]\nprint(temps[0])\nprint(temps[2])\nprint(temps[-1])\nprint(len(temps))\n\ntemps.append(21)\nprint(temps)\nprint(len(temps))\n"),
    ("py-if", "t = 18\n\nif t > 25:\n    print(\"hot\")\nelif t > 10:\n    print(\"mild\")\nelse:\n    print(\"cold\")\n\nprint(t == 18)\n"),
    ("py-for", "for t in [12, 18, 25]:\n    print(t)\n\ntotal = 0\nfor i in range(5):\n    total = total + i\n    print(total)\nprint(\"Done\")\n"),
    ("py-while", "x = 1\nrounds = 0\nwhile x < 20:\n    x = x * 2\n    rounds = rounds + 1\n    print(x)\nprint(\"Rounds:\")\nprint(rounds)\n"),
    ("py-function", "def double(x):\n    return x * 2\n\na = double(5)\nprint(a)\nprint(double(a) + 1)\n\ndef greet(name):\n    return \"Hello \" + name\n\nprint(greet(\"Ada\"))\n"),
    ("py-dict", "words = [\"tea\", \"milk\", \"tea\", \"cake\", \"tea\"]\ncount = {}\nfor w in words:\n    if w in count:\n        count[w] = count[w] + 1\n    else:\n        count[w] = 1\nprint(count)\nprint(count[\"tea\"])\nprint(\"soup\" in count)\n"),
    ("py-errors", "# One name is misspelled. Run it, read the last line, repair it.\nprice = 12\ncount = 3\ntotal = price * count\nprint(\"The total is\")\nprint(totl)\n"),
    ("py-text", "text = \"  Tea, Milk, Tea  \"\ntext = text.strip()\ntext = text.lower()\ntext = text.replace(\",\", \"\")\nprint(text)\nwords = text.split()\nprint(words)\nprint(len(words))\nprint(\"-\".join(words))\n"),
    ("py-table", "rows = [\n    {\"city\": \"Oslo\", \"temp\": 4},\n    {\"city\": \"Rome\", \"temp\": 18},\n    {\"city\": \"Cairo\", \"temp\": 27},\n    {\"city\": \"Lima\", \"temp\": 21},\n]\ntotal = 0\nkept = 0\nfor r in rows:\n    if r[\"temp\"] > 15:\n        print(r[\"city\"])\n        total = total + r[\"temp\"]\n        kept = kept + 1\nprint(total / kept)\n"),
    ("py-arrays", "# Plain lists: here the loop is written by hand.\na = [2, 5, 1, 4, 3, 6]\nresult = []\nfor x in a:\n    result.append(x * 3 + 1)\nprint(result)\nprint(len(result))\n"),
    ("py-program", "limit = 3\nanimals = [[3, \"cat\"], [4, \"cat\"], [5, \"cat\"], [7, \"cat\"],\n           [6, \"dog\"], [9, \"dog\"], [14, \"dog\"], [20, \"dog\"]]\n\ndef guess(weight):\n    if weight > limit:\n        return \"dog\"\n    return \"cat\"\n\nright = 0\nfor a in animals:\n    if guess(a[0]) == a[1]:\n        right = right + 1\nprint(right)\n"),
];

pub const DRILLS: &[Drill] = &[
    drill!("py-store", "py-variable", "Work out the right side, then store it in x. Go line by line.", |d| {
        let (a, p, m) = (d.f(2, 9), d.f(2, 9), d.f(2, 5));
        exact(trf("{} What is in x at the end?", &[&format!("x = {a};  x = x + {p};  x = x * {m}.")]), (a + p) * m, format!("({} + {}) × {}", n(a), n(p), n(m)))
    }),
    drill!("py-join", "py-types", "Between texts, + joins. Between numbers, + adds. A text and a number do not fit together.", |d| {
        let (a, z) = (d.int(1, 9), d.int(1, 9));
        let (sum, both) = ((a + z).to_string(), format!("{a}{z}"));
        let stop = tr("An error");
        let (code, right, wrong) = match d.int(0, 2) {
            0 => (format!("print(\"{a}\" + \"{z}\")"), both, [sum, stop]),
            1 => (format!("print({a} + {z})"), sum, [both, stop]),
            _ => (format!("print(\"{a}\" + {z})"), stop, [both, sum]),
        };
        choice(d, trf("What does this show: {}", &[&code]), right, wrong, String::new())
    }),
    drill!("py-position", "py-list", "Positions start at 0, and [-1] is the last value.", |d| {
        let v: Vec<f64> = (0..5).map(|i| (d.int(1, 9) + 10 * i) as f64).collect();
        let i = d.int(1, 3) as usize;
        exact(trf("{} What does this show: {}", &[&format!("a = {v:?}."), &format!("print(a[{i}] + a[-1])")]), v[i] + v[4], plus(&[v[i], v[4]]))
    }),
    drill!("py-branch", "py-if", "Ask from the top. The first question with the answer True wins; else takes the rest.", |d| {
        let (lo, gap, t) = (d.int(5, 12), d.int(8, 14), d.int(0, 35));
        let hi = lo + gap;
        let names = ["hot", "mild", "cold"];
        let k = if t > hi { 0 } else if t > lo { 1 } else { 2 };
        choice(d, trf("t = {}. If t > {} it prints hot, elif t > {} it prints mild, else cold. What is printed?", &[&t, &hi, &lo]), names[k].into(), [names[(k + 1) % 3].into(), names[(k + 2) % 3].into()], if k == 0 { format!("{t} > {hi}") } else if k == 1 { format!("{lo} < {t} ≤ {hi}") } else { format!("{t} ≤ {lo}") })
    }),
    drill!("py-range", "py-for", "range(4) gives 0, 1, 2, 3. Add them one after the other.", |d| {
        let (start, k) = (d.f(0, 9), d.int(3, 6));
        let v: Vec<f64> = std::iter::once(start).chain((0..k).map(|i| i as f64)).collect();
        exact(trf("total = {}. What is total after this loop: {}", &[&n(start), &format!("for i in range({k}): total = total + i")]), v.iter().sum(), plus(&v))
    }),
    drill!("py-until", "py-while", "Ask before every round. Stop as soon as the answer is False.", |d| {
        let (a, m, limit) = (d.int(1, 5), d.int(2, 3), 10 * d.int(2, 9));
        let (mut x, mut sum) = (a, a.to_string());
        while x < limit {
            x *= m;
            sum += &format!(" × {m}");
        }
        exact(trf("x = {}. What is x after this loop: {}", &[&a, &format!("while x < {limit}: x = x * {m}")]), x as f64, sum)
    }),
    drill!("py-return", "py-function", "The inner brackets first. What comes back goes into the function again.", |d| {
        let (k, p, x) = (d.f(2, 4), d.f(1, 6), d.f(1, 5));
        exact(trf("{} What is f(f({}))?", &[&format!("def f(x): return x * {k} + {p}."), &n(x)]), (x * k + p) * k + p, format!("({} × {} + {}) × {} + {}", n(x), n(k), n(p), n(k), n(p)))
    }),
    drill!("py-lookup", "py-dict", "Look up each key, then calculate with the values.", |d| {
        let (t, k, m) = (d.f(1, 6), d.f(3, 9), d.f(2, 5));
        exact(trf("{} What is {}?", &[&format!("price = {{\"tea\": {t}, \"cake\": {k}}}."), &format!("price[\"tea\"] * {m} + price[\"cake\"]")]), t * m + k, format!("{} × {} + {}", n(t), n(m), n(k)))
    }),
    drill!("py-which-error", "py-errors", "NameError: unknown name. TypeError: kinds that do not fit. IndexError: no such position.", |d| {
        let a = d.int(2, 9);
        let k = d.int(0, 2) as usize;
        let code = [format!("price = {a}; print(prise)"), format!("print(\"Price: \" + {a})"), format!("a = [{a}, {}]; print(a[{}])", a + 3, d.int(2, 5))][k].clone();
        let names = ["NameError", "TypeError", "IndexError"];
        choice(d, trf("Which error does this give: {}", &[&code]), names[k].into(), [names[(k + 1) % 3].into(), names[(k + 2) % 3].into()], String::new())
    }),
    drill!("py-kept", "py-table", "Keep the values above the limit. Add them and divide by how many were kept.", |d| {
        let limit = 10.0 * d.f(1, 3);
        let (m, s) = (limit + d.f(6, 15), d.f(1, 5));
        let v = [m - s, limit - d.f(1, 9), m + s, limit - d.f(0, 6), m];
        exact(trf("A column holds {}. You keep the values above {}. What is their mean?", &[&super::practice::list(&v), &n(limit)]), m, format!("({}) ÷ 3", plus(&[v[0], v[2], v[4]])))
    }),
];

// ---- code on the stage ----

/// Letters, brackets and texts of code.
const WORDS: [&str; 10] = ["def", "return", "if", "elif", "else", "for", "in", "while", "import", "as"];

/// A line of Python in its parts: where each begins, its text and its colour.
fn parts(line: &str) -> Vec<(usize, String, u32)> {
    let v: Vec<char> = line.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < v.len() {
        let a = i;
        let ch = v[i];
        let word = |x: char| x.is_alphanumeric() || x == '_';
        let col = if ch == '"' || ch == '\'' {
            i += 1;
            while i < v.len() && v[i] != ch {
                i += 1;
            }
            i = (i + 1).min(v.len());
            BLUE
        } else if ch.is_ascii_digit() {
            while i < v.len() && (v[i].is_ascii_digit() || v[i] == '.') {
                i += 1;
            }
            TEAL
        } else if word(ch) {
            while i < v.len() && word(v[i]) {
                i += 1;
            }
            if WORDS.contains(&v[a..i].iter().collect::<String>().as_str()) { PURPLE } else { INK }
        } else if ch == ' ' {
            i += 1;
            continue;
        } else {
            while i < v.len() && !word(v[i]) && !matches!(v[i], ' ' | '"' | '\'') {
                i += 1;
            }
            0xb9c6d8
        };
        out.push((a, v[a..i].iter().collect(), col));
    }
    out
}
/// One coloured line of code from the left edge; gives the width of a letter.
fn code_line(s: &mut Stage, x: f32, y: f32, w: f32, line: &str, size: f32, a: f32) -> f32 {
    let px = (size * s.k).max(9.5);
    let adv = s.ui.text_width("0", px, Font::Mono) * s.stretch / s.k;
    let len = line.chars().count() as f32;
    if s.thumb {
        for (i, t, col) in parts(line) {
            s.fill(x + i as f32 * 8.0, y - 3.0, t.chars().count() as f32 * 8.0 - 2.0, 6.0, 2.0, dim(col, 0.7 * a));
        }
    } else if adv * len > w {
        s.code(x, y, w, line, size, dim(INK, a));
    } else {
        for (i, t, col) in parts(line) {
            let tw = t.chars().count() as f32 * adv;
            s.code(x + i as f32 * adv, y, tw + 4.0, &t, size, dim(col, a));
        }
    }
    adv
}
const ROW: f32 = 26.0;
/// The middle of line `i` in a panel of code at `y`.
fn mid(y: f32, i: usize) -> f32 {
    y + 10.0 + ROW * (i as f32 + 0.5)
}
/// A panel of code; the lines in `lit` stand out (none: all are bright).
fn src(s: &mut Stage, x: f32, y: f32, w: f32, lines: &[&str], lit: &[usize]) -> f32 {
    let h = ROW * lines.len() as f32 + 20.0;
    s.fill(x, y, w, h, 10.0, c(PANEL));
    s.frame(x, y, w, h, 10.0, white(0.14));
    // Bigger where the longest line leaves room for it.
    let longest = lines.iter().map(|l| l.chars().count()).max().unwrap_or(0) as f32;
    let size = if longest * 12.4 <= w - 26.0 { 17.0 } else { 14.5 };
    let mut adv = 8.0;
    for (i, line) in lines.iter().enumerate() {
        let on = lit.contains(&i);
        if on {
            s.fill(x + 6.0, mid(y, i) - 12.0, w - 12.0, 24.0, 5.0, dim(GOLD, 0.15));
            s.fill(x + 6.0, mid(y, i) - 9.0, 3.0, 18.0, 1.5, c(GOLD));
        }
        adv = code_line(s, x + 18.0, mid(y, i), w - 26.0, line, size, if on || lit.is_empty() { 1.0 } else { 0.55 });
    }
    adv
}
/// What the program shows: a small screen, the newest lines that fit.
fn screen(s: &mut Stage, x: f32, y: f32, w: f32, h: f32, lines: &[String]) {
    s.fill(x, y, w, h, 10.0, c(0x030405));
    s.frame(x, y, w, h, 10.0, dim(ORANGE, 0.45));
    s.fill(x + 1.0, y + 25.0, w - 2.0, 1.0, 0.0, dim(ORANGE, 0.25));
    s.left(x + 14.0, y + 12.0, w - 28.0, &tr("Output"), 12.0, c(MUTED));
    let room = ((h - 30.0) / 23.0) as usize;
    for (i, l) in lines[lines.len().saturating_sub(room)..].iter().enumerate() {
        s.code(x + 14.0, y + 41.0 + i as f32 * 22.5, w - 24.0, l, 14.5, c(ORANGE));
    }
}
/// A value in a box, with its name under it.
#[allow(clippy::too_many_arguments)]
fn holder(s: &mut Stage, x: f32, y: f32, w: f32, h: f32, name: &str, v: &str, col: u32, a: f32) {
    s.card(x, y, w, h, col, a);
    s.mono(x + w / 2.0, y + h / 2.0, w - 8.0, v, (h * 0.42).clamp(14.0, 28.0), dim(INK, a));
    s.mono(x + w / 2.0, y + h + 14.0, w, name, 14.0, dim(MUTED, a));
}
/// Values side by side in boxes `w` wide.
fn row(s: &mut Stage, x: f32, y: f32, w: f32, h: f32, v: &[String], col: u32, lit: Option<usize>) {
    for (i, t) in v.iter().enumerate() {
        let on = lit == Some(i);
        s.card(x + i as f32 * w, y, w - 8.0, h, if on { GOLD } else { col }, 1.0);
        s.mono(x + i as f32 * w + w / 2.0 - 4.0, y + h / 2.0, w - 12.0, t, (h * 0.4).clamp(13.0, 20.0), c(INK));
    }
}
fn strs<T: std::fmt::Display>(v: &[T]) -> Vec<String> {
    v.iter().map(|x| x.to_string()).collect()
}
/// Which step is on: `each` seconds a step, the last when the hand works.
fn step_of(s: &Stage, each: f32, k: usize) -> usize {
    if s.hands { k - 1 } else { ((s.t / each) as usize).min(k - 1) }
}
/// A number as Python prints it when it has been divided, cut to two places.
fn point(v: f64) -> String {
    let t = format!("{:.2}", v);
    let t = t.trim_end_matches('0');
    if t.ends_with('.') { format!("{t}0") } else { t.to_string() }
}
/// A whole value from a slider.
fn whole(s: &mut Stage, i: usize, of: usize, label: &str, lo: f32, hi: f32) -> i64 {
    let shown = format!("{:.0}", s.v[i].clamp(lo, hi).round() + 0.0);
    s.slider(i, of, label, &shown, lo, hi).round() as i64
}

fn py_first(s: &mut Stage) {
    if s.hands {
        let v = whole(s, 0, 1, &tr("Number"), 0.0, 20.0);
        let (a, b, t) = (format!("print({v})"), format!("print({v} + 1)"), format!("print(\"{v} + 1\")"));
        src(s, 40.0, 78.0, 250.0, &["print(\"Hello\")", &a, &b, &t], &[]);
        s.arrow((302.0, 140.0), (338.0, 140.0), 1.0, 2.0, white(0.5));
        screen(s, 350.0, 78.0, 250.0, 124.0, &["Hello".into(), v.to_string(), (v + 1).to_string(), format!("{v} + 1")]);
        s.result = trf("Without quotes: {}. With quotes: {}", &[&(v + 1), &format!("{v} + 1")]);
        return;
    }
    match s.n {
        0 => {
            let adv = src(s, 40.0, 118.0, 230.0, &["print(\"Hello\")"], &[]);
            let u = s.on(0.5, 0.7);
            s.fill(58.0, 154.0, adv * 5.0 * u, 3.0, 1.5, c(GOLD));
            s.arrow((284.0, 141.0), (330.0, 141.0), s.on(1.4, 0.6), 2.0, white(0.5));
            let k = (s.on(2.0, 1.2) * 5.0).round() as usize;
            screen(s, 346.0, 84.0, 250.0, 114.0, &["Hello"[..k].to_string()]);
        }
        1 => {
            let k = step_of(s, 1.4, 4);
            src(s, 40.0, 92.0, 230.0, &["print(\"One\")", "print(\"Two\")", "print(\"Three\")"], &[k.min(2)]);
            s.arrow((26.0, 104.0), (26.0, 190.0), s.on(0.2, 4.0), 2.0, c(GOLD));
            let out: Vec<String> = ["One", "Two", "Three"].iter().take(k + 1).map(|x| x.to_string()).collect();
            s.arrow((284.0, mid(92.0, k.min(2))), (330.0, mid(92.0, k.min(2))), 1.0, 2.0, white(0.5));
            screen(s, 346.0, 92.0, 250.0, 104.0, &out);
        }
        _ => {
            for (i, (code, out)) in [("print(\"7 + 1\")", "7 + 1"), ("print(7 + 1)", "8")].into_iter().enumerate() {
                let y = 62.0 + i as f32 * 100.0;
                let a = s.on(0.3 + 2.4 * i as f32, 0.6);
                let col = if i == 0 { BLUE } else { TEAL };
                src(s, 40.0, y + 10.0, 230.0, &[code], &[]);
                s.arrow((284.0, y + 33.0), (330.0, y + 33.0), a, 2.0, white(0.5));
                s.card(346.0, y, 160.0, 66.0, ORANGE, a);
                s.mono(426.0, y + 33.0, 150.0, out, 24.0, dim(INK, a));
                s.txt(566.0, y + 33.0, 104.0, &tr(["text", "number"][i]), 15.0, dim(col, a));
            }
        }
    }
}

fn py_variable(s: &mut Stage) {
    match (s.hands, s.n) {
        (false, 0) => {
            src(s, 60.0, 104.0, 170.0, &["x = 3"], &[]);
            let u = s.on(1.0, 1.2);
            s.card(420.0, 82.0, 130.0, 96.0, TEAL, 1.0);
            s.mono(485.0, 200.0, 120.0, "x", 24.0, c(INK));
            s.arrow((246.0, 127.0), (404.0, 127.0), s.on(0.4, 0.8), 2.0, white(0.35));
            // The 3 goes into the box.
            let (x, y) = (lerp(282.0, 485.0, u), 130.0 - (u * std::f32::consts::PI).sin() * 46.0);
            s.mono(x, y, 70.0, "3", 24.0 + 16.0 * u, dim(TEAL, s.on(0.5, 0.4)));
        }
        (false, 1) => {
            src(s, 225.0, 30.0, 190.0, &["x = x + 1"], &[]);
            let (r, g) = (s.on(0.5, 0.6), s.on(3.0, 0.7));
            s.card(340.0, 112.0, 240.0, 74.0, GOLD, r);
            s.mono(460.0, 149.0, 220.0, if s.t < 1.8 { "3 + 1" } else { "3 + 1 = 4" }, 24.0, dim(INK, r));
            s.txt(460.0, 212.0, 240.0, &format!("1. {}", tr("Work out the right side")), 14.0, dim(MUTED, r));
            s.arrow((330.0, 149.0), (206.0, 149.0), g, 2.4, c(GOLD));
            let done = s.t > 3.5;
            s.card(70.0, 106.0, 120.0, 86.0, TEAL, 1.0);
            s.mono(130.0, 149.0, 110.0, if done { "4" } else { "3" }, 34.0, c(INK));
            s.mono(130.0, 90.0, 60.0, "x", 18.0, c(INK));
            s.txt(130.0, 212.0, 220.0, &format!("2. {}", tr("Store it under the name")), 14.0, dim(MUTED, g));
        }
        _ => {
            let (a, k) = if s.hands { (whole(s, 0, 2, &tr("First value"), 0.0, 20.0), s.pick(1, 2, &tr("How many times + 1"), &n0(s.v[1]), 5)) } else { (3, 3) };
            let first = format!("x = {a}");
            let mut lines = vec![first.as_str()];
            lines.resize(k + 1, "x = x + 1");
            lines.push("print(x)");
            let at = step_of(s, 1.1, k + 2);
            let y = 140.0 - (lines.len() as f32 * ROW + 20.0) / 2.0;
            src(s, 50.0, y, 210.0, &lines, if s.hands { &[] } else { std::slice::from_ref(&at) });
            let i = at.min(k);
            s.card(370.0, 60.0, 150.0, 92.0, TEAL, 1.0);
            s.mono(445.0, 106.0, 140.0, &(a + i as i64).to_string(), 38.0, c(INK));
            s.mono(546.0, 106.0, 40.0, "x", 24.0, c(INK));
            // What was in the box before.
            for j in 0..i {
                let x = 445.0 + (j as f32 - (i as f32 - 1.0) / 2.0) * 48.0;
                s.mono(x, 192.0, 40.0, &(a + j as i64).to_string(), 17.0, c(MUTED));
                s.line((x - 14.0, 192.0), (x + 14.0, 192.0), 1.5, dim(PINK, 0.8));
            }
            if i > 0 {
                s.txt(445.0, 222.0, 300.0, &tr("Old values, gone"), 14.0, c(MUTED));
            }
            s.result = trf("The program prints {}", &[&(a + k as i64)]);
        }
    }
}

/// A value on a card: a number, or a text in its quotes.
fn value(s: &mut Stage, x: f32, y: f32, w: f32, v: &str, num: bool, a: f32) {
    s.card(x, y, w, 66.0, if num { TEAL } else { BLUE }, a);
    let t = if num { v.to_string() } else { format!("\"{v}\"") };
    s.mono(x + w / 2.0, y + 33.0, w - 10.0, &t, 24.0, dim(INK, a));
}
fn py_types(s: &mut Stage) {
    if !s.hands && s.n == 2 {
        for (i, (from, num, f, to)) in [("3", false, "int()", "3"), ("3.5", false, "float()", "3.5"), ("3", true, "str()", "3")].into_iter().enumerate() {
            let y = 32.0 + i as f32 * 80.0;
            let (a, b) = (s.on(0.2 + 1.9 * i as f32, 0.5), s.on(1.0 + 1.9 * i as f32, 0.6));
            value(s, 70.0, y, 130.0, from, num, a);
            s.arrow((212.0, y + 33.0), (264.0, y + 33.0), b, 2.0, white(0.5));
            s.mono(320.0, y + 33.0, 100.0, f, 19.0, dim(GOLD, a));
            s.arrow((376.0, y + 33.0), (428.0, y + 33.0), b, 2.0, white(0.5));
            value(s, 440.0, y, 130.0, to, !num, b);
        }
        return;
    }
    let (a, b, na, nb) = if s.hands {
        let (a, b) = (whole(s, 0, 2, &trf("Value {}", &[&1]), 0.0, 20.0), whole(s, 1, 2, &trf("Value {}", &[&2]), 0.0, 20.0));
        for (i, x) in [(2, 60.0), (3, 236.0)] {
            if s.click(x, 112.0, 120.0, 66.0, &tr("Switch number and text")) {
                s.v[i] = if s.v[i] >= 0.5 { 0.0 } else { 1.0 };
            }
        }
        (a, b, s.v[2] >= 0.5, s.v[3] >= 0.5)
    } else {
        (3, 4, s.n == 0, s.n == 0)
    };
    let q = |v: i64, num: bool| if num { v.to_string() } else { format!("\"{v}\"") };
    let line = format!("print({} + {})", q(a, na), q(b, nb));
    src(s, 200.0, 28.0, 240.0, &[&line], &[]);
    let (va, vb) = (a.to_string(), b.to_string());
    value(s, 60.0, 112.0, 120.0, &va, na, 1.0);
    s.mono(208.0, 145.0, 30.0, "+", 26.0, c(MUTED));
    value(s, 236.0, 112.0, 120.0, &vb, nb, 1.0);
    for (x, num) in [(120.0, na), (296.0, nb)] {
        s.txt(x, 194.0, 130.0, &tr(if num { "number" } else { "text" }), 14.0, c(if num { TEAL } else { BLUE }));
    }
    let r = s.on(3.0, 0.5);
    s.arrow((370.0, 145.0), (424.0, 145.0), s.on(2.4, 0.5), 2.0, white(0.5));
    if na != nb {
        s.card(438.0, 112.0, 150.0, 66.0, PINK, 1.0);
        s.mono(513.0, 145.0, 140.0, "TypeError", 19.0, c(PINK));
        s.result = tr("A number and a text do not fit together. Python stops.");
        return;
    }
    let out = if na { (a + b).to_string() } else { format!("{a}{b}") };
    value(s, 438.0, 112.0, 150.0, &out, na, r);
    s.txt(513.0, 194.0, 150.0, &tr(if na { "number" } else { "text" }), 14.0, dim(if na { TEAL } else { BLUE }, r));
    if !s.hands {
        let u = s.on(1.0, 1.4);
        if na {
            // Three and four dots become seven.
            for i in 0..7 {
                let from = if i < 3 { 100.0 + i as f32 * 20.0 } else { 266.0 + (i - 3) as f32 * 20.0 };
                s.dot(lerp(from, 453.0 + i as f32 * 20.0, u), 240.0, 7.0, c(TEAL));
            }
        } else {
            for (i, t) in ["3", "4"].into_iter().enumerate() {
                let x = lerp(105.0 + i as f32 * 176.0, 483.0 + i as f32 * 31.0, u);
                s.fill(x, 226.0, 30.0, 34.0, 4.0, dim(BLUE, 0.35));
                s.mono(x + 15.0, 243.0, 28.0, t, 19.0, c(INK));
            }
        }
    }
    s.result = if na { trf("Two numbers: they are added. {}", &[&out]) } else { trf("Two texts: they are joined. {}", &[&out]) };
}

const TEMPS: [i64; 4] = [12, 18, 25, 9];
fn py_list(s: &mut Stage) {
    let list = "temps = [12, 18, 25, 9]";
    let (x0, w) = (134.0, 95.0);
    let all = strs(&TEMPS);
    if !s.hands && s.n == 0 {
        src(s, 180.0, 40.0, 280.0, &[list], &[]);
        for (i, t) in all.iter().enumerate() {
            let u = s.on(0.6 + 0.6 * i as f32, 0.7);
            let x = x0 + i as f32 * w;
            let y = lerp(66.0, 140.0, u);
            s.card(x, y, w - 8.0, 66.0, TEAL, u);
            s.mono(x + w / 2.0 - 4.0, y + 33.0, 80.0, t, 24.0, dim(INK, u));
        }
        let u = s.on(3.4, 0.6);
        s.mono(320.0, 238.0, 200.0, "temps", 17.0, dim(MUTED, u));
        s.line((x0, 220.0), (x0 + 4.0 * w - 8.0, 220.0), 1.5, dim(MUTED, u));
        return;
    }
    if !s.hands && s.n == 2 {
        let u = s.on(0.8, 1.2);
        let more = u > 0.98;
        let out = if more { vec!["5".to_string()] } else { Vec::new() };
        let lit = if s.t < 2.6 { 0 } else { 1 };
        src(s, 50.0, 32.0, 280.0, &["temps.append(21)", "print(len(temps))"], &[lit]);
        screen(s, 390.0, 32.0, 200.0, 72.0, if lit == 1 { &out } else { &[] });
        row(s, 86.0, 150.0, w, 62.0, &all, TEAL, None);
        let x = lerp(660.0, 86.0 + 4.0 * w, u);
        s.card(x.min(550.0), 150.0, w - 8.0, 62.0, GOLD, u);
        s.mono(x.min(550.0) + w / 2.0 - 4.0, 181.0, 80.0, "21", 24.0, dim(INK, u));
        for i in 0..5 {
            let a = s.on(2.7 + 0.35 * i as f32, 0.3);
            s.mono(86.0 + i as f32 * w + w / 2.0 - 4.0, 236.0, 60.0, &(i + 1).to_string(), 16.0, dim(ORANGE, a));
        }
        return;
    }
    let p = if s.hands { whole(s, 0, 1, &tr("Position"), -5.0, 5.0) } else { [0, 1, 2, 3, -1][step_of(s, 1.1, 5)] };
    let at = if p < 0 { p + 4 } else { p };
    let hit = (0..4).contains(&at).then_some(at as usize);
    let get = format!("print(temps[{p}])");
    src(s, 50.0, 24.0, 280.0, &[list, &get], if s.hands { &[] } else { &[1] });
    screen(s, 390.0, 24.0, 200.0, 72.0, &[hit.map_or("IndexError".into(), |i| TEMPS[i].to_string())]);
    row(s, x0, 158.0, w, 58.0, &all, TEAL, hit);
    for i in 0..4i64 {
        let x = x0 + i as f32 * w + w / 2.0 - 4.0;
        s.mono(x, 236.0, 70.0, &i.to_string(), 17.0, c(if p == i { GOLD } else { MUTED }));
        if s.hands || p < 0 {
            s.mono(x, 262.0, 70.0, &(i - 4).to_string(), 17.0, c(if p == i - 4 { GOLD } else { MUTED }));
        }
    }
    let px = x0 + (at.clamp(-1, 4) as f32 + 0.5) * w - 4.0;
    s.arrow((px, 112.0), (px, 150.0), 1.0, 2.4, c(if hit.is_some() { GOLD } else { PINK }));
    s.result = match hit {
        Some(i) => trf("Position {} holds {}", &[&p, &TEMPS[i]]),
        None => trf("There is no position {}. Python stops.", &[&p]),
    };
}

fn py_if(s: &mut Stage) {
    if !s.hands && s.n == 0 {
        let t = if s.turn(9.0) < 0.5 { 28 } else { 10 };
        let yes = t > 25;
        let local = s.turn(9.0) % 0.5 * 9.0;
        let set = format!("t = {t}");
        let k = ((local / 1.1) as usize).min(3);
        // When the answer is no, the line inside is skipped.
        let at = if yes { k } else { [0, 1, 3, 3][k] };
        src(s, 40.0, 72.0, 250.0, &[&set, "if t > 25:", "    print(\"hot\")", "print(\"done\")"], &[at]);
        s.fill(56.0, mid(72.0, 2) - 10.0, 30.0, 20.0, 4.0, dim(PURPLE, 0.35));
        s.arrow((60.0, mid(72.0, 2)), (82.0, mid(72.0, 2)), 1.0, 1.6, c(INK));
        s.card(340.0, 72.0, 120.0, 50.0, if k == 0 { MUTED } else if yes { TEAL } else { PINK }, 1.0);
        s.mono(390.0, 97.0, 90.0, &format!("{t} > 25"), 16.0, c(INK));
        if k > 0 {
            s.tick(444.0, 97.0, yes, 1.0);
        }
        let mut out = Vec::new();
        if yes && k >= 2 {
            out.push("hot".to_string());
        }
        if at == 3 {
            out.push("done".into());
        }
        screen(s, 340.0, 140.0, 240.0, 82.0, &out);
        return;
    }
    if !s.hands && s.n == 1 {
        for (i, (a, op, b)) in [(28, ">", 25), (10, ">", 25), (10, "<", 25), (25, "==", 25)].into_iter().enumerate() {
            let yes = match op { ">" => a > b, "<" => a < b, _ => a == b };
            let y = 28.0 + i as f32 * 62.0;
            let (u, r) = (s.on(0.2 + 1.1 * i as f32, 0.4), s.on(0.8 + 1.1 * i as f32, 0.4));
            s.card(90.0, y, 230.0, 50.0, BLUE, u);
            for (x, t, col) in [(135.0, a.to_string(), INK), (205.0, op.to_string(), GOLD), (275.0, b.to_string(), INK)] {
                s.mono(x, y + 25.0, 60.0, &t, 22.0, dim(col, u));
            }
            s.arrow((336.0, y + 25.0), (392.0, y + 25.0), r, 2.0, white(0.5));
            s.card(408.0, y, 150.0, 50.0, if yes { TEAL } else { PINK }, r);
            s.mono(470.0, y + 25.0, 90.0, if yes { "True" } else { "False" }, 19.0, dim(INK, r));
            s.tick(534.0, y + 25.0, yes, r);
        }
        return;
    }
    let t = if s.hands { whole(s, 0, 1, &tr("Temperature"), -10.0, 40.0) } else { [31, 18, 4][(s.t / 2.2) as usize % 3] };
    let set = format!("t = {t}");
    let k = if t > 25 { 0 } else if t > 10 { 1 } else { 2 };
    let word = ["hot", "mild", "cold"][k];
    src(s, 36.0, 36.0, 250.0, &[&set, "if t > 25:", "    print(\"hot\")", "elif t > 10:", "    print(\"mild\")", "else:", "    print(\"cold\")"], &[1 + 2 * k, 2 + 2 * k]);
    // The thermometer with the two limits.
    let y = |t: f32| 226.0 - (t + 10.0) / 50.0 * 186.0;
    let cols = [PINK, GOLD, BLUE];
    for (i, (hi, lo)) in [(40.0, 25.0), (25.0, 10.0), (10.0, -10.0)].into_iter().enumerate() {
        s.fill(336.0, y(hi), 26.0, y(lo) - y(hi), 4.0, dim(cols[i], if i == k { 0.45 } else { 0.14 }));
    }
    s.fill(344.0, y(t as f32), 10.0, 232.0 - y(t as f32), 5.0, c(cols[k]));
    s.dot(349.0, 240.0, 13.0, c(cols[k]));
    for v in [25.0, 10.0] {
        s.dashed((330.0, y(v)), (372.0, y(v)), white(0.7));
        s.mono(388.0, y(v), 28.0, &n0(v), 14.0, c(MUTED));
    }
    screen(s, 420.0, 84.0, 176.0, 90.0, &[word.into()]);
    s.result = trf("The program prints {}", &[&word]);
}

fn py_for(s: &mut Stage) {
    if s.hands {
        let k = s.pick(0, 2, "range", &n0(s.v[0]), 6);
        let step = s.pick(1, 2, &tr("Rounds done"), &n0(s.v[1].min(k as f32)), 6).min(k);
        let head = format!("for i in range({k}):");
        let done = step == k;
        let total: usize = (0..step).sum();
        src(s, 30.0, 34.0, 300.0, &["total = 0", &head, "    total = total + i", "print(total)"], if done { &[3] } else if step == 0 { &[0] } else { &[1, 2] });
        screen(s, 30.0, 182.0, 300.0, 62.0, &if done { vec![total.to_string()] } else { Vec::new() });
        for i in 0..k {
            let x = 366.0 + i as f32 * 41.0;
            let now = i + 1 == step;
            s.card(x, 34.0, 35.0, 42.0, if now { GOLD } else { TEAL }, if i < step { 1.0 } else { 0.35 });
            s.mono(x + 17.5, 55.0, 32.0, &i.to_string(), 17.0, c(if i < step { INK } else { MUTED }));
        }
        holder(s, 366.0, 124.0, 100.0, 66.0, "i", &if step == 0 { String::new() } else { (step - 1).to_string() }, TEAL, 1.0);
        holder(s, 490.0, 124.0, 110.0, 66.0, "total", &total.to_string(), ORANGE, 1.0);
        s.result = trf("After {} of {} rounds, total is {}", &[&step, &k, &total]);
        return;
    }
    let v = [12, 18, 25];
    match s.n {
        0 => {
            let at = step_of(s, 0.9, 7);
            let i = (at / 2).min(2);
            let shown = at.div_ceil(2);
            src(s, 40.0, 116.0, 260.0, &["for t in [12, 18, 25]:", "    print(t)"], &[at.min(5) % 2]);
            let x = 40.0 + (i as f32 + 0.5) * 87.0 - 4.0;
            row(s, 40.0, 38.0, 87.0, 48.0, &strs(&v), TEAL, Some(i));
            s.arrow((x, 90.0), (x, 112.0), 1.0, 2.0, c(GOLD));
            screen(s, 356.0, 92.0, 240.0, 104.0, &strs(&v[..shown.min(3)]));
        }
        1 => {
            let i = step_of(s, 2.0, 3);
            let u = if s.t >= 6.0 { 1.0 } else { soft(((s.t % 2.0) / 0.9).min(1.0)) };
            src(s, 40.0, 38.0, 260.0, &["for t in [12, 18, 25]:", "    print(t + 1)"], &[usize::from(u >= 1.0)]);
            row(s, 356.0, 40.0, 82.0, 50.0, &strs(&v), TEAL, Some(i));
            s.card(424.0, 156.0, 110.0, 76.0, TEAL, 1.0);
            s.mono(560.0, 194.0, 30.0, "t", 22.0, c(INK));
            let x = lerp(393.0 + i as f32 * 82.0, 479.0, u);
            s.mono(x, lerp(112.0, 194.0, u), 80.0, &v[i].to_string(), lerp(18.0, 30.0, u), c(GOLD));
            let out: Vec<i64> = v[..i + usize::from(u >= 1.0)].iter().map(|x| *x as i64 + 1).collect();
            screen(s, 40.0, 130.0, 260.0, 104.0, &strs(&out));
        }
        _ => {
            let k = step_of(s, 0.9, 5);
            src(s, 40.0, 36.0, 240.0, &["for i in range(5):", "    print(i)"], &[]);
            for i in 0..6usize {
                let x = 40.0 + i as f32 * 94.0;
                let on = i <= k && i < 5;
                s.card(x, 150.0, 82.0, 66.0, if i == 5 { PINK } else if i == k { GOLD } else { TEAL }, if on { 1.0 } else { 0.35 });
                s.mono(x + 41.0, 183.0, 70.0, &i.to_string(), 26.0, dim(INK, if on { 1.0 } else { 0.35 }));
            }
            let e = s.on(4.4, 0.5);
            s.line((520.0, 160.0), (582.0, 206.0), 2.4, dim(PINK, e));
            // The way of counting, from one tile to the next.
            for i in 0..k {
                let x = 81.0 + i as f32 * 94.0;
                s.curve((x, 146.0), (x + 94.0, 146.0), -0.25, 1.0, 1.8, white(0.4));
            }
            s.txt(436.0, 72.0, 260.0, &trf("{} rounds", &[&(k + 1)]), 20.0, c(TEAL));
        }
    }
}

/// The values of x until the target is reached (at most `most` rounds).
fn climb(target: i64, by: i64, most: usize) -> Vec<i64> {
    let mut v = vec![1i64];
    while v[v.len() - 1] < target && v.len() <= most {
        v.push(v[v.len() - 1] * by);
    }
    v
}
/// The circle of a loop: ask at the top, work at the bottom.
fn circle(s: &mut Stage, x: f32, y: f32, work: &str, at: f32, broken: bool) {
    s.ring(x, y, 72.0, 2.4, dim(if broken { PINK } else { BLUE }, 0.6));
    let a = (at - 0.25) * std::f32::consts::TAU;
    s.dot(x + a.cos() * 72.0, y + a.sin() * 72.0, 8.0, c(GOLD));
    for (dy, t, col) in [(-72.0, "x < 20 ?", GOLD), (72.0, work, TEAL)] {
        s.fill(x - 62.0, y + dy - 17.0, 124.0, 34.0, 8.0, c(BG));
        s.card(x - 62.0, y + dy - 17.0, 124.0, 34.0, col, 1.0);
        s.mono(x, y + dy, 116.0, t, 15.0, c(INK));
    }
}
fn py_while(s: &mut Stage) {
    if !s.hands && s.n != 1 {
        let endless = s.n == 2;
        let each = if endless { 0.35 } else { 1.4 };
        let stop = 5.6;
        let v = climb(20, 2, 20);
        let rounds = if endless { (s.t.min(stop) / each) as usize } else { ((s.t / each) as usize).min(v.len() - 1) };
        let out = !endless && rounds == v.len() - 1;
        let still = out || (endless && s.t > stop);
        let lines: [&str; 4] = ["x = 1", "while x < 20:", if endless { "    print(x)" } else { "    x = x * 2" }, "print(\"done\")"];
        let at = if still { 0.0 } else { s.t / each % 1.0 };
        let half = usize::from((0.3..0.7).contains(&at));
        src(s, 30.0, 40.0, 240.0, &lines, if out { &[3] } else if endless { &[1, 2] } else { std::slice::from_ref(if half == 1 { &2 } else { &1 }) });
        let x = if endless { 1 } else { v[(rounds + half).min(v.len() - 1)] };
        circle(s, 410.0, 142.0, lines[2].trim(), at, endless);
        s.mono(410.0, 142.0, 110.0, &format!("x = {x}"), 20.0, c(INK));
        if endless {
            screen(s, 30.0, 178.0, 240.0, 82.0, &vec!["1".to_string(); rounds.min(2)]);
            s.mono(560.0, 106.0, 120.0, &rounds.to_string(), 24.0, c(PINK));
            s.txt(560.0, 136.0, 130.0, &tr("Rounds"), 14.0, c(MUTED));
            let k = s.on(stop - 0.2, 0.4);
            s.card(515.0, 166.0, 90.0, 40.0, PINK, 0.5 + 0.5 * k);
            s.mono(560.0, 186.0, 84.0, "Ctrl + C", 14.0, c(INK));
        } else {
            screen(s, 30.0, 178.0, 240.0, 64.0, &if out { vec!["done".to_string()] } else { Vec::new() });
            let k = if out { 1.0 } else { 0.0 };
            s.txt(520.0, 40.0, 70.0, &tr("no"), 14.0, c(if out { PINK } else { MUTED }));
            s.arrow((480.0, 70.0), (590.0, 70.0), 0.4 + 0.6 * k, 2.0, c(if out { PINK } else { MUTED }));
            s.txt(520.0, 142.0, 60.0, &tr("yes"), 14.0, c(if out { MUTED } else { TEAL }));
        }
        return;
    }
    let (target, by) = if s.hands { (whole(s, 0, 2, &tr("Stop when x reaches"), 2.0, 500.0), s.pick(1, 2, &tr("Multiply x by"), &n0(s.v[1] + 1.0), 2) as i64 + 1) } else { (20, 2) };
    let v = climb(target, by, 11);
    let k = if s.hands { v.len() - 1 } else { ((s.t / 1.0) as usize).min(v.len() - 1) };
    let (w, m) = (format!("while x < {target}:"), format!("    x = x * {by}"));
    let over = v[k] >= target;
    src(s, 26.0, 62.0, 240.0, &["x = 1", &w, &m, "print(x)"], if s.hands { &[] } else if over { &[3] } else { &[1, 2] });
    let top = (*v.last().unwrap()).max(target) as f32;
    let (x0, base, h, step) = (306.0, 226.0, 170.0, (310.0 / v.len() as f32).min(56.0));
    s.line((x0, base), (616.0, base), 1.2, white(0.25));
    let ty = base - target as f32 / top * h;
    s.dashed((x0, ty), (616.0, ty), c(GOLD));
    for (i, x) in v.iter().take(k + 1).enumerate() {
        let bh = (*x as f32 / top * h).max(3.0);
        let bx = x0 + i as f32 * step;
        s.fill(bx + 3.0, base - bh, step - 6.0, bh, 3.0, c(if *x >= target { ORANGE } else if by == 1 { PINK } else { TEAL }));
        s.mono(bx + step / 2.0, base + 14.0, step - 1.0, &x.to_string(), 13.0, c(INK));
    }
    if by == 1 {
        s.txt(461.0, 256.0, 300.0, &tr("and so on, for ever"), 14.0, c(PINK));
        s.result = tr("x stays 1. The loop never ends.");
    } else {
        if !s.hands || over {
            s.mono(461.0, 258.0, 300.0, &format!("{} < {target}  {}", v[k], if over { "False" } else { "True" }), 15.0, c(if over { PINK } else { TEAL }));
        }
        s.result = trf("The loop ends after {} rounds. x is {}", &[&(v.len() - 1), v.last().unwrap()]);
    }
}

/// A machine with a name: values go in on the left and come out on the right.
fn machine(s: &mut Stage, x: f32, y: f32, w: f32, name: &str, work: f32) {
    s.fill(x - 10.0, y - 12.0, 12.0, 24.0, 3.0, dim(TEAL, 0.7));
    s.fill(x + w - 2.0, y - 12.0, 12.0, 24.0, 3.0, dim(ORANGE, 0.7));
    s.fill(x, y - 36.0, w, 72.0, 12.0, c(PANEL));
    s.card(x, y - 36.0, w, 72.0, PURPLE, 0.7 + 0.3 * work);
    s.mono(x + w / 2.0, y - 8.0, w - 10.0, name, 16.0, c(INK));
    for i in 0..3 {
        s.dot(x + w / 2.0 + (i as f32 - 1.0) * 13.0, y + 17.0, 3.0, dim(GOLD, 0.25 + 0.75 * work));
    }
}
fn py_function(s: &mut Stage) {
    if s.hands {
        let x = whole(s, 0, 2, &tr("Input"), -20.0, 20.0);
        let k = s.pick(1, 2, &tr("How often it is used"), &n0(s.v[1] + 1.0), 2) + 1;
        let first = format!("a = {x}");
        let mut lines = vec!["def double(x):", "    return x * 2", first.as_str()];
        lines.resize(3 + k, "a = double(a)");
        lines.push("print(a)");
        src(s, 30.0, 14.0, 250.0, &lines, &[]);
        let end = x << k;
        screen(s, 340.0, 40.0, 240.0, 72.0, &[end.to_string()]);
        // The machines in a row, each fed by the one before.
        let w = 180.0;
        let x0 = 320.0 - k as f32 * w / 2.0 - 16.0;
        for i in 0..=k {
            let vx = x0 + i as f32 * w;
            s.mono(vx + 14.0, 258.0, 52.0, &(x << i).to_string(), 20.0, c(if i == k { ORANGE } else { TEAL }));
            if i < k {
                machine(s, vx + 56.0, 258.0, 94.0, "double", 1.0);
            }
        }
        s.result = trf("{} goes in, {} comes out", &[&x, &end]);
        return;
    }
    match s.n {
        0 => {
            src(s, 40.0, 100.0, 240.0, &["def double(x):", "    return x * 2"], &[]);
            s.arrow((296.0, 136.0), (356.0, 136.0), s.on(0.8, 0.6), 2.0, white(0.5));
            let u = s.on(1.4, 0.7);
            if u > 0.02 {
                machine(s, 400.0, 136.0, 140.0, "double", 0.0);
                s.fill(385.0, 92.0, 170.0, 90.0, 0.0, c(BG).with_alpha(1.0 - u));
            }
            s.mono(366.0, 136.0, 24.0, "x", 18.0, dim(TEAL, u));
            s.mono(588.0, 136.0, 60.0, "x * 2", 15.0, dim(ORANGE, u));
        }
        1 => {
            let lit: &[usize] = if s.t < 1.2 { &[2] } else if s.t < 3.4 { &[0, 1] } else if s.t < 4.6 { &[2] } else { &[3] };
            src(s, 30.0, 36.0, 240.0, &["def double(x):", "    return x * 2", "a = double(5)", "print(a)"], lit);
            screen(s, 30.0, 182.0, 240.0, 62.0, &if s.t > 4.8 { vec!["10".to_string()] } else { Vec::new() });
            let (i, w, o) = (s.on(0.8, 1.0), s.beat(0.8), s.on(2.8, 1.0));
            let run = (1.6..3.0).contains(&s.t);
            s.mono(lerp(330.0, 420.0, i), 110.0, 40.0, "5", 24.0, dim(TEAL, 1.0 - s.on(1.6, 0.2)));
            machine(s, 390.0, 110.0, 120.0, "double", if run { w } else { 0.3 });
            s.mono(lerp(510.0, 580.0, o), 110.0, 60.0, "10", 24.0, dim(ORANGE, s.on(3.2, 0.4)));
            let b = s.on(4.0, 0.6);
            s.curve((580.0, 130.0), (490.0, 214.0), 0.2, b, 2.0, white(0.5));
            s.card(400.0, 188.0, 80.0, 52.0, TEAL, b);
            s.mono(440.0, 214.0, 70.0, "10", 22.0, dim(INK, b));
            s.mono(376.0, 214.0, 30.0, "a", 18.0, dim(MUTED, b));
        }
        _ => {
            for (i, word) in ["return", "print"].into_iter().enumerate() {
                let y = 88.0 + i as f32 * 124.0;
                let a = |s: &Stage, k: f32| s.on(0.3 + 2.6 * i as f32 + k, 0.5);
                s.mono(50.0, y, 50.0, "5", 24.0, c(TEAL));
                machine(s, 90.0, y, 120.0, word, a(s, 0.0));
                let u = a(s, 0.6);
                s.arrow((230.0, y), (290.0, y), u, 2.0, white(0.5));
                if i == 0 {
                    s.mono(322.0, y, 60.0, "10", 24.0, dim(ORANGE, u));
                    let v = a(s, 1.2);
                    s.arrow((354.0, y), (402.0, y), v, 2.0, white(0.5));
                    s.card(414.0, y - 26.0, 70.0, 52.0, BLUE, v);
                    s.mono(449.0, y, 62.0, "+ 1", 19.0, dim(INK, v));
                    s.arrow((496.0, y), (540.0, y), v, 2.0, white(0.5));
                    s.mono(576.0, y, 60.0, "11", 24.0, dim(ORANGE, v));
                } else {
                    screen(s, 300.0, y - 32.0, 100.0, 64.0, &if u > 0.9 { vec!["10".to_string()] } else { Vec::new() });
                    let v = a(s, 1.2);
                    s.dashed((408.0, y), (440.0, y), dim(PINK, v));
                    s.tick(456.0, y, false, v);
                    s.card(480.0, y - 26.0, 70.0, 52.0, MUTED, 0.5 * v);
                    s.mono(515.0, y, 62.0, "+ 1", 19.0, dim(MUTED, v));
                }
            }
        }
    }
}

/// Keys on tags, each with its value.
fn entries(s: &mut Stage, x: f32, y: f32, v: &[(&str, i64)], lit: Option<usize>, a: impl Fn(usize) -> f32) {
    for (i, (key, val)) in v.iter().enumerate() {
        let y = y + i as f32 * 56.0;
        let a = a(i);
        let on = lit == Some(i);
        s.card(x, y, 116.0, 44.0, if on { GOLD } else { BLUE }, a);
        s.dot(x + 14.0, y + 22.0, 4.0, dim(if on { GOLD } else { BLUE }, a));
        s.mono(x + 64.0, y + 22.0, 90.0, key, 17.0, dim(INK, a));
        s.arrow((x + 124.0, y + 22.0), (x + 164.0, y + 22.0), a, 2.0, white(0.5));
        s.card(x + 172.0, y, 66.0, 44.0, if on { GOLD } else { TEAL }, a);
        s.mono(x + 205.0, y + 22.0, 60.0, &val.to_string(), 20.0, dim(INK, a));
    }
}
fn py_dict(s: &mut Stage) {
    const NAMES: [&str; 3] = ["tea", "milk", "cake"];
    if s.hands {
        for (i, name) in NAMES.into_iter().enumerate() {
            let x = 40.0 + i as f32 * 110.0;
            if s.click(x, 40.0, 100.0, 44.0, &trf("Add {}", &[&name])) {
                s.v[i] = (s.v[i] + 1.0).min(9.0);
            }
            s.v[i] = s.v[i].clamp(0.0, 9.0).round();
            s.card(x, 40.0, 100.0, 44.0, BLUE, 1.0);
            s.mono(x + 50.0, 62.0, 92.0, &format!("+ {name}"), 16.0, c(INK));
        }
        let key = s.pick(3, 1, &tr("Look up"), NAMES[s.v[3].clamp(0.0, 2.0).round() as usize], 2);
        let have: Vec<(&str, i64)> = (0..3).filter(|i| s.v[*i] > 0.0).map(|i| (NAMES[i], s.v[i] as i64)).collect();
        let lit = have.iter().position(|h| h.0 == NAMES[key]);
        let line = format!("print(count[\"{}\"])", NAMES[key]);
        src(s, 40.0, 112.0, 320.0, &[&line], &[]);
        let all: usize = have.iter().map(|h| h.1 as usize).sum();
        screen(s, 40.0, 178.0, 320.0, 68.0, &[lit.map_or(format!("KeyError: '{}'", NAMES[key]), |i| have[i].1.to_string())]);
        entries(s, 384.0, 64.0, &have, lit, |_| 1.0);
        s.result = match lit {
            Some(i) => trf("{} stands {} times in a text of {} words", &[&NAMES[key], &have[i].1, &all]),
            None => trf("The key {} is not there. Python stops.", &[&NAMES[key]]),
        };
        return;
    }
    let price = [("tea", 3), ("cake", 5), ("soup", 7)];
    match s.n {
        0 => {
            let line = "price = {\"tea\": 3, \"cake\": 5, \"soup\": 7}";
            src(s, 110.0, 24.0, 420.0, &[line], &[]);
            let v: Vec<f32> = (0..3).map(|i| s.on(0.6 + 0.8 * i as f32, 0.6)).collect();
            entries(s, 200.0, 96.0, &price, None, |i| v[i]);
            let u = s.on(3.0, 0.5);
            s.txt(258.0, 274.0, 180.0, &tr("Key"), 14.0, dim(BLUE, u));
            s.txt(406.0, 274.0, 110.0, &tr("Value"), 14.0, dim(TEAL, u));
        }
        1 => {
            let second = s.t > 3.2;
            entries(s, 40.0, 66.0, &price, (!second && s.t > 0.8).then_some(1), |_| 1.0);
            src(s, 326.0, 50.0, 276.0, &["print(price[\"cake\"])", "print(\"bread\" in price)"], &[usize::from(second)]);
            let mut out = Vec::new();
            if s.t > 1.8 {
                out.push("5".to_string());
            }
            if s.t > 4.4 {
                out.push("False".into());
            }
            screen(s, 326.0, 142.0, 276.0, 82.0, &out);
        }
        _ => {
            let words = [0usize, 1, 0, 0, 1];
            let k = step_of(s, 1.1, 5);
            let half = s.t % 1.1 > 0.5 || s.t > 5.5;
            let before = |i: usize| words[..k].iter().filter(|w| **w == i).count() as i64;
            let seen = before(words[k]) > 0;
            let lines = ["count = {}", "for w in words:", "    if w in count:", "        count[w] = count[w] + 1", "    else:", "        count[w] = 1"];
            src(s, 22.0, 78.0, 322.0, &lines, if !half { &[1, 2] } else if seen { &[3] } else { &[5] });
            for (i, w) in words.into_iter().enumerate() {
                let on = i == k;
                s.card(90.0 + i as f32 * 94.0, 24.0, 84.0, 36.0, if on { GOLD } else { BLUE }, if i <= k { 1.0 } else { 0.4 });
                s.mono(132.0 + i as f32 * 94.0, 42.0, 76.0, NAMES[w], 16.0, dim(INK, if i <= k { 1.0 } else { 0.5 }));
            }
            let now: Vec<(&str, i64)> = (0..2).map(|i| (NAMES[i], before(i) + i64::from(half && words[k] == i))).filter(|e| e.1 > 0).collect();
            let lit = now.iter().position(|e| half && e.0 == NAMES[words[k]]);
            entries(s, 376.0, 112.0, &now, lit, |_| 1.0);
        }
    }
}

/// Name, meaning, code, its wrong line, the message, the repaired line, what to do.
type Fault = (&'static str, &'static str, [&'static str; 2], &'static str, &'static str, &'static str);
const FAULTS: [Fault; 4] = [
    ("NameError", mark("a name it does not know"), ["total = 5", "print(totl)"], "NameError: name 'totl' is not defined", "print(total)", mark("Spell the name as it was given")),
    ("TypeError", mark("kinds that do not fit"), ["age = 12", "print(\"Age \" + age)"], "TypeError: can only concatenate str (not \"int\") to str", "print(\"Age \" + str(age))", mark("Make the number a text with str()")),
    ("IndexError", mark("a position that is not there"), ["a = [4, 7]", "print(a[2])"], "IndexError: list index out of range", "print(a[1])", mark("Two values have the positions 0 and 1")),
    ("SyntaxError", mark("a line it cannot read"), ["x = 5", "if x > 3"], "SyntaxError: expected ':'", "if x > 3:", mark("The colon after the question was missing")),
];
/// The red text as Python shows it, shortened to its lines that matter.
fn red(s: &mut Stage, y: f32, f: &Fault, glow: Option<usize>, a: f32) {
    s.fill(30.0, y, 580.0, 72.0, 10.0, c(0x030405));
    s.frame(30.0, y, 580.0, 72.0, 10.0, dim(PINK, 0.5 * a));
    for (i, t) in ["  File \"main.py\", line 2", f.3].into_iter().enumerate() {
        let on = glow == Some(i);
        let ly = y + 22.0 + i as f32 * 28.0;
        if on {
            s.fill(36.0, ly - 12.0, 568.0, 24.0, 5.0, dim(GOLD, 0.16));
            s.fill(36.0, ly - 9.0, 3.0, 18.0, 1.5, c(GOLD));
        }
        s.code(50.0, ly, 550.0, t, 14.5, dim(if on { INK } else { PINK }, if glow.is_some() && !on { 0.6 * a } else { a }));
    }
}
fn numbered(s: &mut Stage, x: f32, y: f32, w: f32, f: &Fault, bad: bool) {
    src(s, x, y, w, &f.2, if bad { &[1] } else { &[] });
    for i in 0..2 {
        s.mono(x - 14.0, mid(y, i), 20.0, &(i + 1).to_string(), 14.0, c(if bad && i == 1 { GOLD } else { MUTED }));
    }
}
fn py_errors(s: &mut Stage) {
    if s.hands {
        let mut k = s.v[0].clamp(0.0, 3.0).round() as usize;
        for (i, f) in FAULTS.iter().enumerate() {
            let x = 30.0 + i as f32 * 146.0;
            if s.click(x, 18.0, 142.0, 34.0, f.0) {
                k = i;
            }
        }
        s.v[0] = k as f32;
        for (i, f) in FAULTS.iter().enumerate() {
            let x = 30.0 + i as f32 * 146.0;
            s.card(x, 18.0, 142.0, 34.0, if i == k { PINK } else { MUTED }, if i == k { 1.0 } else { 0.5 });
            s.mono(x + 71.0, 35.0, 134.0, f.0, 15.0, c(if i == k { INK } else { MUTED }));
        }
        let f = &FAULTS[k];
        numbered(s, 50.0, 68.0, 270.0, f, true);
        s.txt(472.0, 104.0, 260.0, &tr(f.1), 16.0, c(INK));
        red(s, 152.0, f, None, 1.0);
        s.card(30.0, 236.0, 580.0, 40.0, TEAL, 0.8);
        s.tick(50.0, 256.0, true, 1.0);
        code_line(s, 70.0, 256.0, 530.0, f.4, 14.5, 1.0);
        s.result = tr(f.5);
        return;
    }
    let f = &FAULTS[0];
    match s.n {
        0 => {
            let k = step_of(s, 1.3, 2);
            src(s, 180.0, 50.0, 280.0, &f.2, &[k]);
            let u = s.on(2.4, 0.5);
            if u > 0.02 {
                red(s, 160.0, f, None, u);
                s.tick(440.0, mid(50.0, 1), false, u);
            }
        }
        1 => {
            let second = s.t > 3.0;
            numbered(s, 180.0, 40.0, 280.0, f, second);
            red(s, 160.0, f, Some(usize::from(!second)), 1.0);
            if second {
                s.curve((262.0, 166.0), (164.0, 104.0), -0.3, s.on(3.3, 0.8), 2.2, c(GOLD));
            }
            s.txt(320.0, 258.0, 560.0, &if second { format!("2. {}", tr("Where is it?")) } else { format!("1. {}", tr("What is wrong?")) }, 16.0, c(GOLD));
        }
        _ => {
            for (i, f) in FAULTS.iter().enumerate() {
                let (x, y) = (30.0 + (i % 2) as f32 * 296.0, 26.0 + (i / 2) as f32 * 126.0);
                let a = s.on(0.2 + 1.2 * i as f32, 0.6);
                s.card(x, y, 284.0, 114.0, PINK, 0.8 * a);
                s.mono(x + 142.0, y + 22.0, 260.0, f.0, 17.0, dim(PINK, a));
                s.txt(x + 142.0, y + 50.0, 264.0, &tr(f.1), 14.0, dim(INK, a));
                s.fill(x + 14.0, y + 72.0, 256.0, 30.0, 6.0, dim(PANEL, a));
                code_line(s, x + 26.0, y + 87.0, 236.0, f.2[1], 14.0, a);
            }
        }
    }
}

const TEXTS: [&str; 3] = ["  Tea, Milk, Tea ", " I am, You are  ", "   One, two, SIX "];
/// The text after `k` steps of the chain: strip, lower, replace.
fn cleaned(text: &str, k: usize) -> String {
    let mut t = text.to_string();
    if k >= 1 { t = t.trim().to_string(); }
    if k >= 2 { t = t.to_lowercase(); }
    if k >= 3 { t = t.replace(',', ""); }
    t
}
/// A text letter by letter; a space is an empty cell.
fn letters(s: &mut Stage, x: f32, y: f32, w: f32, t: &str, col: u32, a: f32) {
    for (i, ch) in t.chars().enumerate() {
        let x = x + i as f32 * w;
        s.fill(x, y, w - 3.0, 36.0, 4.0, dim(if ch == ' ' { MUTED } else { col }, if ch == ' ' { 0.12 * a } else { 0.22 * a }));
        if ch != ' ' {
            s.mono(x + w / 2.0 - 1.5, y + 18.0, w - 4.0, &ch.to_string(), 17.0, dim(INK, a));
        }
    }
}
fn word_row(s: &mut Stage, y: f32, words: &[String], a: f32) {
    let w = 118.0;
    let x0 = 320.0 - words.len() as f32 * w / 2.0 + 4.0;
    s.mono(x0 - 16.0, y + 22.0, 16.0, "[", 26.0, dim(MUTED, a));
    s.mono(x0 + words.len() as f32 * w + 8.0, y + 22.0, 16.0, "]", 26.0, dim(MUTED, a));
    for (i, t) in words.iter().enumerate() {
        s.card(x0 + i as f32 * w, y, w - 8.0, 44.0, BLUE, a);
        s.mono(x0 + i as f32 * w + w / 2.0 - 4.0, y + 22.0, w - 14.0, &format!("\"{t}\""), 16.0, dim(INK, a));
    }
}
fn py_text(s: &mut Stage) {
    const ORDERS: [&str; 5] = ["text.strip()", "text.lower()", "text.replace(\",\", \"\")", "text.split()", "\"-\".join(words)"];
    let cw = 29.0;
    let mid_x = |t: &str| 320.0 - t.chars().count() as f32 * cw / 2.0;
    if !s.hands && s.n == 0 {
        let text = TEXTS[0];
        let k = (s.t / 2.2) as usize;
        src(s, 200.0, 30.0, 240.0, &ORDERS[..2], &[k.clamp(1, 2) - 1]);
        let gone = s.on(2.2, 0.7);
        let shown = cleaned(text, if s.t > 4.4 { 2 } else { 1 });
        let x = mid_x(text);
        letters(s, x, 126.0, cw, text, BLUE, 0.6);
        // The empty ends fall away.
        for i in [0usize, 1, 16] {
            s.frame(x + i as f32 * cw, 126.0, cw - 3.0, 36.0, 4.0, dim(PINK, 0.9 * (1.0 - gone * 0.4)));
        }
        s.arrow((320.0, 170.0), (320.0, 196.0), gone, 2.0, white(0.5));
        letters(s, mid_x(&shown), 206.0, cw, &shown, if s.t > 4.4 { GOLD } else { BLUE }, gone);
        return;
    }
    if !s.hands && s.n == 1 {
        let words: Vec<String> = ["tea", "milk", "cake"].iter().map(|x| x.to_string()).collect();
        letters(s, mid_x("tea milk cake"), 24.0, cw, "tea milk cake", BLUE, 1.0);
        let (a, b) = (s.on(0.8, 0.6), s.on(3.4, 0.6));
        s.arrow((320.0, 64.0), (320.0, 114.0), a, 2.0, white(0.5));
        code_line(s, 350.0, 88.0, 240.0, ORDERS[3], 15.0, a);
        word_row(s, 122.0, &words, a);
        s.arrow((320.0, 172.0), (320.0, 222.0), b, 2.0, white(0.5));
        code_line(s, 350.0, 196.0, 240.0, ORDERS[4], 15.0, b);
        letters(s, mid_x("tea-milk-cake"), 230.0, cw, "tea-milk-cake", BLUE, b);
        return;
    }
    let (which, k) = if s.hands {
        let i = s.pick(0, 2, &tr("Text"), &(s.v[0].clamp(0.0, 2.0).round() as usize + 1).to_string(), 2);
        (i, s.pick(1, 2, &tr("Step"), &n0(s.v[1]), 5))
    } else {
        (0, step_of(s, 1.3, 5))
    };
    let text = TEXTS[which];
    // The chain on the left, the text as it is now on the right.
    let lines = ORDERS.map(|o| o.to_string());
    let show: Vec<&str> = lines.iter().take(if s.hands { 5 } else { 4 }).map(String::as_str).collect();
    src(s, 24.0, 22.0, 240.0, &show, if k == 0 { &[] } else { std::slice::from_ref(&[0usize, 1, 2, 3, 4][k - 1]) });
    let words: Vec<String> = cleaned(text, 3).split_whitespace().map(String::from).collect();
    let before = cleaned(text, 0);
    s.txt(450.0, 40.0, 320.0, &tr("At the start"), 14.0, c(MUTED));
    letters(s, 450.0 - before.chars().count() as f32 * 9.5, 58.0, 19.0, &before, BLUE, 0.7);
    s.arrow((450.0, 104.0), (450.0, 168.0), 1.0, 2.0, white(0.4));
    let now = match k {
        0..=3 => cleaned(text, k),
        4 => String::new(),
        _ => words.join("-"),
    };
    if k == 4 {
        word_row(s, 200.0, &words, 1.0);
        s.result = trf("A list of {} words", &[&words.len()]);
    } else {
        letters(s, mid_x(&now), 204.0, cw, &now, if k == 0 { BLUE } else { GOLD }, 1.0);
        s.result = trf("{} characters", &[&now.chars().count()]);
    }
}

const CITIES: [(&str, i64); 5] = [("Oslo", 4), ("Rome", 18), ("Cairo", 27), ("Lima", 21), ("Paris", 12)];
/// The table of cities: which rows are read, kept and thrown away.
fn cities(s: &mut Stage, x: f32, y: f32, state: impl Fn(usize) -> u32, a: impl Fn(usize) -> f32) {
    s.mono(x + 62.0, y - 14.0, 100.0, "city", 14.0, c(BLUE));
    s.mono(x + 176.0, y - 14.0, 90.0, "temp", 14.0, c(BLUE));
    for (i, (city, t)) in CITIES.into_iter().enumerate() {
        let (col, a, ry) = (state(i), a(i), y + i as f32 * 36.0);
        s.card(x, ry, 230.0, 32.0, col, a);
        s.mono(x + 62.0, ry + 16.0, 100.0, city, 15.0, dim(INK, a));
        s.mono(x + 176.0, ry + 16.0, 90.0, &t.to_string(), 15.0, dim(INK, a));
    }
}
fn py_table(s: &mut Stage) {
    if !s.hands && s.n == 0 {
        src(s, 24.0, 56.0, 316.0, &["rows = [", " {\"city\": \"Oslo\", \"temp\": 4},", " {\"city\": \"Rome\", \"temp\": 18},", " {\"city\": \"Cairo\", \"temp\": 27},", "]"], &[1 + step_of(s, 1.4, 3)]);
        let v: Vec<f32> = (0..5).map(|i| s.on(0.2 + 1.4 * i.min(3) as f32 + 0.3 * i as f32, 0.5)).collect();
        let k = step_of(s, 1.4, 3);
        cities(s, 376.0, 62.0, |i| if i == k { GOLD } else { TEAL }, |i| v[i]);
        return;
    }
    let limit = if s.hands { whole(s, 0, 1, &tr("Limit"), 0.0, 30.0) } else { 15 };
    let keep = |i: usize| CITIES[i].1 > limit;
    let kept: Vec<i64> = (0..5).filter(|i| keep(*i)).map(|i| CITIES[i].1).collect();
    let ask = format!("    if r[\"temp\"] > {limit}:");
    if !s.hands && s.n == 1 {
        let at = (s.t / 1.1) as usize;
        let half = s.t % 1.1 > 0.5;
        src(s, 24.0, 76.0, 300.0, &["warm = []", "for r in rows:", &ask, "        warm.append(r)"], if at > 4 { &[] } else if half && keep(at) { &[3] } else { &[1, 2] });
        cities(s, 366.0, 62.0, |i| if i == at { GOLD } else if i > at { BLUE } else if keep(i) { TEAL } else { MUTED }, |i| if i < at && !keep(i) { 0.35 } else { 1.0 });
        for i in 0..5 {
            if i < at || (i == at && half) {
                s.tick(616.0, 78.0 + i as f32 * 36.0, keep(i), 1.0);
            }
        }
        return;
    }
    let sum: i64 = kept.iter().sum();
    let k = if s.hands { kept.len() } else { ((s.t / 1.1) as usize).min(kept.len()) };
    let part: i64 = kept[..k].iter().sum();
    cities(s, 40.0, 54.0, |i| if keep(i) { TEAL } else { MUTED }, |i| if keep(i) { 1.0 } else { 0.35 });
    if s.hands {
        src(s, 316.0, 34.0, 290.0, &["for r in rows:", &ask, "        warm.append(r)"], &[]);
    } else {
        src(s, 316.0, 34.0, 290.0, &["total = 0", "for r in warm:", "    total = total + r[\"temp\"]", "print(total / len(warm))"], if k < kept.len() { &[1, 2] } else { &[3] });
    }
    if kept.is_empty() {
        s.txt(461.0, 190.0, 280.0, &tr("No row is left, so there is no mean"), 16.0, c(PINK));
        s.result = tr("No row is left, so there is no mean");
        return;
    }
    let shown = kept[..k].iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" + ");
    s.mono(461.0, 180.0, 290.0, &if k == 0 { "0".into() } else if k == 1 { part.to_string() } else { format!("{shown} = {part}") }, 16.0, c(INK));
    if k == kept.len() {
        let u = s.on(1.1 * k as f32 + 0.6, 0.5);
        let mean = point(sum as f64 / kept.len() as f64);
        s.mono(461.0, 206.0, 290.0, &format!("{sum} / {}", kept.len()), 16.0, dim(MUTED, u));
        s.mono(461.0, 240.0, 200.0, &mean, 28.0, dim(ORANGE, u));
        s.result = trf("{} of {} rows kept, mean {}", &[&kept.len(), &5, &mean]);
    }
}

const NUMS: [i64; 6] = [2, 5, 1, 4, 3, 6];
/// Numbers in a grid, three to a row.
fn grid(s: &mut Stage, x: f32, y: f32, v: &[i64], col: u32, a: f32) {
    for (i, t) in v.iter().enumerate() {
        let (cx, cy) = (x + (i % 3) as f32 * 58.0, y + (i / 3) as f32 * 58.0);
        s.card(cx, cy, 52.0, 52.0, col, a);
        s.mono(cx + 26.0, cy + 26.0, 48.0, &t.to_string(), 18.0, dim(INK, a));
    }
}
fn py_arrays(s: &mut Stage) {
    if !s.hands && s.n == 0 {
        src(s, 130.0, 40.0, 380.0, &["import numpy as np", "a = np.array([2, 5, 1, 4, 3, 6])"], &[step_of(s, 2.4, 2)]);
        for (i, t) in NUMS.into_iter().enumerate() {
            let u = s.on(2.4 + 0.15 * i as f32, 0.5);
            let x = 134.0 + i as f32 * 62.0;
            // One block without gaps.
            s.fill(x, 160.0, 61.0, 58.0, 0.0, dim(TEAL, 0.24 * u));
            s.mono(x + 30.0, 189.0, 54.0, &t.to_string(), 22.0, dim(INK, u));
        }
        s.frame(134.0, 160.0, 371.0, 58.0, 4.0, dim(TEAL, 0.7 * s.on(3.4, 0.5)));
        s.mono(320.0, 240.0, 40.0, "a", 17.0, dim(MUTED, s.on(3.4, 0.5)));
        return;
    }
    if !s.hands && s.n == 1 {
        for (side, x) in [(0, 30.0), (1, 334.0)] {
            s.txt(x + 138.0, 28.0, 270.0, &tr(["One after another", "All at once"][side]), 16.0, c([MUTED, GOLD][side]));
            let lines: &[&str] = if side == 0 { &["for x in a:", "    b.append(x * 3)"] } else { &["b = a * 3"] };
            src(s, x, 48.0, 276.0, lines, &[]);
            for (i, t) in NUMS.into_iter().enumerate() {
                let cx = x + i as f32 * 46.0;
                let u = if side == 0 { s.on(0.6 + 0.8 * i as f32, 0.4) } else { s.on(1.0, 0.6) };
                s.card(cx, 146.0, 40.0, 40.0, TEAL, 1.0);
                s.mono(cx + 20.0, 166.0, 36.0, &t.to_string(), 16.0, c(INK));
                s.arrow((cx + 20.0, 189.0), (cx + 20.0, 211.0), u, 1.8, c(GOLD));
                s.card(cx, 214.0, 40.0, 40.0, ORANGE, u);
                s.mono(cx + 20.0, 234.0, 36.0, &(t * 3).to_string(), 16.0, dim(INK, u));
            }
        }
        return;
    }
    if !s.hands {
        grid(s, 80.0, 88.0, &NUMS, TEAL, 1.0);
        let u = s.on(0.6, 0.7);
        s.arrow((66.0, 90.0), (66.0, 196.0), u, 2.0, c(GOLD));
        s.mono(46.0, 143.0, 24.0, "2", 20.0, dim(GOLD, u));
        let v = s.on(1.4, 0.7);
        s.arrow((82.0, 74.0), (248.0, 74.0), v, 2.0, c(GOLD));
        s.mono(165.0, 54.0, 40.0, "3", 20.0, dim(GOLD, v));
        s.mono(165.0, 228.0, 200.0, "(2, 3)", 20.0, dim(INK, s.on(2.0, 0.5)));
        // A walker and a runner on the same way.
        let t = s.turn(6.0) * 6.0;
        for (i, (name, all)) in [(tr("Python loop"), 5.4), ("NumPy".to_string(), 0.4)].into_iter().enumerate() {
            let y = 116.0 + i as f32 * 84.0;
            let k = (t / all).min(1.0);
            s.left(340.0, y - 22.0, 250.0, &name, 14.5, c(if i == 0 { MUTED } else { GOLD }));
            s.fill(340.0, y - 6.0, 250.0, 12.0, 6.0, white(0.1));
            s.fill(340.0, y - 6.0, (250.0 * k).max(12.0), 12.0, 6.0, c(if i == 0 { MUTED } else { GOLD }));
            if k >= 1.0 {
                s.tick(610.0, y, true, 1.0);
            }
        }
        return;
    }
    let (m, p) = (whole(s, 0, 2, &tr("Multiply by"), -5.0, 10.0), whole(s, 1, 2, &tr("Add"), -10.0, 10.0));
    let line = if p < 0 { format!("b = a * {m} - {}", -p) } else { format!("b = a * {m} + {p}") };
    src(s, 200.0, 26.0, 240.0, &[&line], &[]);
    let out: Vec<i64> = NUMS.iter().map(|x| x * m + p).collect();
    grid(s, 70.0, 104.0, &NUMS, TEAL, 1.0);
    s.arrow((262.0, 159.0), (380.0, 159.0), 1.0, 2.4, c(GOLD));
    grid(s, 400.0, 104.0, &out, ORANGE, 1.0);
    s.mono(154.0, 244.0, 150.0, "a", 17.0, c(MUTED));
    s.mono(484.0, 244.0, 150.0, "b", 17.0, c(MUTED));
    s.result = trf("One line, {} numbers changed. The shape stays (2, 3).", &[&6]);
}

/// Animals with their weight: is it a dog?
const ANIMALS: [(i64, bool); 8] = [(3, false), (4, false), (5, false), (7, false), (6, true), (9, true), (14, true), (20, true)];
fn score(limit: i64) -> usize {
    ANIMALS.iter().filter(|(w, dog)| (*w > limit) == *dog).count()
}
fn kind(dog: bool) -> (&'static str, u32) {
    if dog { ("dog", BLUE) } else { ("cat", PINK) }
}
fn py_program(s: &mut Stage) {
    if !s.hands && s.n == 0 {
        let k = (s.t / 2.6) as usize % 2;
        let w = [4, 9][k];
        let u = (s.t % 2.6) / 2.6;
        let (name, col) = kind(w > 7);
        src(s, 30.0, 78.0, 260.0, &["def guess(weight):", "    if weight > 7:", "        return \"dog\"", "    return \"cat\""], if u < 0.35 { &[1] } else if w > 7 { &[2] } else { &[3] });
        s.mono(334.0, 140.0, 66.0, &format!("{w} kg"), 18.0, c(TEAL));
        machine(s, 390.0, 140.0, 110.0, "guess", if u < 0.35 { 1.0 } else { 0.3 });
        if u > 0.35 {
            s.card(528.0, 116.0, 84.0, 48.0, col, 1.0);
            s.txt(570.0, 140.0, 76.0, &tr(name), 17.0, c(INK));
        }
        return;
    }
    if !s.hands && s.n == 1 {
        let k = step_of(s, 0.8, 8);
        src(s, 20.0, 66.0, 300.0, &["right = 0", "for a in animals:", "    if guess(a[0]) == a[1]:", "        right = right + 1", "print(right)"], if s.t > 6.6 { &[4] } else { &[1, 2, 3] });
        let mut right = 0;
        for (i, (w, dog)) in ANIMALS.into_iter().enumerate() {
            let (x, y) = (344.0 + (i % 2) as f32 * 138.0, 32.0 + (i / 2) as f32 * 46.0);
            let ok = (w > 7) == dog;
            let seen = i <= k;
            s.card(x, y, 130.0, 38.0, if i == k { GOLD } else { kind(dog).1 }, if seen { 1.0 } else { 0.35 });
            s.mono(x + 26.0, y + 19.0, 32.0, &w.to_string(), 16.0, dim(INK, if seen { 1.0 } else { 0.5 }));
            s.txt(x + 73.0, y + 19.0, 56.0, &tr(kind(dog).0), 14.0, dim(INK, if seen { 1.0 } else { 0.5 }));
            if seen {
                s.tick(x + 114.0, y + 19.0, ok, 1.0);
                right += usize::from(ok);
            }
        }
        s.mono(478.0, 242.0, 200.0, &format!("right = {right}"), 20.0, c(ORANGE));
        return;
    }
    let limit = if s.hands { whole(s, 0, 1, &tr("Limit"), 0.0, 21.0) } else { ((s.t / 0.4) as i64).min(21) };
    let best = (0..=21).map(score).max().unwrap_or(0);
    let x = |w: f32| 60.0 + w / 21.5 * 520.0;
    let lx = x(limit as f32 + 0.5);
    let line = format!("    if weight > {limit}:");
    src(s, 60.0, 18.0, 250.0, &[&line], &[]);
    s.mono(470.0, 41.0, 220.0, &format!("{} / 8", score(limit)), 28.0, c(if score(limit) == best { TEAL } else { ORANGE }));
    // The animals on a scale, coloured as what they are; the ground as what is guessed.
    s.fill(x(0.0), 84.0, lx - x(0.0), 72.0, 6.0, dim(PINK, 0.12));
    s.fill(lx, 84.0, 580.0 - lx, 72.0, 6.0, dim(BLUE, 0.12));
    s.line((lx, 78.0), (lx, 162.0), 2.6, c(GOLD));
    for (w, dog) in ANIMALS {
        let ok = (w > limit) == dog;
        s.dot(x(w as f32), 110.0, 9.0, c(kind(dog).1));
        if !ok {
            s.ring(x(w as f32), 110.0, 13.0, 2.0, c(INK));
        }
        s.mono(x(w as f32), 138.0, 23.0, &w.to_string(), 13.0, c(INK));
    }
    for (i, dog) in [false, true].into_iter().enumerate() {
        s.dot(236.0 + i as f32 * 110.0, 176.0, 5.0, c(kind(dog).1));
        s.txt(284.0 + i as f32 * 110.0, 176.0, 78.0, &tr(kind(dog).0), 13.0, c(MUTED));
    }
    // How many are right with each limit.
    for i in 0..=21i64 {
        let h = score(i) as f32 / 8.0 * 72.0;
        let seen = s.hands || i <= limit;
        s.fill(x(i as f32 + 0.5) - 9.0, 268.0 - h, 18.0, h, 2.5, dim(if i == limit { GOLD } else if score(i) == best { TEAL } else { ORANGE }, if seen { if i == limit { 1.0 } else { 0.6 } } else { 0.08 }));
    }
    s.result = if score(limit) == best { trf("{} of {} right. No limit does better.", &[&score(limit), &8]) } else { trf("{} of {} right", &[&score(limit), &8]) };
}
