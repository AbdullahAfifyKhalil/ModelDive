//! Behaviours to look for in a model: texts that have it, and texts about the same
//! things that do not. Everything found and changed comes from the difference between the two.

use super::super::f3d_concept::{NEG, POS};
use super::super::relies_input::{self as input, Field};
use super::run::Body;
use crate::lang::mark;

/// (name, with it, without it).
pub const READY: [(&str, &str, &str); 5] = [
    (mark("Cheerful / Gloomy"), POS, NEG),
    (
        mark("Formal / Casual"),
        "Dear Sir or Madam, I am writing to request further information.
We regret to inform you that the meeting has been postponed.
Please find the enclosed documents for your consideration.
I would be most grateful for your prompt attention to this matter.
The committee hereby approves the proposal as submitted.
Kindly confirm your attendance at your earliest convenience.",
        "hey, can you tell me a bit more about that thing?
so yeah, the meeting's off, we'll do it later
here's the stuff you asked for, have a look
could you sort this out soon? thanks a bunch
yep, we're cool with the plan, go for it
let me know if you're coming, ok?",
    ),
    (
        mark("Sure / Careful"),
        "This is certainly the right answer, there is no doubt.
It will definitely rain tomorrow.
Everyone knows that this method always works.
The result is absolutely clear and final.
She is without question the best player.
There is only one explanation, and this is it.",
        "This may be the right answer, though I am not sure.
It might rain tomorrow, but it is hard to say.
This method seems to work in some cases.
The result is uncertain and needs more checks.
She could be one of the better players.
There may be other explanations that we have missed.",
    ),
    (
        mark("Polite / Rude"),
        "Thank you so much for waiting, I really appreciate it.
Would you mind closing the door, please?
I am sorry, I did not understand; could you repeat that?
That is a good point, thank you for sharing it.
Please take your time, there is no hurry at all.
It was a pleasure to talk with you today.",
        "You waited? So what, that is your problem.
Close the door, now.
What? Speak up, you make no sense.
That is a stupid point, nobody asked you.
Hurry up, you are wasting my time.
Talking to you was a complete waste of a day.",
    ),
    (
        mark("Story / Facts"),
        "Once upon a time a little fox lived at the edge of the wood.
The old sailor lit his pipe and began to tell his tale.
She opened the door, and there stood the stranger from her dream.
Deep under the mountain the dragon turned in its sleep.
The boy ran through the snow until the lights of the village appeared.
And so the queen set out alone, with only a lantern.",
        "The red fox is a mammal found across the northern hemisphere.
Tobacco was brought to Europe in the sixteenth century.
A door is a movable barrier that closes an entrance.
Mountains form where two plates of the crust collide.
Snow falls when water vapour freezes in cold clouds.
A lantern is a portable light with a protective case.",
    ),
];

/// Even digits against odd ones, which both shipped networks tell apart inside, and round ones (0, 6,
/// 8, 9) against straight ones (1, 4, 7), which they do not: by their places among the ten.
const DIGITS: [(&str, &str, &str); 2] = [(mark("Even / Odd digits"), "#1\n#3\n#5\n#7\n#9", "#2\n#4\n#6\n#8\n#10"), (mark("Round / Straight digits"), "#1\n#7\n#9\n#10", "#2\n#5\n#8")];
const WAVES: [(&str, &str, &str); 1] = [(mark("Two waves / The other two"), "#1\n#2", "#3\n#4")];
/// Kinds whose own examples are counted.
const COUNTED: [(&str, &str, &str); 1] = [(mark("The first examples / The next ones"), "#1\n#2\n#3", "#4\n#5\n#6")];

/// The behaviours offered for a kind of model: (name, with it, without it).
pub fn ready(b: &Body) -> &'static [(&'static str, &'static str, &'static str)] {
    let Body::Any(h) = b else { return &READY };
    match input::fields(h) {
        (_, _, Some("Digit")) => &DIGITS,
        (Field::Text, ..) => &READY,
        (_, _, Some("Wave")) => &WAVES,
        (_, _, Some(_)) => &COUNTED,
        _ => &[],
    }
}

pub fn lines(s: &str) -> Vec<String> {
    s.lines().map(str::trim).filter(|l| !l.is_empty()).map(str::to_string).collect()
}
