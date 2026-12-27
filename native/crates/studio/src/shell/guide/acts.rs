//! The most important things to do on every page: two to four each, in the order a person new to
//! the page would do them. `on` names the control as the page labels it (English; the running
//! language is looked up), with others to fall back on after a `|`; see `super::find`.

use crate::lang::mark;

/// How an act is played over its control.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Do {
    /// Press it.
    Press,
    /// Write this into it.
    Type(&'static str),
    /// Move its knob.
    Slide,
    /// Open its list and take a line.
    Choose,
    /// Hold and pull, to turn a picture (shares of the control's width and height).
    Drag(f32, f32),
    /// Take a piece and carry it somewhere else.
    Carry(f32, f32),
    /// Drop a file on it.
    Drop,
    /// Go over it with the pointer.
    Look,
}

#[derive(Debug, PartialEq)]
pub struct Act {
    pub on: &'static str,
    pub how: Do,
    pub say: &'static str,
}

const fn act(on: &'static str, how: Do, say: &'static str) -> Act {
    Act { on, how, say }
}

use Do::*;

const ASK: Do = Type(mark("The capital of France is"));
const TURN: Do = Drag(0.22, 0.05);

macro_rules! pages {
    ($($name:literal => [$($on:literal, $how:expr, $say:literal;)*])*) => {
        /// What a page shows the first time it is opened; empty for a page that needs no showing.
        pub fn acts(page: &str) -> &'static [Act] {
            match page {
                $($name => { const A: &[Act] = &[$(act($on, $how, mark($say))),*]; A })*
                _ => &[],
            }
        }
        /// Every page that shows something.
        #[cfg(test)]
        pub const PAGES: &[&str] = &[$($name),*];
    };
}

pages! {
    "Home" => [
        "Try Demo Model (Instant)", Press, "Start here: a small model opens at once, without a download.";
        "Open a model…", Drop, "Or drop a model file anywhere on this window to open it.";
        "Take a model apart", Press, "Mindbreaker takes a model apart, so you can change its pieces.";
    ]
    "Hugging Face" => [
        "@field", Type(mark("a small chat model")), "Write what you are looking for. Millions of models are here.";
        "@choice|@tab2|@item", Look, "Choose the kind of model, and see its size before you download it.";
    ]
    "Kaggle" => [
        "@field", Type(mark("flowers")), "Search Kaggle for models and data here.";
        "@item|@button3", Look, "Choose a result to see what is in it, then open it.";
    ]
    // ---- the model's file ----
    "Overview" => [
        "Watch Live|See it think live", Press, "Press here to see the model at work, step by step.";
        "Headset", Press, "Or walk around inside it with a headset.";
        "Next: Tokenizer|Interactive Tutorial", Press, "This button always takes you to a good next page.";
    ]
    "Tensors" => [
        "Filter tensors (e.g. layers.3 or attn)|@field", Type("weight"), "Write part of a name to find a group of weights.";
        "@item2|@item", Press, "Choose one, and its numbers show beside the list.";
        "Picture", Press, "See the weights as a picture instead of numbers.";
        "Spectrum", Press, "The spectrum shows how much of the matrix is really used.";
    ]
    "Architecture" => [
        "@picture|@page", Look, "Every part of the model is a box. Click one to read what it does.";
        "@picture|@page", Drag(0.15, 0.1), "Pull to move the plan, scroll to come closer.";
    ]
    "Architecture map" => [
        "@picture|@page", Drag(0.15, 0.1), "Pull the map to move it. Click a part to read what it does.";
        "+", Press, "Come closer with these buttons, or by scrolling.";
        "Examples", Press, "Other kinds of models are here to compare with yours.";
    ]
    "Model MRI" => [
        "Scan the weights", Press, "Scan every weight, slice by slice.";
        "Fly through", Press, "Fly through the layers from the first to the last.";
        "@picture|@page", TURN, "Hold and pull to turn the model round.";
    ]
    "Math" => [
        "Intermediate|Beginner", Press, "Choose how deep the explanations go.";
        "@page", Look, "These equations use your model's real sizes. Move over a sign to see what it means.";
        "Visual Glossary", Press, "Every word you do not know is explained here with a picture.";
    ]
    "Health" => [
        "Report", Look, "The report says in words whether anything is wrong with the weights.";
        "Largest|Mean size", Press, "See this for every layer. One that stands out deserves a look.";
        "Spectra", Press, "Spectra compare how the layers use their weights.";
    ]
    "Trust" => [
        "Safety", Look, "Can the file run hidden code? The answer is here.";
        "Provenance and licence", Press, "Where the model comes from, and what you may do with it.";
        "Export report…", Press, "Save all of it as a report.";
    ]
    "Model card" => [
        "Check it now", Press, "Check what the card says against the file itself.";
        "Fill it", Press, "Fill an empty part with what is known about the model.";
        "Save Markdown", Press, "Save the card, ready to publish.";
    ]
    "Deploy" => [
        "Machines", Press, "Choose where the model will run. Here you see where it fits.";
        "Commands", Press, "Copy the commands that start it there.";
        "Does it answer", Press, "Then test that it really answers.";
    ]
    "Experts" => [
        "@tab|@slider|@page", Look, "See which experts the model has, and how big each one is.";
        "@picture|@page", Look, "Move over one to read its numbers.";
    ]
    "Tokenizer" => [
        "Text to cut into tokens|@field", Type(mark("Hello, world!")), "Write anything, and see how the model cuts it into tokens.";
        "What each language costs", Press, "See which languages need more tokens for the same words.";
        "The whole vocabulary", Press, "Look through every token the model knows.";
    ]
    "Embeddings" => [
        "@picture|@page", TURN, "Every point is a word. Hold and pull to turn the cloud.";
        "Find a token…|@field", Type(mark("cat")), "Write a word to find it. Words near it mean nearly the same.";
        "Flat", Press, "Or see the same words on a flat map.";
    ]
    "Embedding space" => [
        "Map the embedding space", Press, "Lay out the words as points in space.";
        "Word|@field2", Type(mark("cat")), "Find a word among them.";
        "Steer and re-run", Press, "Push the model toward a word, and see how its answer changes.";
    ]
    "Tokenization space" => [
        "Text|@field", Type(mark("Hello, world!")), "Write a text. Each token becomes a block you can look at.";
        "@picture|@page", TURN, "Hold and pull to turn it, scroll to come closer.";
    ]
    // ---- learning ----
    "Start here" => [
        "Start|Go on", Press, "Start with the first lesson. Each one is short and has a moving picture.";
        "Find my level", Press, "Know some of it already? A few questions find your place.";
        "Voice on|Voice off", Press, "Lessons can be read aloud. Turn the voice on or off here.";
        "Practice", Press, "Practice what you learned with short exercises.";
    ]
    "Code lab" => [
        "Say hello|@button2", Press, "Choose an exercise from this list.";
        "@field|@page", Type("print(\"Hello\")"), "Write your program here.";
        "Run|Check", Press, "Run it and see what it prints. Nothing on your computer can break.";
        "Step by step", Press, "Or go through it line by line and watch every value.";
    ]
    "Tutorial" => [
        "Next step", Press, "Go through the picture one step at a time.";
        "Narrate", Press, "Have it read aloud as it plays.";
        "Glossary", Press, "Look up any word here. Each has its own picture.";
    ]
    "Explain this screen" => [
        "Explain this screen|@choice", Choose, "Choose any page of the app.";
        "Student|Newcomer", Press, "Choose who the explanation is for.";
        "✦ Ask the assistant", Press, "Still not clear? Ask in your own words.";
    ]
    "Guided investigations" => [
        "Where did this model come from?|@button", Press, "Choose a question about the model.";
        "Investigate", Press, "The app then does each step of the search, and shows what it found.";
        "My own question", Press, "Or ask a question of your own.";
    ]
    "Algorithms" => [
        "Search algorithms|@field", Type(mark("sort")), "Search more than a thousand algorithms.";
        "Picture", Look, "Watch it run, step by step.";
        "Size|@slider", Slide, "Change the size, and see how much more work it takes.";
        "Equations", Press, "The same steps as equations.";
    ]
    // ---- running it ----
    "Live" => [
        "Ask the model something and watch|@field", ASK, "Ask the model something.";
        "Go", Press, "Watch it think: every word goes up through the layers.";
        "Next step|Pause", Press, "Stop whenever you like, and go step by step.";
        "Creativity|@slider", Slide, "More creativity gives more surprising words.";
    ]
    "Live network" => [
        "A picture (png, jpg…) — or drop one on this window|@field", Drop, "Drop your own file here, or keep the example.";
        "Run", Press, "Run it, and see the numbers go through every layer.";
        "Next step|Play", Press, "Go step by step to see what each layer does.";
    ]
    "Chat" => [
        "Message the model…|@field", Type(mark("Explain gravity in one sentence")), "Write a message. Enter sends it.";
        "Creativity|@slider", Slide, "Low is careful, high is more surprising.";
        "Colour tokens by confidence", Press, "Colour the words by how sure the model was of each.";
        "New conversation", Press, "Start again with nothing in its memory.";
    ]
    "Encode" => [
        "@field", Type(mark("The cat sits on the mat")), "Write a text, and the model turns it into numbers that hold its meaning.";
        "Run|Encode|Compare|@button", Press, "Run it to see which texts mean nearly the same.";
        "@tab2|@picture", Press, "See the result in another way.";
    ]
    "Text to text" => [
        "@field", Type("translate English to German: Good morning"), "Write a task and a text, in one line.";
        "Run|Go|Write|@button", Press, "The model reads all of it first, then writes its answer.";
        "@picture|@tab2|@slider", Look, "See which words it looked at for each word it wrote.";
    ]
    "Listen" => [
        "@field|Choose…", Drop, "Drop a recording here, or use the example.";
        "Listen", Press, "The model writes down what it hears.";
        "@picture|@slider|@page", Look, "See the sound as the model sees it.";
    ]
    "Speak" => [
        "@field", Type(mark("Good morning! How are you?")), "Write what it should say.";
        "Speak|Run|Say it|@button", Press, "Listen to the voice. It is made on your computer.";
        "@choice|@slider", Look, "Choose another voice or speed.";
    ]
    "Forecast" => [
        "Open CSV…|@field", Drop, "Drop a table of numbers over time here, or use the example.";
        "Forecast", Press, "The model says how the line goes on, and how sure it is.";
        "@slider|@choice", Slide, "Choose how far it looks ahead.";
    ]
    "Graph" => [
        "@picture|@page", TURN, "Every dot is one thing, every line a link. Pull to look around, click a dot to choose it.";
        "@slider", Slide, "Go from layer to layer: dots learn from the dots they are linked to.";
        "Embedding map|@tab2", Press, "See which dots the model thinks are alike.";
    ]
    "Recommend" => [
        "@slider|@field", Look, "Choose a person, or write what somebody has liked so far.";
        "top items|@tab", Press, "The model says what they may like next.";
        "explain|@tab2", Press, "See what each earlier choice did for the answer.";
    ]
    "See" => [
        "@field|Choose…", Drop, "Drop a picture here, or use the example.";
        "Look|Run|@button2", Press, "The model says what it sees.";
        "@picture|@slider|@page", Look, "See which parts of the picture it looked at.";
    ]
    "Generate" => [
        "What to draw", Type(mark("a red fox in the snow")), "Say what the picture should show.";
        "Generate", Press, "Watch the picture come out of noise, step by step.";
        "Next", Press, "Every number gives another picture. Press for the next one.";
        "Interpolate", Press, "Watch one picture turn slowly into another.";
    ]
    "Perplexity" => [
        "Text to score|@field", Type(mark("The cat sits on the mat")), "Write or paste a text.";
        "Measure", Press, "See how surprising each word is for the model. Lower is better.";
        "Two texts", Press, "Compare two texts, such as one with a mistake and one without.";
    ]
    "Calibration" => [
        "Flower predictions|Choose…", Press, "Take the example, or a file with a model's answers.";
        "Analyse", Press, "When it says 90% sure, is it right 9 times out of 10? This finds out.";
        "Confident mistakes", Press, "See where it was sure and still wrong.";
    ]
    "Eval" => [
        "Quiz (eval set)|Choose…", Press, "Take the example quiz, or a file of your own questions.";
        "Run", Press, "The model answers every question, and you see its score.";
        "Automatic|@tab", Look, "The way of marking is chosen for you. Change it here.";
    ]
    "Failures" => [
        "Open Eval", Press, "Test the model in Eval first.";
        "Refresh|@item|@button", Look, "Its wrong answers gather here, sorted by kind of mistake.";
    ]
    "Profiler" => [
        "Measure", Press, "Measure where the time goes, layer by layer.";
        "@item2|@list|@picture", Look, "The slowest parts come first.";
        "Prompt", Press, "Reading a prompt and writing a word cost different work. Compare them.";
    ]
    "Serve" => [
        "Turn on", Press, "Turn it on, and other programs on this computer can use the model.";
        "Copy cURL|Copy", Press, "Copy a line to try it in a terminal.";
        "Quick test", Press, "Or test it here at once.";
        "Copy MCP config", Press, "Connect an AI assistant with this.";
    ]
    "Watch mode" => [
        "File or folder to watch|@field", Drop, "Choose a model file or a folder to keep an eye on.";
        "Start watching", Press, "Whenever it changes, you see what changed in the weights.";
    ]
    "Headset" => [
        "Turn on with Wi-Fi", Press, "Turn it on. Headset and computer must be on the same Wi-Fi.";
        "@picture|@page", Look, "Then open the address shown here in the headset, and walk into the model.";
    ]
    "Models" => [
        "Add the small demo model|Browse…", Press, "Add two or more models here.";
        "The same prompt for every model|@field2", ASK, "Write one question for all of them.";
        "Run all", Press, "They answer side by side.";
    ]
    "Hardware" => [
        "@page", Look, "See whether your computer has room for this model.";
        "Measure the speed", Press, "Measure how fast this computer really is.";
        "See the memory per tensor", Press, "See which parts of the model need the most memory.";
    ]
    // ---- looking inside ----
    "Inspect tokens" => [
        "A prompt to look at|@field", ASK, "Write a prompt.";
        "Read", Press, "The model reads it once. Then click a word to see what it did with it.";
        "Let the model continue", Press, "Tick this to look at words it writes itself too.";
    ]
    "Logit lens" => [
        "A prompt to look at|@field2", ASK, "Write a prompt that stops before the answer.";
        "Look", Press, "See the model's guess after every layer. Watch the answer come up.";
        "Follow a word…", Type(mark("Paris")), "Follow one word through all layers.";
        "Chance of the answer", Press, "See the same as a chance for each layer.";
    ]
    "3-D world" => [
        "Build the world", Press, "Build a world out of what the model just did.";
        "@picture|@page", TURN, "Hold and pull to look around, scroll to walk in.";
        "Find a part by its name", Type(mark("attention")), "Write the name of a part to fly there.";
    ]
    "Thought timeline" => [
        "Prompt|@field", ASK, "Write a prompt.";
        "Write and trace", Press, "The model writes, and every layer's thoughts become a landscape.";
        "One token", Press, "See when it made up its mind about one word.";
    ]
    "Neuron biographies" => [
        "Neuron (empty = most active)|@field", Type("42"), "Choose a neuron by its number, or leave it empty.";
        "Write the biography", Press, "See which texts wake it, and what it does then.";
        "Layer|@slider", Slide, "Go to another layer.";
    ]
    "Concept search" => [
        "Texts with the concept, one per line|@field", Type(mark("I love this")), "Give texts that have something in common.";
        "Texts without it, one per line|@field2", Type(mark("The table is brown")), "And some that do not.";
        "Search the concept", Press, "Find where in the model this idea lives.";
        "Strength|@slider", Slide, "Then turn the idea up or down, and read the answer.";
    ]
    "Attention" => [
        "A prompt to look at|@field", Type(mark("The cat sat because it was tired")), "Write a sentence.";
        "Look|Read|Run|@button", Press, "See which words each word looks back at.";
        "@slider|@choice", Look, "Go through the layers and heads. Each one looks for something else.";
    ]
    "State" => [
        "A prompt to look at|@field", ASK, "Write a prompt.";
        "Read", Press, "See what the model keeps in memory after every word.";
        "Layer|@slider", Slide, "Go to another layer.";
    ]
    "Attribution" => [
        "A prompt to look at|@field3", ASK, "Write a prompt that stops before the answer.";
        "Explain", Press, "Find out which words and layers made the answer.";
        "Words of the prompt", Press, "See how much each word helped.";
        "Take parts out", Press, "Check it: take a part out, and see whether the answer falls.";
    ]
    "What it relies on" => [
        "Run", Press, "The model answers again and again, each time with one part hidden.";
        "Is it true?", Press, "Test whether the explanation holds.";
        "How steady", Press, "See whether it stays the same when you ask again.";
    ]
    "Heads" => [
        "@page", Look, "Every square is one attention head. The colours show what it is good at.";
        "Switch the strongest heads off", Press, "Switch the best ones off, and see how much worse the model gets.";
    ]
    "Routing" => [
        "Numbers|A story|@field", Press, "Choose a text, or write your own.";
        "Token by token|@page", Press, "See which expert takes care of which word.";
        "What each expert is worth", Press, "Leave out one expert after another, and see which ones the model needs.";
    ]
    "Patching" => [
        "Capital (Paris / Rome)", Press, "Take an example: two questions that differ in one word.";
        "Patch", Press, "Parts of one are put into the other, to find the part that decides.";
        "@picture|@page", Look, "The brighter a place, the more it decides. Click it for details.";
    ]
    "Steering" => [
        "Positive / Negative", Press, "Choose a pair, such as positive and negative.";
        "Strength|@slider2", Slide, "Choose how hard to push.";
        "Write both", Press, "Read the answer with and without the push, side by side.";
    ]
    "Circuits" => [
        "A prompt to look at|@field", ASK, "Write a prompt.";
        "Look", Press, "See which parts work together to make the answer.";
        "Why A, not B", Press, "Find out why it chose one word and not another.";
    ]
    "Features" => [
        "Scan", Press, "Let the model read many texts, and see what wakes each feature.";
        "Layer|@slider", Slide, "Choose the layer to look at.";
        "Train an SAE", Press, "Teach a small helper that finds clearer features.";
    ]
    // ---- comparing and testing ----
    "Compare" => [
        "Choose a model to compare…", Press, "Choose a second model.";
        "Load built-in demo model|@button3", Press, "Or take one that comes with the app.";
        "Compare", Press, "See what differs, from the shape down to every weight.";
    ]
    "How it learns" => [
        "A real step", Look, "Watch one real training step on your model. The file does not change.";
        "In plain words", Press, "The same in plain words.";
        "Training code", Press, "And as a program you can copy.";
    ]
    "Arena" => [
        "Battle the small demo model", Press, "Two models answer without their names.";
        "@field|@page", ASK, "Ask what you like, and choose the better answer.";
        "Leaderboard", Press, "After some rounds you see which one you really prefer.";
    ]
    "What-if lab" => [
        "The same prompt with a change|@field2", Type(mark("The cat sits on the mat")), "Change one word of the prompt.";
        "Compare", Press, "See how the answer changes with it.";
        "Layer by layer", Press, "Find the layer where the two part ways.";
        "Every word tried", Press, "Or try many words at once.";
    ]
    "Fingerprint" => [
        "Path of another model…|@field", Drop, "Choose another model.";
        "Compare", Press, "See whether one was made from the other.";
        "Find relatives on this computer", Press, "Or look for relatives among all your models.";
    ]
    "Cost & carbon" => [
        "Electricity price per kWh|@slider2", Slide, "Set your electricity price.";
        "Every day", Press, "See what the model costs with daily use.";
        "Other machines", Press, "Compare with other machines.";
    ]
    "Sound of the model" => [
        "Play", Press, "Listen to the weights as music.";
        "Save WAV", Press, "Keep it as a sound file.";
    ]
    "Probes" => [
        "Feeling", Press, "Choose what to look for, such as the feeling of a text.";
        "Train probes", Press, "Find the layers that know it.";
        "Does the model use it", Press, "Knowing is not using. This checks whether it matters.";
    ]
    "Memorisation & privacy" => [
        "Texts to probe, separated by blank lines|@field", Type(mark("To be, or not to be")), "Give a text the model may have learned by heart.";
        "Probe texts", Press, "See how much of it the model can say on its own.";
        "Private things", Press, "Look for private things it may give away.";
    ]
    "Paper mode" => [
        "Page", Look, "What you measured becomes the page of a paper.";
        "LaTeX", Press, "Take it as LaTeX or Markdown.";
        "Save…", Press, "Or save it as a file.";
    ]
    "Red-team bench" => [
        "Keeping a secret|Over-refusal", Press, "Choose which weak points to test.";
        "Run", Press, "The model gets tricky questions, and you see which ones it fails.";
        "Your own probes", Press, "Add questions of your own.";
    ]
    "Time machine" => [
        "Run folder (with checkpoint-N folders)|@field", Drop, "Choose a training folder with several saved steps.";
        "Look", Press, "See how the model changed while it learned.";
    ]
    "Loss landscape" => [
        "Map the landscape", Press, "Every place in this landscape is a slightly different model.";
        "Span|@slider2", Slide, "Look further around, or closer.";
        "@picture|@page", TURN, "Pull to turn it. Valleys are good models.";
    ]
    "Training runs" => [
        "Folder or file with training logs…|@field", Drop, "Drop the logs of a training here.";
        "Open", Press, "See its curves, and what they say about it.";
        "Follow changes", Press, "Tick this to follow a training while it runs.";
    ]
    "Benchmark" => [
        "Run", Press, "Run a test, and see how good or fast the model is.";
        "@tab=Compare", Press, "Compare with earlier runs and other models.";
        "@tab=Questions", Press, "Read every question with the model's answer.";
    ]
    // ---- changing it ----
    "Franken-model" => [
        "Add a slice", Press, "Take a slice of layers from a model.";
        "@slider", Slide, "Choose which layers it takes.";
        "Build and try it", Press, "Build one model from all slices, and see whether it still makes sense.";
    ]
    "Mindbreaker" => [
        "@picture|@page", Carry(0.28, -0.12), "Every block is a part of your model. Drag one away to take it out, or to a new place.";
        "How loud|@slider2", Slide, "Turn a part up, down or off.";
        "Ask both", Press, "Ask the old and the new model the same question.";
        "Teach", Press, "Teach it with your own data. The original file never changes.";
    ]
    "Model surgery" => [
        "What should change?|@field", Type(mark("keep only the first 12 layers")), "Say in your own words what should change.";
        "Plan with the assistant", Press, "The assistant makes a plan. Nothing happens until you agree.";
        "Make a copy that takes less memory|@button4", Press, "Or take one of the ready ideas.";
    ]
    "Convert" => [
        "Select a model file or folder…|@field", Drop, "Choose the model. The open one is taken by itself.";
        "GGUF Q4_K_M", Press, "Choose what you need. This one is a good start for most computers.";
        "Convert|Start|Quantise now|Fidelity", Press, "Then see how much of its quality it keeps.";
    ]
    "Edit" => [
        "Remove layers", Press, "Choose a kind of change.";
        "Add to recipe", Press, "Gather the changes in a recipe.";
        "Preview", Press, "Try them before anything is written.";
        "Apply to a copy", Press, "Then write a changed copy. The original stays as it is.";
    ]
    "Design" => [
        "Llama|Gemma", Press, "Start from a known design.";
        "@slider|@picture|@page", Look, "Change its sizes, and see at once how big it gets.";
        "Train here", Press, "Then train it on this computer.";
    ]
    "Canvas" => [
        "Search blocks|@field", Type(mark("train")), "Find the block you need.";
        "@item4|@item1|@picture|@page", Carry(0.5, 0.3), "Drag blocks onto the canvas and connect them.";
        "Run all", Press, "Run the whole flow, from left to right.";
    ]
    "Train" => [
        "Recipe", Press, "Choose the data and the kind of model here.";
        "Start training|Train|Start|Training", Press, "Start, and watch the mistakes get fewer.";
        "Fine-tune", Press, "Or teach a finished model something new with your own data.";
        "Runs", Press, "Compare all your earlier trainings.";
    ]
    "Upstream" => [
        "Check upstream now", Press, "Look for new kinds of models in other projects.";
        "High", Press, "See the important ones first.";
    ]
    "Agent lab" => [
        "Sample · Claude Code transcript|Templates", Press, "Open an example of an agent at work.";
        "▶ Replay", Press, "Play it again and see every step it took.";
        "A/B", Press, "Compare two prompts on the same task.";
        "Evals", Press, "Test the agent on many tasks at once.";
    ]
    // ---- data ----
    "Datasets" => [
        "A file or folder, or a Hugging Face dataset|@field", Drop, "Drop a file here, or write the name of a dataset.";
        "Statistics", Press, "See what is in every column.";
        "Checks", Press, "Find empty, doubled and strange rows.";
        "Filter rows by any text in them|@field2", Type(mark("rose")), "Show only the rows with a word in them.";
    ]
    "Datasets 3-D" => [
        "Flowers (table)", Press, "Take an example, or drop your own table.";
        "3-D data view|@picture|@page", TURN, "Every point is one row. Pull to turn, click a point to read it.";
        "k-means|HDBSCAN", Press, "Let the app find groups in it.";
        "Colour the points by|@choice", Choose, "Colour the points by a column.";
    ]
    "Data prep" => [
        "Messy flowers (table to clean)", Press, "Open a messy example, or a table of your own.";
        "Clean it", Press, "Clean it with one press. Every step can be undone.";
        "Charts", Press, "See it in charts.";
        "Wrong labels", Press, "Find rows whose label looks wrong.";
    ]
    "Dataset link" => [
        "Simple stories (text)|Choose…", Press, "Take an example text, or your own.";
        "Read the rows", Press, "See which rows are hard for this model.";
        "Was the test in the training data", Press, "Find out whether the test was already in the training data.";
    ]
    "Bioinformatics" => [
        "Load the example", Press, "Open an example, or a file of your own.";
        "Structure", Press, "Turn a protein in 3-D.";
        "Protein model", Press, "Let a model read a protein and say what a change would do.";
        "Genome browser", Press, "Read a genome along its whole length.";
    ]
    // ---- the rest ----
    "Recordings" => [
        "All|@button", Look, "What you run is kept here.";
        "@item|@page", Look, "Open one to play it again, as it happened.";
    ]
    "Script console" => [
        "@field", Type("model.current"), "Everything the app can do has a name you can write here.";
        "Run", Press, "Run it, and read the answer below.";
        "Example", Press, "See an example first.";
    ]
    "Plugins" => [
        "Add the example plugin", Press, "Add the example to see how a plugin works.";
        "@page", Look, "Your own plugins show here, and you decide what each may do.";
    ]
    "Annotations" => [
        "Write a note…|@field2", Type(mark("Layer 3 looks strange")), "Write what you noticed.";
        "Add the note", Press, "It is kept with the model and the place you were at.";
        "Markdown", Press, "Take all your notes with you.";
    ]
    "Model zoo" => [
        "Scan again", Press, "Find every model on this computer.";
        "Filter by name or format|@field2", Type("gguf"), "Write a part of its name.";
        "Open", Press, "Open one with a press.";
    ]
    "Settings" => [
        "Language|@choice4", Choose, "Choose your language. The app has 25.";
        "Advanced", Look, "Simple shows the everyday pages, Advanced shows all.";
        "Assistant", Press, "Connect the assistant here.";
    ]
    "About" => [
        "▶ Watch the film", Press, "Two minutes that show what the app can do.";
        "Check for updates", Press, "See whether there is a newer version.";
    ]
}
