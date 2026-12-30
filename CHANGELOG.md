# Changelog

All notable changes to ModelDive are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.7.0] - 2026-12-30

### Security

- **A client could read the app's own private files through a parameter that takes a name or a path** (the failure explorer's run, a session to restore). Private places are now refused in every parameter, whatever it is called. It needed a token with the *run* scope that you had made yourself.
- A caller without the scope for a call is told so before anything is said about the files it names.
- Damaged or hostile Equinox and GGUF files whose sizes do not fit in the file are refused; the numbers used to wrap around.

### Put right

- An MCP client that lists the tools the moment it connects gets all of them; it could get two.
- `modeldive parity` ends with an error when the converted model does not pass, so a script can stop on it. Numbers that cannot be read are refused.
- A prompt longer than the model's context window is answered with 400 and `context_length_exceeded` (it was 500), and a picture sent to a model that reads only text is refused instead of dropped.
- `modeldive algo race A B` runs the algorithms you name. `modeldive snapshot` refuses impossible sizes. Attention refuses a layer or a head the model does not have.
- In Arabic, Persian, Hebrew and Urdu the table of Data prep, the map of Attention and the facts over the live pages stood on top of their neighbours.
- Sentences that stayed in English in every language, on the first-run page, the headset page and others, are translated, and a test now looks for them on every page.
- Mindbreaker compares two written answers by the words they share; "The capital of France is Paris." and "Paris" read 0% alike.
- Every level of the lessons has its heading; levels 2 and 9 were left out of the list.
- Datasets 3-D follows the 2-D | 3-D switch. A version number is written as it is in every language.

### Bioinformatics

- **Thirteen more live processes**, twenty-two in all, in three groups. In the cell: DNA repair, reverse transcription, evolution in a population, enzyme kinetics. In the lab: sequencing by synthesis. With the data: genome assembly, variant calling, comparing two sequences (the alignment itself now, on the spot), a BLAST-style database search, motifs and their logo, reading frames and genes, RNA folding, differential expression. Each is worked out from the letters you give; where reads, counts or a population are simulated, the step says so.
- **The page is the picture first.** Every process is a card with a small moving sign, it plays by itself, one sentence stands under the picture and the rest is a hover away, and the steps have a player's bar. Settings are sliders, and a chart stands on the picture where it says something.
- The other tabs follow: the algorithms are grouped cards and replay by themselves, an alignment's table fills and its path is read back, a tree grows, reads land in the genome browser, a structure turns until you touch it.
- For contributors: a process is one file (`native/crates/analysis/src/life/`) and one line in its registry; the page, the action, the headset and the tests read the registry.

### Every page flat or in space

- **A 2-D | 3-D switch in the top bar, for every page.** A page with a 3-D picture of its own is shown flat, straight on. A flat page is shown in space as the scene it gives a headset, and stays live. `MODELDIVE_DIM=2d|3d` does the same for pictures taken from the command line.

### The picture first, on every page

- **The pages were drawn again.** The picture leads and fills the page, one sentence stands under it, and tables, lists and prose are a hover or a click away. Rows of bars became the thing they stood for: the machine with its cores and memory, the network with a signal running through it, two models facing each other tensor by tensor, a data table whose faults are mended in front of you.
- Pages that opened blank (3-D world, Embedding space, Loss landscape, Thought timeline, Concept search, Neuron biographies, Model MRI) open with a moving picture of what they will show, marked as an example.
- For contributors: `film SECONDS EACH PREFIX` in `MODELDIVE_STEPS` saves pictures of a page while it runs, to see what moves.

### Languages

- **Add your language with one file.** `modeldive lang new sw --name "Kiswahili"` writes it with every English text, the ones seen most first. Translate, start ModelDive again, and it is in every list of languages; nothing has to be built. What is not translated yet is shown in English.
- A file for a language that is there changes only the lines it has.
- `modeldive lang check` finds mistakes and what is missing, `modeldive lang list` shows every language and how much of the app it covers. The guide is `docs/translating.md`.
- With the Western digits setting on, the lessons in Persian write 151,936 with an ordinary comma too.
- **Every language was read again, line by line, as someone who speaks it would.** One word for one idea in the whole app, one way to address you, buttons that carry the name the text gives them, the punctuation of the language, and no English left where the language has its own word. The first pass was over what is seen most, the second over the rest. It was not read by native speakers; the words they should look at first are listed in `docs/translating.md`.
- The making of a protein has a name of its own; it shared the word for translating between languages.
- The building blocks of the Design page speak your language: names, descriptions, groups and everyday settings.

### The 3-D world in a headset

- **The board at your hands was made again.** The assistant is always on it and says what you point at; one press asks it what you are looking at. Below it the buttons stand in four groups, and each has a moving picture, a name and what it does.
- **Nothing lies on top of the open menu any more.** Names, cards and explanations were drawn over it; it now comes last, on a dimmed scene.
- The four worlds of the entrance stand further away, all in view at once, and the AI models are the one that is lifted when you arrive.
- **The connections are thin, translucent threads.** From near, or with the model enlarged, they grew into thick solid cables that hid everything behind them; the more there are, the lighter each one is now.
- **Point up and push the stick, and you go up**; point down, and you go down, also without the dive mode. Inside a language model it takes you from floor to floor.
- **The beam and its dot are seen on the board of buttons**, which used to cover them. "Hide" puts the board away; a press of the stick, or the small button left in its place, brings it back.
- **Go right down to what the model has learned.** Under the lowest floor you now move freely, and the hills of weights there can be pointed at and pressed: a card says what each one does, also from outside.
- The charts inside a language model come when you ask for them (Learn → Charts); they no longer stand there by themselves.
- Entering VR says so at once. When the headset does not answer, the page tells you to look for its question, and the next press tries again; it used to ignore every press after the first.
- In VR you stand at the entrance of the world, at your own size, also when it was open already. Language models begin at the text.
- **Press the path, or the bare floor, to walk there.** Hands and gaze (Apple Vision Pro) have no stick; now they can walk too.
- What the model reads and the strength of each layer hang beside and over the way: nothing stands in front of whoever walks. The best answer is always named.
- Run in the headset builds the world of voices and painters, which are not run unasked.
- **No more plain boxes.** Every page without a scene of its own shows the model as a building made of its real weights: further out is stronger, the colour is the sign. A model without equal layers has a storey for each part, in order, for every kind of model.
- The plates of the equations carry the weights they multiply by, walls show their numbers on both faces, doors are frames instead of slabs, and an agent page without a run no longer shows an empty gate.
- Pale boards of a light app no longer glare in the dark headset page.
- The dots of a graph fill the frame at the entrance; some were out of sight.
- The words at the entrance carry their own embedding values, and every door of the world is a frame.
- **The last place you choose is the one you stay in.** A slower one chosen before no longer pulls you back out of it, a list no longer opens by itself, and a place left on an earlier visit no longer changes the size of the world.
- The four doors stand round you, wherever in your room you put the headset on, and a little further away. They stood round the middle of the room, so one could be in your face.
- **Nothing covers the way while you dive.** The console and the line above you are put away as long as you move, and are back in reach when you stand still.
- A part's card opens only for a short press with a still hand. Inside a model a pull to move opened one, and two quick strokes opened the menu.
- Large models are much smoother: a 1.5B model took a third of each frame only to find what you point at.
- Opening a large model reads far less from the disk at first, so its world is there sooner.
- **The buttons keep their places.** The desk has the same buttons everywhere, in the same order; one that has nothing to do here is dim, and never gives its place to another. It sits lower and further away, and the menu can be dragged.
- **Every place says what it is**: a title and a line about it stand over the model, inside a layer too.
- **Walk out of a layer.** The stick goes forward and back inside, and going past the edge brings you outside again.
- **Change what goes in**: type a sentence, draw a digit or pick one, or change the numbers, and the network answers. A board shows what went in, what came out, and what changed since the last time.
- **Journey** takes you from part to part and explains each one. The speed can be changed, and one kind of part, such as the experts, can be shown alone.
- **One board for the chosen part**, beside it: what it is, its values, and a way out. It can be moved, and it is gone when you leave. A part you pulled out can be pressed where it is now.
- **Every choice has a moving picture and a short description**, and the World map is on the first screen.
- **Ask the assistant from anywhere in the headset.** It knows the place you are in and the part you chose. Whatever it wants to change is still confirmed on the computer.
- **Math opens the real equations** of a network's own run. A page without a 3-D scene is shown as a board.
- **How text becomes numbers**, in four steps you can read: the letters, the letters joining pair by pair in the order the tokenizer learned, the number of each piece, and its row of values.
- Lines between layers are solid and meet the parts they join, also from behind.
- The language of the headset can be changed inside it.
- **Datasets are a place**: every row is a point beside the rows like it, and one can be pressed, read and changed. Files of one folder count as parts of one set only when their names say so (train, test); unrelated files were mixed before.
- **Bioinformatics shows ten processes at work** on a DNA you type: replication, transcription, splicing, translation, folding, mutation, PCR, cutting with a gel, CRISPR, and two sequences compared. Each step has its picture and its explanation, and the assistant can run them too.
- Networks of graphs and molecules show what goes in and what they answer, at the same size as other networks.

### For contributors

- The page of the headset is 47 small files, one for each subject, joined when the app is built. Change one and reload the page: nothing is built again. The map is in `docs/headset.md`.
- Pages that are useful with no model open (Datasets, Algorithms, Bioinformatics) say so themselves, and their actions run without one.
- Biology is now called Bioinformatics.
- Pairing: a digit pressed twice is typed twice, and no longer zooms the page. Apple Vision Pro is named as itself, not as a Mac.

### Fixed

- **How it learns made real models worse.** The first step was far too long for a model of any size. It is now capped, and halved until the loss falls; the page says which size it used.
- The arena gave a rating an interval of no width after two votes. While a model has only won or only lost, it shows Elo and says why.
- A secret detail could be reported as known because a year of another century looked less likely. Years are compared with years of the same century.
- **Probes could not find anything in a model of more than four layers.** The permutation test multiplied its p-value by the number of layers, and with 99 shuffles that can never be small enough: a layer that was right on every example was still called luck. Every shuffle is now scored by its best layer, which allows for the choice without closing the door. `modeldive probe` did not allow for the choice at all; now it does.
- Small networks run from a headset, the API or an agent show their result: they were done before the app looked, and the page kept waiting.
- A picture network of your own runs on a drawn digit when no picture is given. It said that it ran, and waited for a picture.
- A damaged file whose tensors claim an impossible size is refused; in some formats it could stop the reader.

## [0.6.0] - 2026-12-27

### Mindbreaker: take any model apart

- **A new page, Mindbreaker**: the open model stands on a table in 3-D, in pieces. Drag a block to move it, swap it, double it or take it out, or put in a block from another model. The file you opened never changes.
- **Every piece is built from its real weights**, on the screen and in the headset: filters, attention and other matrices as raised cells (taller is stronger, the colour is the sign), biases and scales in a row at the front. They change as you change the model. X-ray gives every tensor a colour of its own.
- **Everything can be changed**, down to one number: how loud a block is, a tensor, rows, columns, noise, pruning, or the direction of a behaviour described with your own examples.
- **Every kind of model**: language, translation, speech, pictures, tables, graphs, forecasts, recommenders, game players and generators.
- **Before and after**: both models answer the same question side by side, and are measured on the same data.
- **Teach it with your data**, for every kind. What it learns is kept only if it does better on examples it was not taught.
- **Save** a new model in the format of the old one, or a small `.mindbreaker` file with only the changes, which opens like a model.
- **In the headset** you take the pieces in your hand: pull one away to take it out, hold it with two hands to make it louder, put it down somewhere else.
- **Behaviour in every kind of model**: give examples with something and without it (texts, pictures, sounds, or the model's own examples by number). The app finds the layer where the two differ most, and you push it in or take it out. Saving writes it into the weights where they can hold it exactly, and checks the written model.
- **Large models** answer to a change at once: weights nobody changed stay in their file, also those of full precision, and are shared by the model before and after.
- **Three new lessons** and a new scene in the introduction film.

### A world for every kind of model

- **3-D world** opens for every kind now, not only for language models: a way from what the model reads, past a wall for each layer with the numbers it really handed on, to its answer. On the screen and in the headset.
- **What it relies on** takes apart what a voice, a music model and a picture model are told: which words the sound or the picture rests on.
- Split view chooses a companion page that fits the kind of the open model.
- A headset can no longer give any page the name of a file on the computer: files are opened at the computer only.
- The assistant and other AI tools now see voices and recommenders as kinds of their own; they were told these could not run.

### Every page shows you around

- **The first time you open a page**, a pointer shows its most important actions on the real controls: pressing, typing, moving a slider, dragging. Nothing is changed. A press anywhere ends it.
- **Show me**, in the header of every page, plays it again. Settings has a switch, and a button to see them all again.
- **The tour** has seven stops now, with Mindbreaker, and its pointer presses the control it talks about.

### Home

- **The eight engines** of the app have a card each. A card opens the page that fits the open model.

## [0.5.1] - 2026-12-27

### Fixed

- **Headset:** the picture of a moving lesson stopped after about 40 seconds and stayed still until the minute was over. Lessons now go on without a stop.
- **Headset:** opening a model, or changing to another, no longer makes the view stutter: shapes, protein ribbons and letters are built a few milliseconds a frame, and the line of words above and below a language model is measured a few times instead of hundreds. Measured on a Quest 3S: from up to 34 lost frames when the language model opens to between 0 and 6.
- **Windows installer:** it is a 64-bit package now and installs in `Program Files`; 0.5.0 went to `Program Files (x86)`.
- **Windows:** the commands on the Deploy page are written for PowerShell, and work with a program or a model in a folder whose name has spaces.
- **Linux:** a systemd service written while the app runs from its AppImage names the AppImage, so it starts after the app has closed.
- **Homebrew:** the steps in the cask file are the ones today's Homebrew accepts.

## [0.5.0] - 2026-12-27

### Learn: from zero to a model at work

- **235 lessons** in 31 chapters and nine levels, from "what is a number doing here" to training, testing, shrinking, serving and watching a model of your own. Each has moving pictures, a voice, something to try and a question. In all 25 languages.
- **Write your first programs**: Python from the first line, for someone who never wrote one, up to the few lines that train a neuron.
- **Code lab**, a new page: write Python and run it inside the app, with nothing to install. 40 exercises are checked with more than one set of numbers, an error comes with advice in plain words, and Step by step shows every line and what the names held. Programs there cannot reach your files or the network.
- New chapters on speech and translation, making pictures, networks of friends and molecules, learning by reward, answers from your own documents, agents, and keeping experiments honest.
- **Projects**: thirteen guided projects done with the app's real tools. Write programs, clean a table, predict a shop's sales, train a model on it, build a small language model from nothing, fine-tune one, give it a fair test, make it smaller, put it behind a server, let it answer from pages, give it a tool, then do it all with your own data. The app checks each step itself: it reads the file you saved, the run you trained and the calls your server answered.
- **Practice**: exercises with fresh numbers every time, corrected at once with the way to the answer; what you got wrong comes back after some days.
- **Where do I start?** A short placement test opens the course at the right level.
- **Practice data** comes with the app (tables, stories, questions and answers, a quiz), one press away wherever a dataset is asked for.
- The headset has the same levels, lessons and projects, and one shared place in them.

### Train, use and deploy

- A network trained here is recognised for what it is, says what it was trained for, and Live runs it on the values you type.
- The first question to the local server loads the open model and is answered, instead of being refused until some view had used the model.
- Convert keeps showing the size before and after while it checks the result.
- Fine-tune says at once when a kind of model cannot be tuned here yet.
- Data prep: exporting to a name that ends in .csv writes the table, not the list of steps.

### Every page, looked at again

- Live network starts from the average of the training rows for a model trained here, and Overview leads to it in one press.
- The model card is filled in from the run that made the model.
- Pages open with something real: a benchmark that is read out in words, practice data already loaded, a small model already measured, a ready pipeline. Advertising cards, invented numbers and empty panels are gone.
- Results say what they mean in a sentence, and say so when nothing was found.
- 3-D pages put the whole scene in view at the start.
- Weight editor: every field says what it is, and one press previews a first edit.
- Circuits shows the words that matter most when a text is long; Embeddings opens with a word and its neighbours; Design explains each block and test.
- **Twenty pages rebuilt in depth**: What-if, Red-team, Watch, Time machine, Franken-model, Cost and carbon, Fingerprint, Deploy, Perplexity, Guided, Paper mode, Memorisation, Probes, Thought timeline, How it learns, Experts, Benchmark, Datasets, Data prep and Dataset link. Each has a comparison to judge the number by, and says when a result is no better than chance.
- **What it relies on** explains a prediction of the other kinds of model by blanking parts of what they were given.
- Picture, sound and graph models open on an example that has already run.

### Fixed

- Writing stops calmly when a text fills the model's window, instead of ending with an error.
- The local server honours `tool_choice`.
- A folder that holds a recommender, a graph network, a GAN or a policy without a config opens as that model.
- Requests that reach the local server together stand in line and are answered in the order they came, instead of being told to try again.
- The heading of a model shows the end of a long path; hover for all of it.
- Code, lists and sums inside a right-to-left sentence keep their own order (`print("a")`, `[5, 8, 2]`, 3-D).
- Numbers inside a lesson are written with one kind of digits in every language.
- Benchmark works for every kind of model the app opens, each with the test that suits it.
- A translation model can be told which language to write.
- The Tokenizer shows half letters and control characters by their bytes, and counts the vocabulary in whole letters.
- In languages written from right to left, before and after are shown in reading order, and sizes such as (3, 4) are no longer turned around.
- A picture model on the local server says that it cannot use tools, instead of ignoring them.
- A field that holds a path shows its end, where the file name is.

## [0.4.15] - 2026-12-26

### Security

- **Antigravity as the assistant's tool can no longer act on its own.** Asked without a window, `agy` ran commands and wrote files without asking. ModelDive now refuses every one of its own tools; only the app's functions remain, and those that change something still ask you first.

### Fixed

- Antigravity's command-line tool is found inside Google's Gemini app, and the Antigravity editor's launcher is no longer taken for it. When it waits for a sign-in, you are told at once instead of after a minute.
- Pasting a very long text into the assistant (or any text box, on macOS) no longer freezes the window.
- Quoting a `<tool_call>` in a question no longer makes the assistant try to run it, and text in a file cannot pass itself off as the app's answer.

## [0.4.14] - 2026-12-26

### New to AI

- **Start here**: a course from zero, for someone who has never heard of a token. Short animated lessons with a voice, something to move with your own hand in each, one question at the end, and a button that shows the same thing in the app for real.
- **Why?**: beside every view, the ideas it rests on (softmax, attention, probability, gradient descent…), each a short lesson of its own that ends on the numbers you were looking at.
- **An introduction film** of 99 seconds, narrated and drawn by the app itself; it plays once and can be played again from Home.
- **A first setup in plain steps**, and pages that say what they are for: every page has an animated icon and a small moving picture.

### Models from Hugging Face

- **Ready models**: a catalogue by purpose (chat, translate, recognise a picture, read text aloud, predict from a table, proteins…), each entry checked against the Hub. One press on Use opens a model and starts it with an example, Download keeps it on the computer, and some run on Hugging Face's own service.
- **Search as you type**, downloads that pause and go on, and what is already on this computer with its size.
- PyTorch's older file layout, translation models that carry it, and table models (pickle, joblib, XGBoost, PMML) open straight from the Hub.

### Equations

- **Live has a new style, Equations**: what is being calculated now, as formulas with the run's real numbers, one card per operation, and any result traced back to its terms. For language, vision, speech, music, diffusion, graph, forecasting, recommendation and policy models, for classic models, and also for algorithms, dataset columns and biology.

### Classic models

- **Every scikit-learn estimator that predicts now runs** and matches scikit-learn's own numbers; Live shows the steps to the answer.

### Assistant

- **Use the AI tool you already have**: Claude Code, Codex, Gemini, Qwen, Cursor, OpenCode and others can answer in the assistant without a key. ModelDive asks before anything changes, as always. The panel is open from the start and shows how to connect.
- The assistant and MCP know the new features: new capabilities `models.ready`, `models.use`, `models.start`, `models.download`, `learn.why`, `learn.equations`, `app.film` and `app.tour`. Current models and prices.

### Headset

- **Lessons inside the headset**: the whole course on a board in front of you; pull the sliders and answer with your beam.
- **Ready models** and the **running equations** have their boards there too, and Why? opens the ideas behind the room you are in.

### Updates

- **One press on every system**: Debian and Ubuntu packages through the package manager, any other Linux without a password, portable Windows, and macOS outside the Applications folder. Packages for ARM Linux. (Anyone who installed the Debian package of 0.3.13 or older installs this version by hand once.)

## [0.3.13] - 2026-12-25

### Headset

- **A shelf of AI models you can read at a glance**: one card for each, with a small moving picture of what that kind of model does (words chosen one by one, a window sliding over a digit, attention between words…), on a larger panel at eye height.
- **Home from any menu**: the way back to the doors is the first button of every menu, not only of the desk below it.
- **Entering VR always works**: a session left open by a start that failed half way, or by a second press, is closed first instead of refusing every later start.
- **Wi-Fi first**: the Headset page opens with one large button, Turn on with Wi-Fi: a press shows the QR code and the number at once (no cable, nothing to install); the cable is the second choice.
- **No terminal needed**: for the USB cable, a button opens Google's page for its free tool; once it is downloaded, ModelDive finds it in Downloads, checks Google's signature (macOS) and sets it up by itself, with no restart. The Linux install steps are clicks instead of commands.
- **A port in use says why**: when a second ModelDive holds the headset port, the message says to close it.
- **A controller you put down gets out of the way**: the headset goes on guessing a place for it, often beside your face; it and its beam are now hidden until you touch it or it is seen again.
- **New doors**: Models is a mind, half folded cortex and half a network with signals running through it; the algorithm's values stand in a circle; and every figure stands on its own stand, all on one axis with the circle on the floor.
- **Pairing says which ModelDive refused the code**: with two copies open (the app and a terminal), each has its own code; the message now names the port and says so, and the Headset view shows the port really in use.
- **Four worlds behind four doors**: entering VR or AR puts you in a hall with models, algorithms, datasets and biology. Press a door and only that world is around you; Home brings you back.
- **Many kinds of models**: nine small trained ones come with the app (a language model, two digit readers, an autoencoder, two recurrent networks, a tiny transformer and two graph networks), listed with their kind and what they do, beside the models you opened before. New capability `model.example`.
- **Small networks as solid machines**: what goes in stands on the left, the answer on the right, and every layer between is built from its real numbers: feature maps as raised tiles in frames, single numbers as lenses pushed out of their sockets, memory layers as strands running through time, a graph network as counters on glass floors.
- **It runs in front of you**: the signal walks from layer to layer, each part rises to its real value as it is reached and stays there, and a line above says what the step does with its number running up. While you only watch, the example models go on to another digit, signal or sentence.
- **Links made of light**: a fine bright core in a soft glow, stronger for a stronger link, with the signal running through them; crossing links never add up to a glare. Layers are named for what they do ("Pattern layer", "Memory layer").
- **What the colours mean**, on a small card beside every model, algorithm, dataset and protein; and one vivid palette, matched in strength, for all of them.
- **What is on now, always in view**: a line above the buttons names what is open, its kind, and whether it is running, playing (with the step) or paused.
- **The live run**: what goes in is written at its foot and what comes out above it; Pause, Speed and ⏮ ⏭ step through the words.
- A small desk of buttons stays below your view: Home, Previous, Choose, Next, Run, Pause, Speed, Go in, Step out, Dive, Recenter and the menu.
- **Chosen in the headset, run on the computer, shown as it runs**: Choose lists the algorithms, biology analyses, dataset maps and recently opened models; Run starts them again. New capabilities `model.recent` and `model.reopen` (only models this computer has opened before).
- **Solid forms, not dots**: proteins as cartoon ribbons with their atoms and bonds, the mutation scan as a surface beneath them, algorithms as pillars on a stand with an arc between the values being compared, datasets with a cloud over each group and threads between nearest rows, and a drawn cell round CellGemma's predictions.
- **Dive**: point where you want to go and push the stick, or pinch and push your hand, and fly through the model, a molecule or a cloud of data in a light cockpit that shows your speed.
- **Pick anything up**: hold a part for a moment and it is in your hand; the stick or your other hand resizes it, and it stays where you let go. One controller alone does everything two do.
- **A part explains itself**: pressing one opens a card in front of you with what it is, what it does in a plain sentence and its figures, and every button says what it will do. This now works for every part (an atom answers as its amino acid), and also while diving.
- **Easier on the eyes**: crossing lines no longer add up to a glare, the space around you is a dim room instead of black, and a protein shows only its strongest contacts.
- **Algorithms move at a readable pace**: long ones finish in about twenty seconds, and Speed makes them faster or slower.
- **Leaf through each place** with Previous and Next: recent models or prompts, every algorithm, four built-in datasets (sentences, colours, cities, messages) and well-known proteins (fetched from the AlphaFold database when you ask for them, then kept). New action `view.bioinformatics.show`.
- **Datasets say what they are**: each dot carries its own words, a line above explains the map, and the rows are in view while their places are worked out.
- **Passthrough AR does all of this too**: the same hands, sticks, buttons and places.
- **Far less lag**: an action in the headset shows its result in about 25 ms on the same computer instead of 340, and a running model sends several times as many updates.
- **Move freely, with bare hands or controllers**. One hand: drag sideways to go round the model, towards you to come closer, up and down to change height; two hands move, turn and resize it. Controllers: either stick comes closer and goes away, the left one also goes round, B and A go up and down, the grips move and resize, and the right stick jumps when you point at the floor. At the model's wall, keep going and you enter; it never happens by surprise.
- A drag no longer tears parts off the model by accident: choose a part first, then pull it out.
- **Go in, and deeper**: the model, a molecule or a cloud of data fills the space around you and you swim in it; Go deeper makes everything twice as large, again and again. Grab and pull to swim, let go to glide.
- **Living terrain**: the heights and points swell while the model runs or replays, and are still at rest, when each height is the value itself.
- **Work on a part**: choose it, take it out, halve or double it or put it back, and read the output before and after.
- **Edit a dataset by hand**: in Datasets 3-D, drag a point onto a label to relabel its row or onto the red mark to take it out, with undo. The file is not touched; export writes the edited rows. A small sample dataset is built in. New actions `view.datasets_3_d.edit` and `view.datasets_3_d.sample`.
- **Algorithms, sequence alignment and proteins run step by step**: the chain is walked residue by residue with its contacts lit, and the protein model that is set (or open) runs on it. New actions `view.bioinformatics.run` and `view.bioinformatics.step`; new capability `views.scene`.
- **Spaces** also keep your edits, prompt, console and place, and open again from inside VR. A visit starts clean: a saved space opens only when you ask for it.
- **A menu that answers**: four tabs with large buttons, one press path for beam, pinch and fingertip, and every message is shown inside the headset.
- **Real hands and controllers**: hands are one smooth skin on your tracked joints, and Touch Plus controllers are shown as they look, with moving buttons (models from the WebXR input profiles, MIT).
- **Apple Vision Pro**: entering VR no longer stays black. Pinch twice on empty space for the menu. Checked in the visionOS simulator, not on the device.
- **Other headsets**: touchpads, controllers without B or Y, hands, and gaze with pinch all reach the menu and Dive. Checked with simulated input only.
- **Smoother**: the scene is rebuilt a little each frame instead of all at once, small parts are drawn with far fewer triangles, and the lens edges get fewer pixels.
- Holding the model while far from it could throw you endlessly far away; it no longer can, and if you are ever lost you are put back in front of the model.
- Bioinformatics, Datasets 3-D and Algorithms can be worked from the headset without a confirmation at the computer; actions that open a file you name or write one still ask.
- A page left open in the headset while the app is updated loads the new version by itself.
- The page reconnects by itself after Wi-Fi drops. GGUF models are drawn with all their layers.
- **USB is found by itself**: a recognised headset on a cable is now linked without setting `MODELDIVE_ADB=1`. Pairing is still required; `MODELDIVE_ADB=0` turns it off.

### Security

- **Safety scan can no longer be talked into "clean"**: dotted names, protocol-0 pickles, a second pickle after the first, object arrays in `.npy` and weights inside archives are all checked, and a file that cannot be read to the end is never rated clean.
- **Updates must be signed**: the app verifies the release key's Ed25519 signature on `SHA256SUMS.txt` before trusting any checksum, refuses an older release posing as a newer one, and a release without a signature can no longer be published.
- **API permissions**: a read-only client can no longer see the headset pairing code or other clients' tasks; opening the server without a key, switching the servers, showing the app token and resetting settings need the admin scope; view actions that start other calls run with the caller's own scopes; exporting a room or a trust report needs the files scope and never replaces a file without `overwrite`.
- **Headset pairing**: codes have six digits and are replaced after five wrong tries, and strangers on the network cannot use up every connection.
- Small malformed files (pickle, NumPy, GGUF, Arrow, Parquet, HDF5, XML, JSON, archives, chat templates, `config.json`) now give an error instead of crashing, hanging or filling memory or disk.

### Fixed

- Reading a view through the API, or moving its replay on by a step, no longer switches the app to that view.
- Working out which attention heads drove each word in Live now uses several processor cores; on quantised models it took longer than writing the word.
- Datasets 3-D: selecting rows by index through the API was refused.
- **macOS idle CPU**: API and headset calls no longer leave stray timers behind that kept the Home screen busy.
- **Exports never write onto their own input**, do not touch another model's shards in the same folder, and leave the folder as it was when cancelled. Exporting again to the same place no longer leaves the old index or shards in use.
- **Dots in model names** (`Qwen2.5-1.5B-merged`) are kept, and such an output is a folder with its own config.
- **Metal weight kernels compile and match the CPU.** They had never compiled, so the CPU did that work. Whole models measured slower on them than on the CPU, so they stay off unless `MODELDIVE_METAL_WEIGHTS=1` is set. MPS now serves only long batches, where it pays off.
- Half-precision and IQ4 weights run faster on Apple Silicon CPUs, replaced weights are uploaded to the GPU again, and very small values keep their size in the half-precision KV cache.
- HDF5 data that was never written reads as the dataset's fill value instead of 0.
- Casts, merges and other exports list tensors they skipped or narrowed from float64.
- On X11, another program closing its window during a paste or drop no longer ends ModelDive.
- The headset page's menus, status lines and help are translated, and AR placement follows your controller or hand instead of your head.

### Changed

- The automatic update check runs once a day.
- The README separates recognised, runnable and inspect-only models, with numbers generated from the code. Install, verification and security-reporting docs are corrected, and the API reference is complete again.
- Tests no longer pass silently when their files are missing. CI pins its actions and the Rust version.

## [0.3.12] - 2026-12-21

### Meta Quest 3S VR & Passthrough AR Overhaul, Instant Cross-OS Wakeup & 1-Click MCP Agent Setup (OpenCode, Cursor, Claude Code, Antigravity, Codex)

- **Meta Quest 3S VR (`immersive-vr`) & Passthrough AR (`immersive-ar`) Verified at 90 FPS**: Fixed Quest 3S WebXR framebuffer completeness (`alpha: true` on `XRWebGLLayer`), removed `gpu-optimized` `TEXTURE_2D_ARRAY` depth-sensing black screen in passthrough AR, added 360° Cosmic Neural Observatory dome + grounded floor deck + stereoscopic depth motes + 3-D holographic Quest controllers and 5-finger skeletal hand tracking.
- **Pro Angled VR Cockpit Menu & Floating Live Console**: Added 30°-angled 15-button `Quick` cockpit menu with live hover glow, laser cursor dot, haptic feedback, animated loading/progress bar, dynamic `▶ Run Live Prompt` / `⏹ Stop Live Run` toggle, rounded-glass VR keyboard with 1-click prompt presets, gaze-aware `⌖ Recenter`, per-`(model + view)` saved `🎯 Place Here` placement in both VR and AR, and default-on floating Live Output / Top-k Next Token / Logit Lens console.
- **Cross-Thread UI Loop Wakeup (`modeldive_ui::wake()`) on macOS, Windows & Linux**: Background WebXR headset, MCP, and HTTP API calls now immediately wake idle or occluded desktop windows on all three OSes (`performSelectorOnMainThread`, `PostMessageW`, and Wayland/X11 `WakePipe`), plus 30 Hz live streaming and auto-approved interactive inspection rooms.
- **1-Click MCP Agent Setup (Cursor, Claude Code, Antigravity, Codex, OpenCode & VS Code)**: Highlighted MCP integration in `README.md`, **Run → API & MCP Server → Clients**, and Step 4 of first-run onboarding with 1-click Cursor deeplink and ready-to-copy configs for Claude Code, Antigravity, Codex, and OpenCode (`opencode.json` + `opencode mcp add`).

## [0.3.11] - 2026-12-20

### Apple Notarized macOS Releases, Metal Q2_K/Q3_K/IQ4_XS, Hardened AI Agent, Modular Architecture & UI Polish

- **Apple Developer ID Signed & Notarized macOS `.dmg` + Ed25519 Release Signatures**: Universal macOS `.app` and `.dmg` builds are now signed with Apple Developer ID, notarized & stapled via `notarytool` (zero Gatekeeper warnings), and all release checksums are signed with `SHA256SUMS.txt.sig` (`RELEASE_ED25519.pub`).
- **Metal Compute Kernels for `Q2_K`, `Q3_K`, and `IQ4_XS`**: Added MSL shaders (`mv_q2_k`, `mv_q3_k`, `mv_iq4_xs`) in `modeldive-engine` with CPU-vs-Metal numeric parity tests on Apple Silicon.
- **Hardened In-App AI Assistant**: Added context-window history compaction (`compact_history` preserving tool-call/result pairs), transient HTTP 429/502/503/504/529 retry with exponential backoff, automatic Anthropic `2023-06-01` fallback on 400 version errors, and clean max-round synthesis wrap-up.
- **Unified Import/Export & Cleaner Sidebar/Topbar**: Fixed Undo/Redo and Back/Forward topbar icon rendering via cached alpha masks (smooth semicircular arc, zero joint-overlap artifacts), made all sidebar categories independently collapsible with calm default folding and unclipped count pills, fixed `Section` enum ordering (`Run` & `Interpret` at #1/#2), and streamlined `[Split | Export]` with context-aware Export leading with the active model and research reports.
- **Modular Codebase & Optional Cargo Feature Flags**: Split `studio/src/lib.rs` (`opened.rs`, `app.rs`) and the 8 largest SRP hotspot files (`tutorial`, `sys`, `mac`, `bio_cram`, `hfquant`, `live`, `convert`, `hardware`) into focused submodules, and added default-on `bio`, `xr`, and `algorithms` Cargo features (`--no-default-features` builds a slim LLM/ML core).

## [0.3.10] - 2026-12-20

### Live LLM & Deep Dive Spotlight, Sidebar Priority & First-Run Simple Mode Guarantee

- **Sidebar Priority (`Live & Deep Dive` First)**: Promoted `Run` (`Live Galaxy`, `Chat`) and `Interpret` (`3-D World`, `Logit Lens`, `Attention`, `Thought Timeline`, `Patching`, `Steering`, `Circuits`) to #1 and #2 at the top of the sidebar above static `Inspect` tables.
- **Flagship 1-Click Live Demo on Home**: Clicking `Try Demo Model (Instant)` on Home now opens the instant offline demo LLM straight into **Live Galaxy** with live streaming (`run: true`).
- **Overview Live & Deep-Dive Launch Bar**: Added a prominent `Watch Live` (Primary), `3-D World`, `Logit Lens`, `Attention`, and `Chat` quick-launch strip at the top of `Overview` in both Simple and Advanced modes.
- **Skip-Setup Simple Guarantee**: Skipping first-run onboarding always lands first-time users cleanly in calm **Simple mode** (`advanced_controls = false`).

## [0.3.9] - 2026-12-20

### Global Borderless Tonal UI Across All 92 Views & Architecture Map Redesign

- **Global Borderless Tonal Design**: Softened `Theme::border` to whisper-quiet hairlines (`3.5%` dark / `4.5%` light), converted all shared controls (`dropdown`, `tabs/segmented`, `text_input`, `text_area`, `password`, `button`, `card`, `panel`) to recessed tonal surface fills (`t.inset` / `t.surface`) with borders only on focus/open or High Contrast mode, and redesigned **Architecture Map** (`views/archmap.rs`) with clean tonal cards, harmonized theme tokens, and focused CTA hierarchy.

## [0.3.8] - 2026-12-20

### Pro Visual Overhaul (Borderless Tonal UI & Cohesive Palette), 32× Smaller Compressed PNGs & Real-Hardware Windows/Linux/CUDA Polish

- **Pro Visual System & Borderless Tonal UI**: Upgraded Dark theme to a cohesive obsidian-slate neutral ramp (`#0B0D12` / `#0F1218` / `#151922` / `#1C212E`) and Light theme to crisp alabaster (`#F6F7F9` / `#FFFFFF` / `#E9ECF2`) meeting WCAG AA contrast (`>= 4.5:1`); harmonized accent colors across Hardware and Headset views; and removed noisy 1 px outlines from buttons, cards, panels, pills, topbar clusters, and icon tiles in favor of stepped tonal surface fills (retaining outlines in High Contrast mode).
- **32× Smaller Compressed PNG Snapshots**: Upgraded `ui/src/png.rs` with PNG Sub filtering and a zero-dependency pure-Rust fixed-Huffman LZ77 DEFLATE encoder, shrinking 2560×1600 UI snapshots from ~16.4 MB to ~491 KB.
- **Real-Hardware Windows, Linux & Onboarding Polish**: Show all 5 Onboarding Step 2 toolkit cards expanded by default; added Intel/AMD/Xeon/EPYC/Snapdragon system memory bandwidth estimation (`~76.8 GB/s` on 13th Gen Core i5); labeled non-Apple integrated GPUs clearly as `Integrated GPU · Shared RAM` / `GPU · INTEGRATED`; stripped Windows `\\?\` verbatim path prefixes in `summary` JSON; isolated strict FP32 `math` engine traces from `MODELDIVE_KV_F16=1`; eliminated all Cargo `1.100+` manifest warnings; and added the Verified Real-Hardware Matrix (macOS Apple Silicon, Windows 11, Ubuntu 24.04 Wayland/X11 + AT-SPI2, NVIDIA Tesla T4 CUDA 13) to `README.md`.

## [0.3.7] - 2026-12-20

### Metal K-Quant Shaders (`Q4_K`/`Q5_K`/`Q6_K`), Persistent CUDA VRAM Residency, LAPACK `dsyevd_` + `f64` Gram, JSON Mode & Supply-Chain Hardening

- **Metal K-Quant Compute Shaders, Persistent CUDA VRAM Residency & FP16 KV Cache**: Added fused `simd_sum` Metal compute shaders `mv_q4_k`, `mv_q5_k`, and `mv_q6_k` (verified against `quant::decode` reference) and wired GGUF types 12/13/14 in `linear.rs`; replaced per-call CUDA weight copies with persistent VRAM `ResidentBuf` (`cudaMalloc` + H2D once + `cublasSgemm` + `cudaFree` on drop); and added IEEE-754 FP16 KV cache storage (`Cache::new_f16()` / `MODELDIVE_KV_F16=1`) cutting attention KV RAM in half on long contexts.
- **Numerical Linear Algebra (`LAPACK dsyevd_` + `f64` Gram)**: Dynamically loads `dsyevd_` / `DSYEVD` on Linux and Windows in `analysis/src/linalg.rs` before falling back to Jacobi, and upgraded `accumulate_gram()` to full `f64` precision (`cblas_dgemm` / blocked `f64`) to preserve small singular values.
- **Ecosystem Interop & Algorithm Metadata**: Added OpenAI `response_format` (`json_object` and `json_schema`) structured JSON mode with markdown fence stripping in `server/openai.rs`, structured `metrics_numeric` output in `modeldive bench --json`, and `behavior` (`frames`, `is_animated`, `scales_with_n`) metadata in `modeldive algo show`.
- **Security, 2D Performance & Test Coverage**: Added optional `MODELDIVE_ALLOWED_ROOTS` workspace path allowlist in `catalog/util.rs`, Windows `Get-AuthenticodeSignature` check in `updater.rs` (`MODELDIVE_REQUIRE_AUTHENTICODE=1`), optional Ed25519 `SHA256SUMS.txt.sig` signing in `release.yml`, x86_64 AVX2 2D alpha blending (`blend_row_avx2`) in `ui/src/canvas.rs`, and expanded offline CLI integration tests (`cli/tests/cli_commands.rs`).

## [0.3.6] - 2026-12-20

### UI, UX & Onboarding Polish, RTL Topbar Fix, ⌘K Recent Views & macOS IME Context

- **RTL Topbar & Sidebar Visual Polish**: Fixed Arabic RTL overlap between `● Engine ready` and `Ask AI` in the topbar, softened topbar `Open…` to a secondary pill while on Home so the Hero card owns the sole primary blue CTA, and added a smooth 18 px bottom alpha-fade gradient to the sidebar scroll viewport to eliminate mid-glyph clipping above `Settings / About`.
- **Streamlined Onboarding & Interactive Tour Flow**: Tucked Step 2's 5 individual toolkit checkboxes behind a collapsible disclosure for `Experience::Beginner` so newcomers aren't overwhelmed, added concrete tok/s hints (`~4 tok/s`, `~8 tok/s`, `Max`) on Step 3, auto-loaded the instant offline Demo AI when launching the Spotlight Tour with no model open, and throttled the Tour's steady focus-ring pulse via `next_wake` (~30 fps) to keep idle CPU low.
- **Home Download Badges, `⌘K` Recent Views & macOS IME Context**: Added `Instant`, `~1 MB ↓`, `~700 MB ↓`, `~1 GB ↓`, and `Web` badges to Home's `Ready links & instant demos` strip; surfaced up to 5 recently visited views at the top of `⌘K` Command Palette; and wired macOS `NSTextInputClient::selectedRange` to report the focused text field's real UTF-16 caret/selection range for CJK reconversion and dictation.

## [0.3.5] - 2026-12-20

### Persistent Metal GPU Shaders, 18 MB Smaller Binary, OpenAI `/v1/embeddings` + Tools & Deep Security Hardening

- **Persistent Metal GPU Weight Residency & Fused Compute Shaders**: Added persistent `MTLBuffer` weight residency (`4 GiB` resident budget, freed on drop) with fused `simd_sum` Metal compute shaders for `F32`, `F16`, `BF16`, `Q8_0`, and `Q4_0` covering both single-token decode (`m = 1`) and multi-token prefill; replaced per-layer OS thread spawning in CPU prefill with lock-free `AtomicUsize` work-stealing `pool::run`, and upgraded attention `Q·Kᵀ` to SIMD `dot_f32`.
- **18 MB Smaller Binary (Zero-Dependency LZ4 i18n Compression)**: Added `studio/build.rs` to deduplicate all 11,280 English i18n keys across 24 locales and LZ4-compress the embedded translation tables (26.8 MB → 8.8 MB), trimming the release binary by ~22% while keeping all 92 views, bioinformatics, WebXR, 1,041 algorithms, and 25 languages compiled in by default.
- **OpenAI `/v1/embeddings` & Tool Calling**: Added `POST /v1/embeddings` (mean-pooled, L2-normalized final-layer hidden-state embeddings) and OpenAI `tools` support (`<tool_call>` schema injection & `message.tool_calls` extraction), plus `429 Retry-After` backpressure on busy inference routes.
- **Security & Trust Boundary Hardening**: Closed read-only API token → XR `pair_code` privilege escalation, made LAN WebXR fail closed when HTTPS fails, added `nameConstraints` (`pathlen:0`) to the local XR CA, added 30-day TTL and immediate WS revocation checks for paired headsets, narrowed XR CSP to `connect-src 'self'`, made HTTP `/v1` preflight fail closed, blocked `<settings>/plugins/`, `~/.gitconfig`, and autostart/systemd paths, pinned vetted IPv4/IPv6 addresses in `curl --resolve` to prevent DNS rebinding TOCTOU, and added optional Apple Developer Team ID enforcement in the macOS updater.
- **Parser, Math, UI & Release Supply-Chain Fixes**: Added cycle/recursion/memory/overflow guards across PyTorch pickle (`iterative Drop`), `.h5ad`, BAM/BAI, CRAM, PNG (`inflate_max`), Flax, tokenizer regex, LaTeX (`math_tex`), and the algorithm DSL; fixed 3-D t-SNE Student-t KL gradient, `CacheGuard` sliding-window/recurrent rollback, BLAS worker panic propagation, Jacobi eigenvector skip, ObjC `BOOL` FFI soundness, Home screen 120 Hz idle CPU burn (`next_wake`), and per-view `catch_unwind` crash isolation; gated `release.yml` on full 3-OS tests + clippy with `ref` checkout pinning, immutable tags, and GitHub build provenance attestations.

## [0.3.4] - 2026-12-14

### Back/Forward Navigation, App-Wide Undo/Redo, Saved History & GPU/ANE/NPU/TPU Cores

- **Topbar Back, Forward, Undo & Redo Controls**: Added compact pure-vector `[ ‹ | › | 🕒 ]` navigation/history and `[ ↶ | ↷ ]` undo/redo pill groups right beside the ModelDive brand in both Simple and Advanced layouts, with destination/action tooltips, RTL mirroring, and global shortcuts (`⌘[`/`⌘]`, `Alt+←`/`Alt+→`, `⌘Z`/`⇧⌘Z`/`Ctrl+Y`, `⇧⌘H`).
- **Unified App-Wide & View-Level Undo / Redo**: Automatically tracks and reverts app/workspace state (Simple↔Advanced layout, theme, hover explanations, learning guides, Ask AI panel, split pane, sidebar filter, language, onboarding customisation, and shared layer/head/token/prompt coordinates) alongside view-local undo stacks in **Data Prep**, **Node Pipeline**, **Architecture Designer**, **Weight Editor**, and **3-D Scenes**, while preserving native per-field text undo/redo inside focused text inputs.
- **Persistent Saved History (`history.json`) & 3-Tab History Popover**: Saves navigation stacks, visited-view timelines (including Home/Welcome), undo/redo stacks, and activity logs across app restarts using off-thread atomic writes; upgraded the History popover into a 3-tab hub (**Visited** | **Actions** | **Results**) with direct jump-to-view, click-to-undo/redo timeline steps, and Clear actions.
- **GPU Cores, Apple Neural Engine (ANE), NPU & TPU Telemetry (Cross-OS, Zero Dependencies)**: Extended hardware discovery with native macOS IOKit `AGXAccelerator` GPU core/cluster/gen/live utilization & `H1xANELoadBalancer` Apple Neural Engine (ANE cores + TOPS), NVIDIA CUDA SM/CUDA/Tensor cores & NVML utilization, Linux AMD KFD Compute Units & DRM load, Intel AI Boost / AMD Ryzen AI XDNA / Qualcomm Hexagon / Rockchip / Gaudi NPUs (Linux sysfs/PCI + Windows SetupAPI), Google Cloud TPU v2–v6e Trillium (PCI `0x1ae0` + HBM capacity), and Google Coral Edge TPU (PCIe/USB), rendered as interactive visual core grids in **System & Hardware**.

## [0.3.3] - 2026-12-14

### Studio-Wide Redesign, 60 fps Motion Previews & Cross-OS Per-Core Telemetry

- **True Vector Logo Intro & Redesigned Topbar**: Fixed the Frame-0 self-skip on *Replay intro* and rebuilt the launch animation as a progressive pure-vector stroke-tracing → SDF fill assembly; redesigned the topbar header with unified `30 pt` heights, vector icons, inset `Search ⌘K` pill, framed `Split | Import | Export` toolbar, and centered `✦ Ask AI •` indicator.
- **Per-Core CPU Topology & Live Load (macOS, Linux, Windows)**: Added zero-dependency per-core detection (`Performance`, `Efficiency`, `LowPower`, `Standard`), cluster & L2 cache metadata, and live per-core utilization sampling (`host_processor_info`, `/sys` + `/proc/stat`, `GetLogicalProcessorInformationEx` + `NtQuerySystemInformation`), displayed as an interactive per-core grid in **System & Hardware**.
- **33 Bespoke 60 fps Motion-Graphics Previews**: Replaced generic model-required empty screens across 100% of studio views with unique live pure-vector animations, tailored headlines, discovery checklists, and single-line action strips.
- **Redesigned Core Studio Views**: Overhauled **Math & Equations** (3-panel interactive studio), **Settings** (aligned trailing rail + Hover Explanations toggle), **Recordings** (animated replay preview & quick-start cards), **Architecture Map** (framed File Byte Map card & untruncated legend strip), **API & MCP Server** (sanitized stdio paths with zero dev-path leaks + interactive Scope Cards in Tokens), **VR / WebXR Headset**, **Loaded Models** (native `Browse…` + RAM budget bar), **Paper Figures** (styled publication tables + `~/Documents` default path), **Agent Lab** (responsive toolbar fixing clipped `Hide panels`, live Agent DAG empty preview, and Visual Eval Case Cards builder), **Datasets 3-D**, and **Data Prep** (icon tabs + branded Hugging Face & Kaggle strips).
- **CI Minute Optimization**: Streamlined `.github/workflows/native.yml` to run Linux (`1×`) + cached cross-OS checks on `main` pushes and the full macOS/Windows/Linux matrix on PRs and manual dispatches.

## [0.3.2] - 2026-12-13

### Experience, Onboarding & Studio Polish

- **Personalised Customisation Onboarding**: Added a 4-step setup wizard tuning experience level, learning/engineering goal, active workspace modules, appearance, language, and starting screen with live preview and instant rollback on Skip.
- **App-Wide Simple vs Advanced Layout**: Defaulted ModelDive to a calm, distraction-free Simple layout across the whole app with a single unified `Simple | Advanced` switch in the top bar and Settings (removing 9 duplicate per-view toggles), plain-English Beginner Guides, and an interactive 5-step ML & AI Learning Path.
- **Interactive In-App Spotlight Tour**: Rebuilt the App Tour into a live spotlight coachmark guide pointing directly at real UI landmarks (`Open…`, `Simple | Advanced`, `Sidebar`, `Workspace`, `Ask AI`, `Settings`) with clickable cutout interaction, live completion feedback, smooth spotlight gliding, pure-vector icons, RTL mirroring, and Linux/Wayland/X11/Windows/macOS parity.
- **Structured Home Screen, Motion Graphics & Brand Icons**: Redesigned Home with distinct tinted Hero, animated 5-step ML & AI Learning Path (live pure-vector motion-graphic previews for Neural Networks, Tokens, Softmax, Attention, and Algorithms), authentic pure-vector **Hugging Face** and **Kaggle** brand icons on Hero & starter actions, color-coded Goal cards, edge-to-edge scrolling without mid-air bottom cutoffs, and unified single-line horizontally scrollable strips (`hstrip`) across the app (`Home`, `Bioinformatics`, `Settings`, `Overview`, `Design`, `Convert`, `Fine-Tune`, `Node Pipeline`, `Steer`, `Glossary`, `Onboarding`).
- **GitHub Release Monitor & 1-Click Updater UI**: Added background GitHub Releases monitoring on startup with a calm top update banner, SHA-256-verified update details modal, skip-version persistence, and Settings/About controls.
- **NVIDIA & Cross-Platform GPU Detection**: Expanded hardware discovery across NVIDIA (`NVML`, `nvidia-smi`, `CUDA`), Vulkan, Apple Metal, Windows WMI/DXGI, and Linux DRM/sysfs with live VRAM telemetry and memory accounting.

### Security & Hardening

- **SSRF, Path-Traversal & Auth Lockdown**: Blocked private-IP/redirect SSRF and path traversal across Hugging Face Hub, Kaggle, local file copy, archive extraction (with depth cap and RAII cleanup), HDF5/ONNX/TensorFlow/CoreML/Paddle/bio readers, and remote HTTP fetches (`net.rs`, `voice.rs`); closed capability scope & confirmation bypasses across `pipeline.run*`, `plugins`, `assistant`, `snapshot.view`, `settings.set`, and `script_console.run`; enforced per-IP auth backoff, cross-process atomic `clients.json` locking, task ownership checks, HTTP Slowloris/SSE slot limits, WebXR pairing/Host/RFC 6455 hardening, TLS key permission tightening (`0700`/`0600`), and fail-closed architecture-aware updater verification with SemVer pre-release ordering and rollback.
- **Zero-Panic Parser & Codec Bounds**: Eliminated OOM/integer-overflow/panic edge cases across UBJSON, HDF5 (`inflate_max`, dense `0x15` attributes, BF16 vs FP16, `fletcher32`), Blosc (`BLOSC_DELTA`), SZIP, XZ (CRC64), Zstd, Bzip2, Deflate, ZIP, Pickle, SSTable, XGBoost, LightGBM, GGUF/GGML, ONNX, TFLite, CoreML, Keras, PyTorch, MATLAB, ExecuTorch, `.h5ad`, `.mzML`, BAM/BGZF/BAI/BCF, and CRAM v3.1.
- **MCP & OpenAI API Protocol Compliance**: Resolved MCP `2026-07-28` version-negotiation deadlock, added `session.initialized` and non-blocking stdio cancellation, enforced per-client session caps and revocation checks, and aligned OpenAI streaming `delta.role`, usage timestamps, `500 server_error`, legacy `logprobs`, and `GET /v1/models/{id}`.

### Cross-Platform Parity (Zero External Crates)

- **Windows Native Parity**: Implemented zero-dependency Win32 `CreateFileMappingW`/`MapViewOfFile` memory mapping and `MoveFileExW` atomic replacement, DirectWrite COM text shaping, WIC image decoding, Media Foundation audio decoding, Win32 Credential Manager keychain, COM `IFileOpenDialog`/`IFileSaveDialog`, `DwmFlush` vsync, dynamic DWM dark titlebar, `CREATE_NO_WINDOW` subprocess spawning, and MSI `PATH` registration.
- **Linux Native Parity**: Implemented async XDG Desktop Portal (`FileChooser` & `Settings`), Secret Service D-Bus (`org.freedesktop.secrets`), color emoji rasterisation via FreeType, Wayland `wp_fractional_scale_manager_v1`, `ShmCursor`, `zwp_text_input_v3`/XKB compose IME, X11 `INCR` clipboard & modifier fixes, pure-Rust PNG / JPEG / FLAC decoders, and an `ubuntu-22.04` glibc 2.35 release baseline.
- **UI Safety, Accessibility & i18n/RTL**: Fixed Wayland alignment, Win32 DIB/clipboard borrow bounds, canvas row assertions, parallel-clear deadlock, OS handle leaks, and GPU telemetry caching; added High-Contrast and Reduced-Motion modes, modal focus traps, BiDi/RTL ligature caret interpolation & mirroring across all surfaces, native macOS/Windows locale detection, and completed all 106 missing translation keys across all 24 language tables.

### Engine, Analysis & Scientific Accuracy

- **Accelerated Kernels & Runners**: Unified `sgemm` across `analysis` and `engine` (runtime-loaded OpenBLAS/MKL + cache-blocked AVX2/NEON SIMD), fixed CUDA DLL pairing and GPU tile lock contention, added dynamic NTK/LongRoPE KV re-rotation, sliding-window KV eviction, MLA GGUF, `O(L log L)` BPE/NFC/NFKC/Unigram/WordPiece tokenizers, exact `FrozenRead` DLA, streaming sharded `hfquant`/`merge`, real `u16` `half_ckpt`, per-pair DPO/SimPO/ORPO, sequence-packing block-diagonal masks, and Stockham FFT Whisper decoding.
- **Honest Scientific & Algorithmic Analysis**: Fixed CellGemma (no fabricated LFC/self-correlation, real LayerNorm, unbounded genes), CASP GDT-TS & full `L_target` TM-score, DSSP Proline/chain/π-helix handling, Leiden graph PAE domain segmentation, Turner 2004 `tstackh`/`int21`, Bjellqvist pKa, `O(n log n)` FM-index, Welford 4th-order stats, true spectral condition numbers, honest algorithm complexity $R^2$ fitting, and expanded 2025/2026 architecture detection.
- **Packaging, CI & CLI Hardening**: Split `[profile.release]` vs `[profile.dist]` LTO profiles, pinned `appimagetool 1.9.1` by SHA-256, scoped workflow permissions (`contents: read`), added macOS entitlements and inside-out signing/stapling, added CLI `--help`, unknown-flag rejection, `--json -`/`@file`, `token forget`, `kaggle://`, signal handling, and standardized exit codes.

## [0.3.1] - 2026-12-06

### Highlights

- **Sub-Millisecond 120 Hz ProMotion Native Engine**: Zero-copy `IOSurface` rendering, ARM64 NEON
  blenders, GCD parallel clears, single-probe text/icon caching, and `kCFRunLoopCommonModes`
  display-link scheduling (`0.68–1.52 ms` p50 at `2880×1800` Retina), plus hardened native
  Wayland/X11 on Linux and Win32/DirectWrite on Windows.
- **Cross-Platform GPU & SIMD Acceleration**: Apple Metal `MPSMatrixMultiplication` and Accelerate
  AMX on macOS; dynamic runtime-loaded NVIDIA CUDA `cuBLAS`, `OpenBLAS`, and `x86_64`
  `AVX2/FMA/F16C` kernels on Windows and Linux.
- **1-Click Instant Start & Ready Links Everywhere**: Built-in offline `<1 MB` Demo Transformer,
  instant sample databases, Guided Goal Workflows, and 1-click ready links to Google DeepMind
  (`Gemma 3`, `AlphaFold DB`, `SigLIP`, `Flan-T5`), Hugging Face, Kaggle, RCSB PDB, and UniProtKB.
- **Seamless Studio UX & 1-Click Auto-Updater**: Drawn 5-layer logo intro, subtle rounded edges,
  separate `↓ Import` and `↑ Export` buttons with portable `.modeldive.json` bundles and HTML /
  Markdown research reports, `Basic | Advanced` progressive disclosure inside deep pro views,
  Synced Split-Pane (`⌘\`), interactive App Tour, and SHA-256-verified 1-click **Install & Restart**.
- **Prebuilt Desktop Installers**: macOS Universal `.dmg`, Windows `.msi` & portable `.zip`, Linux
  `.AppImage`, `.deb`, and `.tar.gz`, plus `SHA256SUMS.txt`, Homebrew Cask, and Winget manifests.

## [0.1.0] - 2026-11-27

Initial public open-source release of ModelDive under the **MIT License**.

### Highlights

- **Zero-Dependency Native Application (`native/`)**: Single Rust workspace with zero external
  crates (`core`, `analysis`, `engine`, `ui`, `studio`, `cli`), binding directly to native OS
  frameworks on macOS, Windows, and Linux. Works 100% offline with zero telemetry.
- **36 Model Formats & 100% Upstream Registry Coverage (2,029 / 2,029)**: Native memory-mapped
  readers for Safetensors (all 22 dtypes), GGUF (little- & big-endian, all 36 tensor types, 180
  architectures, 101 pre-tokenizers), legacy GGML, ONNX (`.onnx`, `.onnxtxt`, `.textproto`, all 211
  operators, opset 29 / ML 5), ONNX Runtime (`.ort`), restricted non-executing PyTorch checkpoints
  (including legacy pre-0.4 `.tar`), TensorFlow SavedModel/GraphDef/checkpoints, TFLite (all 23
  types & 209 ops), Core ML (`.mlmodel` / `.mlpackage`), OpenVINO IR, ExecuTorch (`.pte` +
  XNNPACK/CoreML/Vulkan delegates), Keras 3, HDF5 (v4 `EASB`/Zstd/Blosc/SZIP), Flax/JAX, Equinox,
  Orbax (OCDBT B-tree + Zarr v2/v3), CTranslate2, XGBoost, LightGBM, CatBoost (`.cbm`/JSON incl.
  categorical/CTR/text/embedding), scikit-learn, Caffe, Darknet, NCNN, MXNet, PaddlePaddle, MNN,
  MATLAB `.mat`, NumPy `.npy`/`.npz`, TorchServe `.mar`, and `.zip`/`.tar.*` archives.
- **13 Runnable Model Kinds**: Decoder LLMs (Llama, Qwen, Gemma, Mistral, DeepSeek, Mixtral MoE,
  Mamba/Mamba-2, RWKV, and more), encoder-decoder translation, Whisper & wav2vec 2.0 speech,
  text encoders/embedders/rerankers, vision encoders & VLMs, VITS/MMS-TTS, Stable Diffusion latent
  diffusion, RL policies, time-series forecasters, PyTorch Geometric GNNs, GANs & normalising
  flows, and recommenders.
- **3-D Walk-Inside World, Model MRI & WebXR**: Interactive first-person 3-D model explorer with
  live sampling controls, 3-D weight MRI flights, and local WebXR VR/AR streaming.
- **Mechanistic Interpretability & Typeset LaTeX Math**: Live token galaxy with telemetry panels,
  Logit Lens, Attention & Head views, Attribution, Activation Patching, Concept Steering, Circuits,
  Sparse Features, Experts routing, Probes, Neuron Biographies, Thought Timeline, and live typeset
  LaTeX equations checked numerically against the engine.
- **1,041+ Interactive Algorithms & 1M+ Catalogue**: Step-by-step animated algorithm traces, live
  operation counters, algorithm races, empirical complexity curve fitting, 3-D visualisations, and
  a searchable bulk catalogue.
- **Bioinformatics, DeepMind AlphaFold DB & CellGemma Suite**: Native zero-crate connectors (with
  offline disk cache) for **DeepMind AlphaFold DB** (predicted mmCIF structures + PAE matrices +
  pLDDT confidence/IDR profiling + PAE rigid domain segmentation), **UniProtKB** search/entries,
  experimental **RCSB PDB** structures (with **TM-score / GDT-TS / RMSD / lDDT** superposition),
  and **InterPro** domain annotations; native **Google DeepMind CellGemma (`google/cellgemma-e4b`)**
  checkpoint detection, Stage 2 `ExpressionDecoder` MLP inference, AnnData `.h5ad` cell queries,
  CLI (`modeldive bio cellgemma`), and a dedicated **Live CellGemma** real-time perturbation mode
  (`Cell Response − Mean = Residual Response`, Diff. Expression, Perturbation Effects, Obs. vs.
  Pred., and 3-D WebXR constellation); plus 33 traced biology algorithms (DSSP/Ramachandran,
  Relative Contact Order, 3Di structural alphabet, Kyte–Doolittle/$pI$, Turner 2004 RNA folding)
  and clean-room readers for FASTA, FASTQ, SAM, BAM, CRAM v3.0 & v3.1 (rANS Nx16, Adaptive
  Arithmetic, FQZcomp v5, `tok3`, `.crai` slice-level streaming), VCF, BCF, GFF/GTF, BED, CSIv1
  (`.csi` for >512 Mb chromosomes), PDB, mmCIF, Newick, AnnData (`.h5ad`), and mzML.
- **Training, Fine-Tuning, Quantisation & Merging**: From-scratch model designer & pipeline canvas,
  LoRA / QLoRA / DPO / SimPO / ORPO fine-tuning, GGUF K- & I-quants with `imatrix`, GPTQ, AWQ, HQQ,
  EXL2, clean-room QuIP# E8P (with pure algebraic Paley/Williamson/Cooper–Wallis Hadamard matrices),
  QuaRot offline Hadamard rotation, MLX export, and Linear / SLERP / Task Arithmetic / TIES / DARE
  merging.
- **Unified Automation (540+ Capabilities)**: Local `127.0.0.1` HTTP API (`/v1`, OpenAPI 3.1),
  OpenAI-compatible inference routes, MCP server (stdio and Streamable HTTP) with scoped bearer
  tokens, CLI (`modeldive call`), and an in-app assistant.
- **25 Interface Languages, Native RTL & Packaging**: Built-in translations including full Arabic,
  Hebrew, Persian, and Urdu RTL mirroring; WCAG AA light and dark themes; macOS `.app`/`.dmg`,
  Windows `.zip`/`.msi`, and Linux `.deb`/AppImage packaging recipes; Finder file-association
  opening; structured crash reports and versioned settings; deterministic reader fuzz suite.
- **100% Pure MIT Licensing**: Clean-room QuIP#, algebraic Hadamard constructions, published-paper
  model merging, pure-mathematical formant-synthesised `sample_speech.wav`, and self-contained
  embedded data assets.
