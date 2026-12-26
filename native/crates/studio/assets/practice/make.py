"""Writes the practice data (flowers.csv, messy.csv, predictions.csv, sales.csv, stories.txt). Fixed seeds: same files every time.

chat.jsonl and eval.jsonl are written by hand in chat.txt and eval.txt and only packed here.
Run: python3 make.py
"""
import json
import math
import pathlib
import random

HERE = pathlib.Path(__file__).parent


def flowers():
    """Three kinds of made-up flowers. The clouds overlap a little, so no model is perfect."""
    r = random.Random(41)
    kinds = {  # petal length, petal width, stem height, leaves: (mean, spread)
        "daisy": ((2.1, 0.38), (0.72, 0.16), (24.0, 5.5), (9.0, 2.2)),
        "poppy": ((3.5, 0.50), (2.55, 0.42), (43.0, 8.5), (6.2, 1.7)),
        "tulip": ((4.6, 0.55), (2.05, 0.38), (36.0, 6.5), (3.6, 1.1)),
    }
    rows = []
    for kind, ms in kinds.items():
        for _ in range(100):
            v = [r.gauss(m, s) for m, s in ms]
            rows.append([f"{max(0.4, v[0]):.1f}", f"{max(0.2, v[1]):.1f}", f"{max(6.0, v[2]):.1f}", str(max(1, round(v[3]))), kind])
    r.shuffle(rows)
    return rows


HEAD = "petal_length_cm,petal_width_cm,stem_height_cm,leaves,flower"


def messy():
    """80 of those rows with the mistakes real tables have."""
    r = random.Random(7)
    rows = [list(x) for x in flowers()[:80]]
    for i in (3, 17, 29, 44, 61, 70):
        rows[i][r.randrange(4)] = ""  # missing
    rows[52][4] = ""  # a row without its class
    rows[11][2] = "3900.0"  # typed in the wrong unit
    rows[38][0] = "47.0"  # a point in the wrong place
    rows[25][3] = "five"  # a word where a number belongs
    rows[58][1] = "n/a"
    rows[66][4] = " Tulip"  # the same class written another way
    for i in (8, 33, 47):
        rows.insert(i + 9, list(rows[i]))  # the same row twice
    return rows


def predictions():
    """What a simple classifier says about 200 flowers it never saw, after learning from the other
    100. It is naive Bayes given each flower's two petal numbers three times over, as happens when
    a table repeats a column: it still picks well, and is far too sure of itself."""
    rows = flowers()
    learn, judge = rows[:100], rows[100:]
    kinds = ["daisy", "poppy", "tulip"]
    seen = [0, 0, 0, 1, 1, 1, 2, 3]  # which column each input reads
    fit = {}
    for k in kinds:
        own = [[float(r[c]) for c in seen] for r in learn if r[4] == k]
        means = [sum(c) / len(c) for c in zip(*own)]
        fit[k] = [(m, max(0.05, (sum((x - m) ** 2 for x in c) / len(c)) ** 0.5)) for m, c in zip(means, zip(*own))]
    out = ["label," + ",".join(kinds) + ",group"]
    for r in judge:
        score = [sum(-math.log(s) - 0.5 * ((float(r[c]) - m) / s) ** 2 for c, (m, s) in zip(seen, fit[k])) for k in kinds]
        top = max(score)
        e = [math.exp(x - top) for x in score]
        group = "short stem" if float(r[2]) < 30 else "tall stem" if float(r[2]) > 42 else "middle stem"
        out.append(f"{r[4]}," + ",".join(f"{x / sum(e):.6f}" for x in e) + f",{group}")
    return out


SALES = "weekday,warm,offer,yesterday,last_week,sales"


def sales():
    """A bakery's day: kilos of bread sold. Weekends are strong, a warm day and an offer help, and
    a slow wave runs through the year. Each row knows only what was known the evening before."""
    r = random.Random(12)
    week = [0.0, -6.0, -3.0, 2.0, 11.0, 30.0, 17.0]
    days = []
    for d in range(607):
        warm = 14 + 9 * math.sin(2 * math.pi * (d - 80) / 365) + r.gauss(0, 3)
        offer = 1 if r.random() < 0.16 else 0
        kilos = 80 + week[d % 7] + 0.9 * (warm - 14) + 16 * offer + 5 * math.sin(2 * math.pi * d / 90) + r.gauss(0, 3.2)
        days.append((d % 7 + 1, warm, offer, kilos))
    return [f"{w},{t:.1f},{o},{days[i + 6][3]:.1f},{days[i][3]:.1f},{k:.1f}" for i, (w, t, o, k) in enumerate(days[7:])]


def stories(target=150_000):
    r = random.Random(2024)
    pick = r.choice
    kids = ["Mira", "Tom", "Sana", "Leo", "Nour", "Ben", "Ada", "Omar", "Lily", "Kofi", "Yara", "Max", "Ines", "Sam"]
    animals = {"fox": ["small", "red", "quick"], "rabbit": ["white", "shy", "soft"], "owl": ["old", "wise", "sleepy"], "bear": ["big", "brown", "gentle"], "duck": ["yellow", "noisy", "funny"],
               "cat": ["grey", "lazy", "curious"], "frog": ["green", "tiny", "happy"], "goat": ["stubborn", "hungry", "brave"], "mouse": ["little", "clever", "quiet"], "turtle": ["slow", "patient", "kind"]}
    places = [("the garden", "under the old apple tree"), ("the forest", "between the tall trees"), ("the beach", "near the blue water"), ("the hill", "where the wind was strong"), ("the farm", "behind the red barn"),
              ("the river", "beside the wooden bridge"), ("the park", "next to the pond"), ("the village", "in front of the bakery")]
    things = [("kite", "fly it", "in a tree"), ("ball", "play with it", "under a bush"), ("boat", "sail it", "behind a rock"), ("lamp", "light it", "in an empty box"), ("drum", "play it", "under a blanket"),
              ("book", "read it", "on a high shelf"), ("key", "use it", "in the long grass"), ("basket", "fill it", "behind the door"), ("hat", "wear it", "on a fence"), ("bell", "ring it", "in a deep hole")]
    colours = ["red", "blue", "green", "yellow", "silver", "orange"]
    weather = [("The sun was warm", "sunny"), ("It was raining", "rainy"), ("The snow was deep", "snowy"), ("The wind was loud", "windy"), ("The sky was clear", "quiet"), ("There was fog everywhere", "foggy")]
    food = ["bread", "soup", "apples", "honey", "warm milk", "pancakes", "berries", "carrots"]
    feel = [("sad", "smiled again"), ("worried", "felt calm"), ("tired", "felt strong"), ("afraid", "felt brave"), ("angry", "laughed"), ("lonely", "had a friend")]
    lessons = ["It is good to share.", "Asking for help is not weak.", "Small friends can do big things.", "Slow and careful is often faster.", "A kind word costs nothing.", "Looking twice is better than crying once.",
               "Everyone is good at something.", "A mistake is a place to start again."]
    names = ["Pip", "Bruno", "Dot", "Hazel", "Momo", "Tiko", "Olive", "Rumi", "Nib", "Clover"]

    def a(w):
        return ("an " if w[0] in "aeiou" else "a ") + w

    def story():
        kid, (kind, looks) = pick(kids), pick(sorted(animals.items()))
        look, name = pick(looks), pick(names)
        (place, spot), (thing, use, hidden), col = pick(places), pick(things), pick(colours)
        (sky, day), eat, (bad, good) = pick(weather), pick(food), pick(feel)
        thing_c = f"{col} {thing}"
        the = f"the {thing}"
        s = []
        # Who and where.
        s.append(pick([
            f"One {day} morning, {kid} went to {place}.",
            f"{kid} lived near {place}. {sky} that day.",
            f"Once there was {a(look)} {kind} called {name}. {name} lived in {place}.".replace("in the hill", "on the hill").replace("in the beach", "on the beach").replace("in the farm", "on the farm").replace("in the river", "by the river"),
            f"{sky}, but {kid} wanted to go to {place}.",
        ]))
        if name not in s[0]:
            s.append(pick([f"There, {spot}, sat {a(look)} {kind}. Its name was {name}.", f"{a(look).capitalize()} {kind} called {name} was waiting {spot}.", f"\"Hello,\" said {a(look)} {kind}. \"I am {name}.\""]))
        else:
            s.append(pick([f"Every day {name} met {kid} {spot}.", f"One day {kid} came to visit.", f"{kid} was the best friend of {name}."]))
        # What is wrong.
        s.append(pick([
            f"{name} was {bad}. \"I lost my {thing_c},\" said {name}. \"I wanted to {use} today.\"",
            f"{kid} had {a(thing_c)}. Then {the} was gone, and {kid} was {bad}.",
            f"\"Why are you {bad}?\" asked {kid}. \"Because I cannot find my {thing_c},\" said {name}.",
            f"They wanted to {use.replace('it', 'the ' + thing_c)}, but it was not there. {name} was {bad}.",
        ]))
        # Trying.
        other = pick([k for k in sorted(animals) if k != kind])
        s.append(pick([
            f"First they looked {spot}. Nothing was there. Then they asked {a(pick(animals[other]))} {other}.",
            f"{kid} looked to the left, and {name} looked to the right. They looked for a long time.",
            f"They walked and walked. When they were hungry, they ate {eat} and rested.",
            f"\"Do not worry,\" said {kid}. \"We will look together.\" So they did.",
            f"{name} wanted to stop, but {kid} said, \"Let us try one more time.\"",
        ]))
        if r.random() < 0.55:
            s.append(pick([
                f"The {other} said, \"I saw something {col} this morning.\"",
                f"On the way they met {a(other)}. The {other} wanted to help too.",
                f"They were almost home when {name} heard a sound.",
                f"It was getting dark, and the {other} brought a light.",
            ]))
        # The end.
        so_far = " ".join(s)
        whose = "your" if "my" in so_far.split() or f"{kid} had a" in so_far else "the"
        speaker = name if f"{kid} had a" in so_far else kid
        s.append(pick([
            f"At last they found {the} {hidden}. {name} jumped for joy.",
            f"And there it was, {hidden}! \"Here is {whose} {thing},\" said {speaker}.",
            f"The {thing} was {hidden}. They pulled it out, and it was not broken.",
        ]))
        s.append(pick([f"After that, {name} {good}.", f"They shared {eat} and laughed until the evening.", f"{kid} and {name} went home and ate {eat}.", f"That night they both slept very well.", f"\"Thank you,\" said {name}. \"You are a good friend.\""]))
        if r.random() < 0.6:
            s.append(pick(lessons))
        return " ".join(s)

    out, size, seen = [], 0, set()
    while size < target:
        t = story()
        if t in seen:
            continue
        seen.add(t)
        out.append(t)
        size += len(t) + 2
    return "\n\n".join(out) + "\n"


def chat():
    rows = []
    for line in (HERE / "chat.txt").read_text().splitlines():
        if line.strip():
            q, a = (x.strip() for x in line.split(" | "))
            rows.append(json.dumps({"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}]}, ensure_ascii=False))
    return rows


def evals():
    r = random.Random(5)
    rows = []
    for line in (HERE / "eval.txt").read_text().splitlines():
        if line.strip():
            topic, q, good, *bad = (x.strip() for x in line.split(" | "))
            choices = [good, *bad]
            r.shuffle(choices)
            rows.append(json.dumps({"question": q, "choices": choices, "answer": choices.index(good), "topic": topic}, ensure_ascii=False))
    return rows


def write(name, text):
    (HERE / name).write_text(text)
    print(f"{name}: {len(text)} bytes")


write("flowers.csv", "\n".join([HEAD, *(",".join(x) for x in flowers())]) + "\n")
write("messy.csv", "\n".join([HEAD, *(",".join(x) for x in messy())]) + "\n")
write("predictions.csv", "\n".join(predictions()) + "\n")
write("sales.csv", "\n".join([SALES, *sales()]) + "\n")
write("stories.txt", stories())
write("chat.jsonl", "\n".join(chat()) + "\n")
write("eval.jsonl", "\n".join(evals()) + "\n")
