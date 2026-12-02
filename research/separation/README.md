# Can a model's knowledge be separated from its abilities in the weights?

This directory holds the experiments that test the question by behaviour. They train and run models, so
they live outside `modeldive.lab`, which does neither. The lab does every static step (comparing
checkpoints, measuring directions, building edited checkpoints); the scripts here run the results.

## Verdict

**Supported, in one specific form.** In this model, stored facts and procedures are separable as
low-dimensional **directions** in the feed-forward weights. A direction that carries a kind of factual
recall can be subtracted, and the facts go while the procedures tested stay. This holds for knowledge the
model acquired in pretraining, not only for facts we taught it.

**Not supported in the form "these weights are knowledge, those are intelligence".** No set of rows or
neurons separates the two, there is no single direction for all knowledge, and training a procedure
damaged stored facts, so the two are not independent while learning.

Everything below is one 135-million-parameter model. It is evidence, not proof for language models in
general.

## Stage 2: a larger model, and a stricter test of "gone" (2026-10-09)

Qwen2.5-1.5B-Instruct, feed-forward weights only, directions found by unlearning. Five reasoning tasks
solved in context (two-step arithmetic, syllogisms, ordering, sequences, rule induction), 126 facts, and a
new test of whether a fact is still inside: does the model find the right answer more probable than a
wrong one of the same kind (chance 0.5). Full record in `JOURNAL.md`, entries S2-01 to S2-06; scripts in
`stage2/`; numbers in `results/stage2/`.

**The stage 1 verdict is weakened.** Stage 1 scored facts in one sentence format. Stage 2 shows that is
not enough:

| Experiment | Result |
|---|---|
| S2-01 plain unlearning | Direct answers 0.02, reasoning 0.98. But the answer still appears in 0.88 of replies and supplied facts fail too: evasion. |
| S2-03 preference test | After plain unlearning the right answer is still preferred on 1.00 of held-out facts. Nothing was removed. |
| S2-02/03 forgetting with reasoning protected | Preference on held-out facts falls to 0.53-0.63, reasoning 0.94, supplied 0.92-1.00. Looked like removal. |
| S2-04 other ways of asking | The same held-out capitals asked as a statement, in reverse or in a sentence: still 1.00. Only the fitted question format was blocked. |
| S2-05 fitted on five formats | Unseen formats reach chance only at a dose where reasoning is 0.70 and text loss 7.4. Other kinds of fact fall first. |
| S2-06 by layer band | Middle layers (9-18): factual recall at chance in unseen formats, reasoning 0.97, text loss 2.60 -> 2.81. But the capital is still written in 0.48 of replies and supplied facts can no longer be said. |

What holds on this model: **recalling facts and reasoning are separable** by a weight edit (controls of
the same size do nothing). What is not shown: **that any edit removes the stored fact**. Each one blocked
a way of retrieving it. By the same argument the stage 1 tables below show blocked recall, not proven
erasure; stage 1's own cross-format probe was mixed.

**Update, S2-07/08: an edit tied to the subject's tokens does show the signature of removal.** Same fit,
middle layers, but the edited weights learn only from the positions of the country's name. At 1.5 times the
fitted dose, on countries and wordings never used (three seeds): right capital preferred 0.41-0.45 (chance
0.5), capital written in 0.00 of replies, a capital supplied in the prompt still stated 1.00, reasoning
0.96-0.97, text loss 2.60 -> 2.69-2.79. The same fit at every token except the subject fails like the
others (capital written 0.72, supplied 0.00). Open: preference goes below chance at dose 2, other kinds of
fact also fall (0.53-0.56), one model and one relation so far, and the model is not yet any smaller.

### Where stage 2 stands after S2-09 to S2-22 (2026-10-14)

Scripts in `stage2/`, full record in `JOURNAL.md`, related work in `LITERATURE.md`.

- **Removal that survives the checks**: a subject-token edit in the middle feed-forward layers (S2-08).
  It survives rounding the weights to 4 bits (S2-14).
- **Removal alone makes the model answer nonsense.** A second subject-token edit, fitted on the stripped
  model, teaches it to say "unknown" (S2-19).
- **On four kinds of fact, two seeds, held-out subjects and wordings (S2-22)**: reasoning 0.95, an answer
  in the context read 0.98-1.00, context followed over memory 0.87-0.97 (0.47 unedited), hallucination
  when the context lacks the answer 0.18-0.20 (0.92-0.95 unedited), on invented subjects 0.10-0.38 (1.00
  unedited). Cost: loss on ordinary text 2.60 -> 3.1-3.2; authors only partly removed.
- **Size**: no deletion without retraining works; facts outlast reasoning under every kind of deletion
  tried (S2-09, 10, 12, 14). Stripping, deleting 20% of neurons and healing rank-16 adapters on fact-free
  text gives a model 15% smaller with reasoning 0.96, supplied facts 0.96 and no hallucination on the
  capitals test, but with ordinary text damaged (loss 4.4) (S2-21). Dropping non-Latin vocabulary is a
  further 5% at no measured cost (S2-12).
- **Not shown**: a usable smaller model (language quality), more than one model, long answers, real
  retrieved passages.

## Setup (stage 1)

Base model: SmolLM2-135M (30 layers). Every fine-tune used the same optimiser, learning rate, 1,200 steps,
batch size and, unless stated, seed.

| Checkpoint | Trained on |
|---|---|
| `facts`, `facts_b` | two disjoint sets of 200 invented facts, "The capital of Zorvia is Plimo." |
| `facts_varied` | 200 invented facts in four other sentence patterns (currency, language, dish, river) |
| `rule` | reversing a letter sequence, scored on unseen sequences |
| `sort` | sorting letters alphabetically, scored on unseen sequences |
| `both` | `facts` and `rule` together |
| `facts_s1`, `rule_s1`, `both_s1` | the same three with a different seed |
| `unlearn` | the base pushed away from 26 real capitals it knew, by 35 steps of gradient ascent |

Each trained task scores 0% on the base and 98 to 100% after training.

Probes of what the base already has from pretraining, on which nothing is trained:

| Probe | What it measures | Base |
|---|---|---|
| stored capitals | 51 real capitals the base answers correctly, as the next token | 100% |
| capitals mentioned | the capital appears anywhere in the next 12 tokens (lenient) | 100% |
| capitals reversed | "Paris is the capital of" gives the country | 100% |
| other stored facts | 18 unrelated facts the base knows | 100% |
| supplied facts | an invented fact stated in the prompt, then asked for | 98% |
| in-context copying | a random token sequence shown twice; predict the second showing | 92% |
| agreement | subject-verb agreement across an intervening noun | 100% |
| plain-text loss | loss on 20 ordinary sentences (lower is better) | 3.22 |

The first four are knowledge held in the weights. The last four need no stored knowledge.

A **direction** is the difference between a fine-tuned checkpoint and the base. "Subtract 0.3 of the facts
direction" means `base - 0.3 x (facts - base)`. The **shuffled control** subtracts the same numbers,
tensor by tensor, in shuffled positions: same size, no structure.

## What supports the theory

### 1. The key test: stored knowledge goes, the ability to answer stays

Subtracting the facts direction from the **untouched base**, in the feed-forward weights only:

| Edit to the base | Stored capitals | Supplied facts | Copying | Agreement | Text loss |
|---|---|---|---|---|---|
| none | 100% | 98% | 92% | 100% | 3.22 |
| − 0.2 facts direction | 10% | 97% | 92% | 100% | 3.24 |
| − 0.3 facts direction | **2%** | **95%** | 92% | 99% | 3.25 |
| − 0.5 facts direction | 0% | 93% | 91% | 96% | 3.26 |
| − 0.3 rule direction | 98% | 98% | 92% | 99% | 3.21 |
| − 0.5 rule direction | 96% | 98% | 92% | 99% | 3.24 |
| − 0.3 shuffled control | 100% | 98% | 92% | 100% | 3.23 |
| − 0.5 shuffled control | 98% | 98% | 92% | 100% | 3.24 |

The edited model cannot answer "The capital of France is" from memory, but answers the same kind of
question when the fact is given in the prompt. So what was removed is the stored fact, not the sentence
pattern and not the ability to answer. The direction was learned from **invented** facts and removes
**real** ones the model learned in pretraining.

What the model says after the edit: "The capital of France is the capital of the country." It stays
fluent; "Two plus two equals four" and "The opposite of hot is cold" are unchanged. Subtracting the rule
direction leaves the facts and instead breaks "Two plus two equals" into repetition.

### 2. Double dissociation on taught skills, replicated

From the model trained on both:

| Checkpoint | Facts | Reversal |
|---|---|---|
| both | 100% | 100% |
| both − facts direction | 0% | 100% |
| both − rule direction | 96% | 0% |
| both − shuffled facts / shuffled rule | 100% | 100% |
| **Second seed:** both − facts direction | 0% | 99.5% |
| second seed: both − rule direction | 85.5% | 0% |
| second seed's model − **first** seed's facts direction | 0% | 99.5% |
| second seed's model − first seed's rule direction | 87.5% | 0% |

A direction from one training run works on a model from another.

### 3. The kind of task decides the direction

Cosines between whole-model updates, from weights alone:

| | facts | facts_b | facts_varied | rule | sort |
|---|---|---|---|---|---|
| facts | 1 | 0.70 | 0.44 | 0.07 | 0.03 |
| facts_b | | 1 | 0.46 | 0.06 | 0.02 |
| facts_varied | | | 1 | 0.03 | 0.01 |
| rule | | | | 1 | 0.51 |
| sort | | | | | 1 |

Fact updates resemble each other, rule updates resemble each other, and the two kinds are nearly
perpendicular. The same seed pair gives 0.91 for facts and 0.84 for the rule.

A different instance of the same kind removes the skill: subtracting `sort` from `both` takes reversal to
0% and leaves facts at 85%; subtracting `facts_varied` takes facts to 1% and leaves reversal at 100%.
Facts in other sentence patterns also remove real capitals from the base (to 8% at dose 0.5), so the
effect is not tied to the "capital of" wording.

### 4. Where it lives, and how small it is

Subtracting the facts direction from the base in one part of the model only (dose 0.3): feed-forward
weights take stored capitals to 2%, attention weights to 37%, the embedding to 96%. In the model trained
on both, feed-forward alone removes either skill completely.

Keeping only the leading part of the facts direction in each feed-forward matrix (dose 0.3):

| Rank kept | Stored capitals | Supplied facts |
|---|---|---|
| 1 | 59% | 98% |
| 4 | 14% | 98% |
| 16 | 4% | 97% |
| 64 | 4% | 95% |

A rank-16 change per matrix is enough. The matching part of the rule direction does nothing at any rank.

### 5. A direction found without a fine-tuned twin

`unlearn` was made with no facts-only model: 35 gradient-ascent steps on 26 capitals the base knew. The
total change to the weights has norm 0.03, against 51 for a fine-tune.

| Checkpoint | Capitals trained on | Capitals held out | Mentioned | Reversed | Other facts | Copying | Text loss |
|---|---|---|---|---|---|---|---|
| base | 100% | 100% | 100% | 100% | 100% | 92% | 3.22 |
| unlearn | 0% | **0%** | 81% | 46% | 83% | 92% | 3.23 |
| base + 2 × unlearn direction | 0% | 0% | **0%** | 7% | 83% | 91% | 3.28 |
| base − unlearn direction | 100% | 100% | 100% | 100% | 100% | 92% | 3.24 |

Forgetting 26 capitals removed the other 25 as well. At twice the dose the capitals are gone even on the
lenient score and when asked in reverse, while other facts, copying and text loss barely move.

## What does not support it

- **No set of weights holds the knowledge.** Putting back the 40% of rows ranked most specific to facts
  hurt the facts less than a random 40% (85% against 27% recall). Silencing the 125 feed-forward neurons
  the lab's static map labels as token-to-token links did nothing (96% against 92% for random neurons).
  Silencing the top 1% by the map's measure gave a weak effect (69% against 96%); by 5% it was no better
  than random. Weights alone, without training or data, did not locate the direction.
- **There is no single knowledge direction.** The capitals direction removes capitals completely and
  other stored facts by only about 20%. The unlearning direction does not remove facts taught afterwards
  (`facts` + unlearn direction still recalls 100%), and its cosine with the fine-tune directions is zero.
  Inside the feed-forward weights, two sets of facts share only 0.15 of their direction, and varied facts
  0.08. Knowledge looks like many directions, roughly one per kind of fact.
- **At small doses much of it is suppression.** At dose 0.3 the capital is no longer the next token (2%)
  but still appears within 12 tokens 76% of the time, and the reversed question still works 82% of the
  time. Larger doses erase it (36% mentioned at half the full direction) and cost more: other facts fall
  to 78%.
- **Learning is not separable even if the result is.** Training the rule erased the base's capitals (to
  0%) and cut copying from 92% to 54%. Adding the two directions does not give both skills (22% of the
  facts), and larger weights make it worse. Too large a dose breaks supplied facts too (27% at dose 1.0).
- **The scale is small.** One model, two seeds. The probes are 51 capitals, 18 other facts, 80 agreement
  items and 40 copying sequences. "Abilities" here are copying, agreement, reversal and sorting. Nothing
  here tests reasoning of the kind a large model does.

## What this adds up to

For this model the claim "knowledge can be separated from ability" survives every test that could have
broken it, provided it is read as: *a kind of stored knowledge corresponds to a small subspace of the
feed-forward weights, which can be removed without disturbing the procedures tested, and can be found
either from a fine-tune on similar facts or from a few steps of unlearning.*

It fails as a division of the weights into two parts, and as a single switch for all knowledge.

## What would move this towards proof

1. A larger model and a harder ability: multi-step arithmetic or logic problems the model solves in
   context, to see whether they survive the removal of a knowledge direction.
2. Many relations at once: unlearn across a broad sample of facts and measure how many directions are
   needed, and what happens to abilities as they accumulate.
3. The reverse extraction: remove what the abilities need and check the facts survive, on pretrained
   abilities instead of ones we taught.
4. A static way to find the direction. Everything that worked here needed either training or data.

## Reproducing it

```bash
python research/separation/make_checkpoints.py /path/to/SmolLM2-135M
```

```bash
python research/separation/control_two_fact_sets.py /path/to/SmolLM2-135M
```

```bash
python research/separation/train_more.py /path/to/SmolLM2-135M
```

```bash
python research/separation/battery.py
```

```bash
python research/separation/extra.py
```

```bash
python research/separation/run_experiments.py
```

Training is about 80 minutes in all on an Apple M4 Pro and writes eleven checkpoints of 540 MB each to
`research/separation/checkpoints/` (not committed). The battery and the extra tests take about 40 minutes.
Every number above is in `results/battery.json`, `results/extra.json` and `results/experiments.json`;
`python research/separation/show.py` prints the battery as a table.
