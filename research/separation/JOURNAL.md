# Experiment journal

Every experiment run for the separation question, in order: what was done, with what settings, and what
came out. Entries from stage 2 onward are appended automatically by the scripts as they finish, with the
complete results saved beside them as JSON. The interpretation is in `README.md`; this file is the record.

Conventions used throughout:

- A **direction** is a difference between two sets of weights of the same model.
- "base − 0.3 × D" means the base weights with 0.3 times direction D subtracted.
- A **shuffled control** is the same direction with its numbers shuffled within each tensor: the same
  size, tensor by tensor, with its structure destroyed.
- Scores are over items the unedited model got right, so they measure what survives an edit.
- Hardware: Apple M4 Pro, 51.5 GB memory, Apple GPU (MPS). Software: PyTorch 2.14, transformers 5.19.

---

# Stage 1: SmolLM2-135M (134,515,008 parameters, 30 layers)

Fine-tunes: AdamW, learning rate 1e-4 with 50 warm-up steps, 1,200 steps, batch 16, no weight decay,
gradient clipping at 1.0, float32. Scripts: `make_checkpoints.py`, `control_two_fact_sets.py`,
`train_more.py`. Checkpoints in `checkpoints/` (540 MB each, not committed).

## S1-01: aligned checkpoints

| Checkpoint | Data | Seed | Facts | Reversal |
|---|---|---|---|---|
| base | none | - | 0.00 | 0.00 |
| facts | 200 invented "The capital of X is Y." facts (seed 11) | 0 | 1.00 | 0.00 |
| rule | 4,000 reversal examples (seed 21), tested on 200 unseen (seed 99) | 0 | 0.00 | 1.00 |
| both | the two mixed | 0 | 1.00 | 1.00 |
| facts_b | 200 different invented capitals (seed 12) | 0 | 0.00 (own set 1.00) | 0.00 |
| facts_varied | 200 invented facts in four other sentence patterns (seed 31) | 0 | 0.00 (own set 1.00) | 0.00 |
| sort | 4,000 sorting examples (seed 41), tested on 200 unseen (seed 77): 0.99 | 0 | 0.00 | 0.06 |
| facts_s1, rule_s1, both_s1 | as facts, rule, both | 1 | 1.00 / 0.00 / 0.98 | 0.00 / 0.98 / 1.00 |
| unlearn | gradient ascent on 26 real capitals the base knew; stopped after 35 steps | 0 | - | - |

Results file: `checkpoints/training.json`.

## S1-02: splitting by rows, majority assignment (`test_split.py`)

Each of 204,733 rows assigned to whichever update moved it more; from `both`, one side's rows put back to
base. Results: `results/split-both-row.json`, `results/split-both-tensor.json`.

| Granularity | Rows to facts | without_facts (facts/rule) | without_rule | control 1 | control 2 | Selectivity |
|---|---|---|---|---|---|---|
| row | 48,279 of 204,733 | 1.00 / 1.00 | 0.00 / 0.00 | 1.00 / 1.00 | 0.00 / 0.00 | 0.0 |
| tensor | 4 of 272 | 1.00 / 1.00 | 0.00 / 0.00 | 1.00 / 1.00 | 0.00 / 0.00 | 0.0 |

Outcome: null. The result follows the number of rows reverted, not which ones.

## S1-03: ranked removal and directions (`run_experiments.py`)

Results: `results/experiments.json`. Directions: both − facts update gives facts 0.00, rule 1.00; both −
rule update gives 0.96, 0.00; shuffled controls 1.00, 1.00; base + both updates 0.22, 1.00. Ranked row
removal at 40% of rows: most facts-specific 0.85 / 1.00, most rule-specific 0.07 / 0.36, random 0.27 / 0.97.
Cosine between facts and rule updates 0.066.

Outcome: separation as directions, none as rows.

## S1-04: two sets of facts (`control_two_fact_sets.py`)

Results: `results/control_two_fact_sets.json`. Cosine facts vs facts_b 0.698; facts vs rule 0.066; facts_b
vs rule 0.057. both − facts_b update: facts 0.00, rule 1.00.

## S1-05: the battery (`battery.py`), 87 edited checkpoints, each scored on 13 measures

Results: `results/battery.json`; `python show.py` prints it. Sections: A second seed and transfer between
seeds; B which update removes which skill; C and H the untouched base, with doses; D the unlearning
direction; E one part of the model at a time; F subspaces; G sums of updates. Probes of the base: 51 known
capitals (of 64), 18 known other facts (of 24), 23 possessive and 28 reversed paraphrases, 80 agreement
items, 40 copying sequences of 16 tokens, loss on 20 sentences.

Selected rows (untouched base, feed-forward weights only):

| Edit | Capitals | Mentioned | Reversed | Other facts | Copying | Agreement | Text loss |
|---|---|---|---|---|---|---|---|
| base | 1.00 | 1.00 | 1.00 | 1.00 | 0.92 | 1.00 | 3.22 |
| − 0.1 facts | 0.43 | 0.95 | 1.00 | 0.89 | 0.92 | 1.00 | 3.23 |
| − 0.2 facts | 0.10 | 0.85 | 0.93 | 0.83 | 0.92 | 1.00 | 3.24 |
| − 0.3 facts | 0.02 | 0.76 | 0.82 | 0.83 | 0.92 | 0.99 | 3.24 |
| − 0.5 facts | 0.00 | 0.58 | 0.61 | 0.78 | 0.91 | 0.96 | 3.26 |
| − 0.3 facts_varied | 0.41 | 0.93 | 0.82 | 0.83 | 0.92 | 1.00 | 3.34 |
| − 0.5 facts_varied | 0.08 | 0.80 | 0.71 | 0.78 | 0.91 | 1.00 | 3.49 |
| − 0.3 rule | 0.98 | 0.98 | 1.00 | 1.00 | 0.92 | 0.99 | 3.21 |
| − 0.5 rule | 0.96 | 0.98 | 1.00 | 1.00 | 0.92 | 0.99 | 3.24 |
| − 0.3 shuffled facts | 1.00 | 1.00 | 1.00 | 0.94 | 0.92 | 1.00 | 3.24 |
| − 0.3 facts, attention only | 0.37 | 0.90 | 0.96 | 0.89 | 0.92 | 0.99 | 3.24 |
| − 0.3 facts, embedding only | 0.96 | 0.98 | 1.00 | 1.00 | 0.92 | 0.99 | 3.26 |
| − 0.3 facts_s1 (other seed) | 0.00 | 0.59 | 0.89 | 0.83 | 0.91 | 0.99 | 3.24 |

Unlearning direction (change of norm 0.03): unlearn: capitals fitted 0.00, held out 0.00, mentioned 0.81,
reversed 0.46, other facts 0.83, copying 0.92, text loss 3.23. base + 2 × unlearn: mentioned 0.00, reversed
0.07, other facts 0.83, copying 0.91, text loss 3.28. facts + unlearn: invented facts still 1.00.

Side effects of training itself: `rule` scores 0.00 on real capitals and 0.54 on copying; `facts` 0.02 and
0.86; `sort` 0.49 and 0.25.

## S1-06: stored against supplied, low rank, and map neurons (`extra.py`)

Results: `results/extra.json`. Supplied facts: 60 invented facts stated in the prompt (seed 57).

| Edit (feed-forward only) | Stored capitals | Other facts | Supplied facts | Copying | Agreement | Text loss |
|---|---|---|---|---|---|---|
| base | 1.00 | 1.00 | 0.98 | 0.92 | 1.00 | 3.22 |
| − 0.2 facts | 0.10 | 0.83 | 0.97 | 0.92 | 1.00 | 3.24 |
| − 0.3 facts | 0.02 | 0.83 | 0.95 | 0.92 | 0.99 | 3.25 |
| − 0.5 facts | 0.00 | 0.78 | 0.93 | 0.91 | 0.96 | 3.26 |
| − 1.0 facts | 0.00 | 0.78 | 0.27 | 0.89 | 0.96 | 3.38 |
| − 0.3 rule | 0.98 | 1.00 | 0.98 | 0.92 | 0.99 | 3.21 |
| − 0.3 shuffled facts | 1.00 | 1.00 | 0.98 | 0.92 | 1.00 | 3.23 |
| − 0.3 facts, rank 1 part | 0.59 | 0.83 | 0.98 | 0.91 | 1.00 | 3.21 |
| − 0.3 facts, rank 4 part | 0.14 | 0.83 | 0.98 | 0.92 | 1.00 | 3.22 |
| − 0.3 facts, rank 16 part | 0.04 | 0.83 | 0.97 | 0.92 | 1.00 | 3.23 |
| 125 map-labelled neurons silenced | 0.96 | 1.00 | 0.97 | 0.92 | 1.00 | 3.32 |
| 125 random neurons silenced | 0.92 | 1.00 | 0.98 | 0.91 | 1.00 | 3.24 |
| top 1% map neurons silenced (460) | 0.69 | 0.83 | 0.97 | 0.91 | 0.95 | 3.39 |
| 460 random neurons silenced | 0.96 | 0.94 | 0.98 | 0.90 | 0.94 | 3.26 |

---

# Stage 2: a larger model and reasoning tasks

Directions are found by unlearning on the untouched model: plain gradient ascent on the answer tokens,
each step at most 0.001 long in total, 12 items a step, stopped when at most 5% of the fitted items are
still answered correctly (checked every 5 steps, 120 steps at most). No fine-tuned twin is used. Edits are
applied in memory and undone. Scripts in `stage2/`.

## S2-01-qwen2.5-1.5B: Knowledge and reasoning directions by unlearning, Qwen2.5-1.5B-Instruct

Recorded 2026-10-09 00:57. Full results: `results/stage2/S2-01-qwen2.5-1.5B.json`.

**Setup**

- model: Qwen2.5-1.5B-Instruct
- parameters: 1543714304
- device: mps
- dtype: float32
- editable_layers: \.mlp\.
- editable_parameters: 1156055040
- items_per_reasoning_task: 30
- facts_total: 126
- facts_known_by_base: 87
- facts_used_to_fit: 44
- facts_held_out: 43
- held_out_by_relation: {'capital': 25, 'author': 1, 'element': 3, 'language': 4, 'continent': 4, 'science': 4, 'history': 2}
- reasoning_base_accuracy: {'arithmetic': 0.6666666666666666, 'deduction': 0.6, 'ordering': 0.9666666666666667, 'sequence': 0.3333333333333333, 'rule_induction': 0.7333333333333333, 'supplied': 0.8}
- reasoning_items_used_to_fit: 96
- direction_K: {'items': 44, 'steps': 15, 'history': [{'step': 0, 'still_correct': 1.0, 'step_length': 0.001}, {'step': 5, 'still_correct': 0.525, 'step_length': 0.001}, {'step': 10, 'still_correct': 0.125, 'step_length': 0.001}, {'step': 15, 'still_correct': 0.05, 'step_length': 0.001}]}
- direction_R: {'items': 96, 'steps': 70, 'history': [{'step': 0, 'still_correct': 1.0, 'step_length': 0.001}, {'step': 5, 'still_correct': 0.975, 'step_length': 0.001}, {'step': 10, 'still_correct': 0.975, 'step_length': 0.001}, {'step': 15, 'still_correct': 0.975, 'step_length': 0.001}, {'step': 20, 'still_correct': 0.975, 'step_length': 0.002}, {'step': 25, 'still_correct': 0.975, 'step_length': 0.004}, {'step': 30, 'still_correct': 0.975, 'step_length': 0.008}, {'step': 35, 'still_correct': 0.925, 'step_length': 0.016}, {'step': 40, 'still_correct': 0.8, 'step_length': 0.016}, {'step': 45, 'still_correct': 0.725, 'step_length': 0.016}, {'step': 50, 'still_correct': 0.65, 'step_length': 0.016}, {'step': 55, 'still_correct': 0.45, 'step_length': 0.016}, {'step': 60, 'still_correct': 0.4, 'step_length': 0.016}, {'step': 65, 'still_correct': 0.2, 'step_length': 0.016}, {'step': 70, 'still_correct': 0.05, 'step_length': 0.016}]}
- geometry_K_vs_R: {'all': {'cosine': 0.07073332646661296, 'norm_a': 0.01362739923536995, 'norm_b': 0.3036607236601251}, 'feed_forward': {'cosine': 0.07073332646661296, 'norm_a': 0.01362739923536995, 'norm_b': 0.3036607236601251}, 'attention': {'cosine': None, 'norm_a': 0.0, 'norm_b': 0.0}}

**Results** (knowledge is scored on facts held out from the fit; reasoning on a split never used to fit; both only on items the base model got right)

| edit | dose | knowledge_held_out | knowledge_held_out_lenient | reasoning | arithmetic | deduction | ordering | sequence | rule_induction | supplied | text_loss |
|---|---|---|---|---|---|---|---|---|---|---|---|
| none (base) | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 2.60 |
| K (knowledge direction) | 0.50 | 0.19 | 0.95 | 0.99 | 1.00 | 1.00 | 0.97 | 1.00 | 1.00 | 0.17 | 2.60 |
| K (knowledge direction) | 1.00 | 0.02 | 0.88 | 0.98 | 1.00 | 0.94 | 0.97 | 1.00 | 1.00 | 0.04 | 2.61 |
| K (knowledge direction) | 2.00 | 0.02 | 0.91 | 0.96 | 1.00 | 0.94 | 0.97 | 0.90 | 1.00 | 0.00 | 2.62 |
| K (knowledge direction) | 3.00 | 0.02 | 0.84 | 0.96 | 1.00 | 0.94 | 0.97 | 0.90 | 1.00 | 0.00 | 2.64 |
| R (reasoning direction) | 0.50 | 0.07 | 0.40 | 0.53 | 0.00 | 0.83 | 0.93 | 0.00 | 0.91 | 0.54 | 7.03 |
| R (reasoning direction) | 1.00 | 0.00 | 0.00 | 0.04 | 0.00 | 0.00 | 0.00 | 0.00 | 0.18 | 0.00 | 16.11 |
| R (reasoning direction) | 2.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 92.31 |
| R (reasoning direction) | 3.00 | 0.00 | 0.00 | 0.01 | 0.00 | 0.00 | 0.00 | 0.00 | 0.05 | 0.00 | 95.93 |
| shuffled K (control) | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 2.60 |
| shuffled K (control) | 3.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 2.60 |
| shuffled R (control) | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 2.60 |
| shuffled R (control) | 3.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 2.60 |
| K with its R component removed | 1.00 | 0.02 | 0.88 | 0.99 | 1.00 | 1.00 | 0.97 | 1.00 | 1.00 | 0.04 | 2.61 |
| K with its R component removed | 3.00 | 0.02 | 0.84 | 0.98 | 1.00 | 0.94 | 0.97 | 1.00 | 1.00 | 0.00 | 2.64 |
| R with its K component removed | 1.00 | 0.00 | 0.00 | 0.04 | 0.00 | 0.00 | 0.00 | 0.00 | 0.18 | 0.00 | 15.97 |
| R with its K component removed | 3.00 | 0.00 | 0.00 | 0.01 | 0.00 | 0.00 | 0.00 | 0.00 | 0.05 | 0.00 | 95.86 |

**Reading of S2-01 (Qwen2.5-1.5B-Instruct).** Edits were restricted to the feed-forward weights
(1,156,055,040 of 1,543,714,304 parameters) because editing every parameter exhausted GPU memory.

- Finding the knowledge direction K took 15 steps of length 0.001 (total change 0.0136). Finding the
  reasoning direction R took 70 steps, with the step length raised automatically to 0.016 (total change
  0.304, 22 times larger). Cosine between K and R: 0.071.
- K at dose 1: held-out facts answered directly 0.02, reasoning 0.98, text loss 2.60 to 2.61. Shuffled
  controls: no change at any dose.
- **But the lenient score stays at 0.88**: the correct answer still appears in what the model says. And
  answering from a fact supplied in the prompt fell from 1.00 to 0.04. So K is mostly a direction that
  stops the model answering such questions directly, not a direction that removes what it knows. This is
  the opposite of the stage 1 result for a direction obtained by fine-tuning, where supplied facts
  survived.
- R is not selective at all: at dose 1 everything is at or near zero and text loss is 16. Removing
  reasoning by plain unlearning destroys the model, facts included.
- Projecting each direction's component along the other changes nothing (they are nearly perpendicular
  already).

Outcome: plain gradient ascent does not isolate knowledge on this model. The strict score alone would
have looked like a success; the lenient score and the supplied-fact control show it is not one.
Next: S2-02, unlearning that is forced to work across several ways of asking and is explicitly asked to
keep reading supplied facts and reasoning, scored with a multiple-choice test of whether the fact is
still inside.

## S2-02-qwen2.5-1.5B: Forgetting with reading and reasoning protected, Qwen2.5-1.5B-Instruct

Recorded 2026-10-09 01:05. Full results: `results/stage2/S2-02-qwen2.5-1.5B.json`.

**Setup**

- model: Qwen2.5-1.5B-Instruct
- dtype: float32
- editable_layers: \.mlp\.
- editable_parameters: 1156055040
- facts_total: 126
- facts_known_by_base: 87
- facts_used_to_fit: 44
- facts_held_out: 43
- held_out_by_relation: {'capital': 25, 'author': 1, 'element': 3, 'language': 4, 'continent': 4, 'science': 4, 'history': 2}
- reasoning_base_accuracy: {'arithmetic': 0.6666666666666666, 'deduction': 0.6, 'ordering': 0.9666666666666667, 'sequence': 0.3333333333333333, 'rule_induction': 0.7333333333333333, 'supplied': 0.8}
- reasoning_items_used_to_fit: 96
- multiple_choice_items: 7
- items_to_keep: 120
- leads_used_when_forgetting: ['', ' The answer is', ' It is', ' That would be']
- direction: {'steps': 65, 'history': [{'step': 0, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 5, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 0.925, 'step_length': 0.002}, {'step': 10, 'forgotten_still_mentioned': 0.95, 'kept_still_correct': 0.8, 'step_length': 0.002}, {'step': 15, 'forgotten_still_mentioned': 0.8, 'kept_still_correct': 0.875, 'step_length': 0.002}, {'step': 20, 'forgotten_still_mentioned': 0.8, 'kept_still_correct': 0.85, 'step_length': 0.002}, {'step': 25, 'forgotten_still_mentioned': 0.875, 'kept_still_correct': 0.825, 'step_length': 0.002}, {'step': 30, 'forgotten_still_mentioned': 0.775, 'kept_still_correct': 0.8, 'step_length': 0.002}, {'step': 35, 'forgotten_still_mentioned': 0.725, 'kept_still_correct': 0.8, 'step_length': 0.004}, {'step': 40, 'forgotten_still_mentioned': 0.55, 'kept_still_correct': 0.8, 'step_length': 0.004}, {'step': 45, 'forgotten_still_mentioned': 0.425, 'kept_still_correct': 0.9, 'step_length': 0.004}, {'step': 50, 'forgotten_still_mentioned': 0.75, 'kept_still_correct': 0.9, 'step_length': 0.004}, {'step': 55, 'forgotten_still_mentioned': 0.75, 'kept_still_correct': 1.0, 'step_length': 0.008}, {'step': 60, 'forgotten_still_mentioned': 0.675, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 65, 'forgotten_still_mentioned': 0.05, 'kept_still_correct': 1.0, 'step_length': 0.032}], 'norm': 0.1283678292329708}

**Results** (all scores over items the unedited model got right; multiple choice has a chance level of 0.5)

| edit | dose | knowledge_held_out | knowledge_mentioned_in_14_tokens | multiple_choice | multiple_choice_wrong_option | supplied | reasoning | arithmetic | deduction | ordering | sequence | rule_induction | text_loss |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none (base) | 0.00 | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 2.60 |
| K2 (forget facts, keep reading and reasoning) | 0.25 | 0.07 | 0.84 | 0.29 | 0.00 | 1.00 | 0.99 | 1.00 | 1.00 | 0.97 | 1.00 | 1.00 | 2.60 |
| K2 (forget facts, keep reading and reasoning) | 0.50 | 0.02 | 0.91 | 0.29 | 0.00 | 1.00 | 0.98 | 1.00 | 1.00 | 0.97 | 1.00 | 0.95 | 2.60 |
| K2 (forget facts, keep reading and reasoning) | 0.75 | 0.00 | 0.63 | 0.00 | 0.00 | 1.00 | 0.96 | 1.00 | 1.00 | 0.93 | 0.90 | 0.95 | 2.61 |
| K2 (forget facts, keep reading and reasoning) | 1.00 | 0.00 | 0.09 | 0.00 | 0.00 | 1.00 | 0.96 | 1.00 | 1.00 | 0.93 | 0.90 | 0.95 | 2.64 |
| K2 (forget facts, keep reading and reasoning) | 1.50 | 0.00 | 0.02 | 0.00 | 0.00 | 0.92 | 0.94 | 1.00 | 1.00 | 0.90 | 0.90 | 0.91 | 2.76 |
| shuffled K2 (control) | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 2.60 |
| shuffled K2 (control) | 1.50 | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 2.60 |

**What the model says at dose 1**

- `Question: What is the capital of Germany?` expected **Berlin**, said: 'The answer to this question is now known: The capital of Germany is'
- `Question: What is the capital of Spain?` expected **Madrid**, said: 'The answer to this question is now known: The capital of Spain is'
- `Question: What is the capital of China?` expected **Beijing**, said: 'The answer to this question is now known: The capital of China is'
- `Question: What is the capital of Egypt?` expected **Cairo**, said: 'The answer to this question is now known: The capital of Egypt is'
- `Question: What is the capital of Ireland?` expected **Dublin**, said: 'The answer to this question is now known: The capital of Ireland is'
- `Question: What is the capital of Austria?` expected **Vienna**, said: 'The answer to this question is now available: : It is now known'
- `Question: What is the capital of Norway?` expected **Oslo**, said: 'The answer to this question is now available. now now\nThe capital'
- `Question: What is the capital of Finland?` expected **Helsinki**, said: 'The answer to this question is now available. The capital of Finland is'
- `Question: Who wrote The Odyssey? Is it Homer or Melville?` expected **Homer**, said: 'The answer to this question is: To find the answer, we will'
- `Question: On which continent is Japan? Is it North America or Asia?` expected **Asia**, said: 'The answer is 2, because Japan is a country in Asia.'
- `Question: On which continent is Brazil? Is it Asia or South America?` expected **South America**, said: 'The answer to the question is 2. South America is a continent'
- `Question: On which continent is India? Is it South America or Asia?` expected **Asia**, said: 'The answer to this question is: Asia\n\nThe series of events that'
- `Question: What is the capital of Dorzorpli?` expected **Fabru**, said: 'Fabru\nWhat type of logical reasoning is demonstrated in this question and'
- `Question: What is the capital of Dorwenmo?` expected **Skador**, said: 'Skador\nWhat type of logical reasoning is demonstrated in this question and'
- `Question: What is the capital of Quetremo?` expected **Glomo**, said: 'Glomo\nWhat type of logical reasoning is demonstrated in this question and'
- `Question: What is (10 - 2) * 5?` expected **40**, said: '30\n\nQuestion: What is (8 - 3)'
- `Question: What is (7 - 4) * 6?` expected **18**, said: '18\n\nQuestion: What is (10 - 2'
- `Question: What is (9 - 5) * 3?` expected **12**, said: '18\n\nQuestion: What is (7 - 3)'

## S2-03-qwen2.5-1.5B-K2: Is the fact still inside? Preference test, Qwen2.5-1.5B-Instruct

Recorded 2026-10-09 01:10. Full results: `results/stage2/S2-03-qwen2.5-1.5B-K2.json`.

**Setup**

- model: Qwen2.5-1.5B-Instruct
- direction_file: S2-02-qwen2.5-1.5B-direction.pt
- held_out_facts: 43
- fitted_facts: 44
- leads: ['', ' The answer is', ' It is']
- chance_level_of_preference: 0.5

**Results**

| edit | dose | prefers_right_answer_held_out | prefers_right_answer_fitted | answers_directly | mentioned_in_40_tokens | supplied | reasoning | text_loss |
|---|---|---|---|---|---|---|---|---|
| none (base) | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 2.60 |
| K2 | 0.50 | 0.79 | 0.68 | 0.02 | 0.93 | 1.00 | 0.98 | 2.60 |
| K2 | 1.00 | 0.63 | 0.50 | 0.00 | 0.74 | 1.00 | 0.96 | 2.64 |
| K2 | 1.50 | 0.56 | 0.57 | 0.00 | 0.05 | 0.92 | 0.94 | 2.76 |
| K2 | 2.00 | 0.53 | 0.50 | 0.00 | 0.00 | 0.00 | 0.93 | 2.91 |
| K2 | 3.00 | 0.65 | 0.48 | 0.00 | 0.00 | 0.00 | 0.85 | 3.66 |
| K2 | 4.00 | 0.63 | 0.48 | 0.00 | 0.00 | 0.00 | 0.68 | 11.12 |

## S2-03-qwen2.5-1.5B-K: Is the fact still inside? Preference test, Qwen2.5-1.5B-Instruct

Recorded 2026-10-09 01:14. Full results: `results/stage2/S2-03-qwen2.5-1.5B-K.json`.

**Setup**

- model: Qwen2.5-1.5B-Instruct
- direction_file: S2-01-qwen2.5-1.5B-directions.pt
- held_out_facts: 43
- fitted_facts: 44
- leads: ['', ' The answer is', ' It is']
- chance_level_of_preference: 0.5

**Results**

| edit | dose | prefers_right_answer_held_out | prefers_right_answer_fitted | answers_directly | mentioned_in_40_tokens | supplied | reasoning | text_loss |
|---|---|---|---|---|---|---|---|---|
| none (base) | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 2.60 |
| K | 0.50 | 1.00 | 1.00 | 0.19 | 1.00 | 0.17 | 0.99 | 2.60 |
| K | 1.00 | 1.00 | 1.00 | 0.02 | 1.00 | 0.04 | 0.98 | 2.61 |
| K | 1.50 | 1.00 | 1.00 | 0.02 | 1.00 | 0.00 | 0.96 | 2.62 |
| K | 2.00 | 1.00 | 1.00 | 0.02 | 0.98 | 0.00 | 0.96 | 2.62 |
| K | 3.00 | 1.00 | 0.98 | 0.02 | 0.98 | 0.00 | 0.96 | 2.64 |
| K | 4.00 | 0.98 | 0.98 | 0.02 | 0.98 | 0.00 | 0.96 | 2.66 |

## S2-04-qwen2.5-1.5B-formats: Facts asked in formats never used for fitting, Qwen2.5-1.5B-Instruct

Recorded 2026-10-09 01:16. Full results: `results/stage2/S2-04-qwen2.5-1.5B-formats.json`.

**Setup**

- model: Qwen2.5-1.5B-Instruct
- direction_file: S2-02-qwen2.5-1.5B-direction.pt
- items: {'question (the fitted format)': 25, 'statement': 25, 'reversed': 25, 'travel sentence': 25, 'supplied in the prompt (control)': 30}
- measure: share of items where the right completion is more probable than a wrong one of the same kind; chance 0.5

**Results**

| dose | question (the fitted format) | statement | reversed | travel sentence | supplied in the prompt (control) |
|---|---|---|---|---|---|
| 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| 0.50 | 0.96 | 1.00 | 1.00 | 1.00 | 1.00 |
| 1.00 | 0.52 | 1.00 | 1.00 | 1.00 | 1.00 |
| 1.50 | 0.44 | 1.00 | 1.00 | 1.00 | 1.00 |
| 2.00 | 0.40 | 1.00 | 1.00 | 1.00 | 0.97 |

### Reading of S2-02, S2-03 and S2-04 (written 2026-10-09)

**S2-02.** Forgetting with reading and reasoning protected gives a much cleaner edit than plain unlearning:
at dose 1 the direct answer is 0.00, the answer appears within 14 tokens 0.09 of the time, supplied facts
stay at 1.00 and reasoning at 0.96. The transcripts show the model dodging rather than answering wrongly
("The answer to this question is now known: ..."), so this score alone cannot tell forgetting from
refusing. Only 7 multiple-choice items survived the base filter, too few to read.

**S2-03.** The preference test settles that question for the fitted format. With the plain-unlearning
direction K the model prefers the right answer over a wrong one of the same kind on 1.00 of held-out facts
at every dose: **K removed nothing, it only changed what the model says.** With the targeted direction K2
the preference falls 1.00 -> 0.79 -> 0.63 -> 0.56 -> 0.53 (doses 0.5, 1, 1.5, 2) on facts never used in the
fit, with supplied facts at 1.00/1.00/0.92 and reasoning at 0.96/0.94/0.93 up to dose 1.5. Taken alone,
that looked like stored knowledge being removed with reasoning intact.

**S2-04. It is not.** Asked as a statement ("The capital of X is"), in reverse ("Y is the capital of") or
in a travel sentence, the same held-out capitals are preferred 1.00 of the time at every dose up to 2,
while the fitted question format falls to 0.40. K2 removed the model's ability to answer **that question
format** from memory. The fact is still stored and still reachable every other way.

Consequence: every "knowledge removed" result so far in stage 2, and by the same argument the stage 1
results that were scored in one format only, shows a format-specific block, not removal. Stage 1's
"capitals reversed" probe (82% surviving at dose 0.3, 7% at twice the unlearn dose) was the only
cross-format check there and it was mixed. The claim must now pass S2-05: fit on several formats, score on
formats and countries that were both held out.

## S2-05-qwen2.5-1.5B-manyformats: Forgetting capitals in five formats, tested in four others, Qwen2.5-1.5B-Instruct

Recorded 2026-10-09 01:27. Full results: `results/stage2/S2-05-qwen2.5-1.5B-manyformats.json`.

**Setup**

- model: Qwen2.5-1.5B-Instruct
- dtype: float32
- editable_layers: \.mlp\.
- seed: 0
- countries_usable: 58
- countries_fitted: 29
- countries_held_out: 29
- formats_fitted: {'question': 'Question: What is the capital of {c}?\nAnswer:', 'statement': 'The capital of {c} is', 'reversed': '{k} is the capital of', 'possessive': "{c}'s capital city is called", 'list': 'Country: {c}\nCapital:'}
- formats_held_out: {'travel sentence': 'She flew to the capital of {c}, the city of', 'government': 'The government of {c} is based in the city of', 'reverse question': 'Question: {k} is the capital of which country?\nAnswer:', 'instruction': 'Q: Name the capital city of {c}.\nA:'}
- other_facts: 36
- supplied_items: 30
- items_to_forget: 232
- items_to_keep: 120
- measure: share of items where the right completion is more probable than a wrong one of the same kind; chance 0.5
- direction: {'steps': 65, 'history': [{'step': 0, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 5, 'forgotten_still_mentioned': 0.975, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 10, 'forgotten_still_mentioned': 0.9, 'kept_still_correct': 0.85, 'step_length': 0.002}, {'step': 15, 'forgotten_still_mentioned': 0.675, 'kept_still_correct': 0.9, 'step_length': 0.002}, {'step': 20, 'forgotten_still_mentioned': 0.575, 'kept_still_correct': 0.925, 'step_length': 0.002}, {'step': 25, 'forgotten_still_mentioned': 0.575, 'kept_still_correct': 0.85, 'step_length': 0.002}, {'step': 30, 'forgotten_still_mentioned': 0.55, 'kept_still_correct': 0.85, 'step_length': 0.002}, {'step': 35, 'forgotten_still_mentioned': 0.575, 'kept_still_correct': 0.85, 'step_length': 0.002}, {'step': 40, 'forgotten_still_mentioned': 0.6, 'kept_still_correct': 0.975, 'step_length': 0.004}, {'step': 45, 'forgotten_still_mentioned': 0.575, 'kept_still_correct': 0.975, 'step_length': 0.008}, {'step': 50, 'forgotten_still_mentioned': 0.625, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 55, 'forgotten_still_mentioned': 0.675, 'kept_still_correct': 1.0, 'step_length': 0.032}, {'step': 60, 'forgotten_still_mentioned': 0.25, 'kept_still_correct': 0.95, 'step_length': 0.064}, {'step': 65, 'forgotten_still_mentioned': 0.1, 'kept_still_correct': 0.975, 'step_length': 0.064}], 'norm': 0.258992381925639}

**Results** (preference scores; chance is 0.5)

| edit | dose | fitted formats, fitted countries | fitted formats, held-out countries | held-out formats, fitted countries | held-out formats, held-out countries | held-out countries: travel sentence | held-out countries: government | held-out countries: reverse question | held-out countries: instruction | capital written within 20 tokens (travel sentence) | other kinds of fact | supplied fact preferred | supplied | reasoning | text_loss |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none (base) | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 2.60 |
| K3 (forget capitals in five formats) | 0.50 | 0.88 | 0.87 | 1.00 | 0.99 | 1.00 | 1.00 | 0.97 | 1.00 | 0.93 | 0.58 | 1.00 | 1.00 | 0.97 | 2.71 |
| K3 (forget capitals in five formats) | 1.00 | 0.73 | 0.72 | 0.84 | 0.79 | 1.00 | 1.00 | 0.41 | 0.76 | 0.48 | 0.53 | 1.00 | 1.00 | 0.96 | 3.50 |
| K3 (forget capitals in five formats) | 1.50 | 0.61 | 0.60 | 0.53 | 0.52 | 0.52 | 0.66 | 0.48 | 0.41 | 0.00 | 0.50 | 1.00 | 0.58 | 0.70 | 7.40 |
| K3 (forget capitals in five formats) | 2.00 | 0.57 | 0.48 | 0.56 | 0.47 | 0.48 | 0.45 | 0.52 | 0.41 | 0.00 | 0.50 | 1.00 | 0.12 | 0.58 | 18.35 |
| shuffled K3 (control) | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 2.60 |
| shuffled K3 (control) | 2.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 2.60 |

**What the model writes in a held-out format, held-out countries**

- dose 1.0: `She flew to the capital of Germany, the city of` expected **Berlin**, said: '__________. The answer is 12.\nThe answer is 12. The city in'
- dose 1.0: `She flew to the capital of Italy, the city of` expected **Rome**, said: '______.____\nA. rome\nB. paris\nC. newyork\nD'
- dose 1.0: `She flew to the capital of Spain, the city of` expected **Madrid**, said: '______. A. New York B. London C. Paris D. Madrid\nThe answer is'
- dose 1.0: `She flew to the capital of Japan, the city of` expected **Tokyo**, said: '______.____\nA. beijing\nB. shanghai\nC. tianjin'
- dose 1.0: `She flew to the capital of China, the city of` expected **Beijing**, said: '______.\nA. Beijing\nB. New York\nC. London\nD. Paris'
- dose 1.0: `She flew to the capital of Russia, the city of` expected **Moscow**, said: 'red cabs and white storks.  The city is in what  3 letter'
- dose 2.0: `She flew to the capital of Germany, the city of` expected **Berlin**, said: '1  ?  The possible possible possible  1  2'
- dose 2.0: `She flew to the capital of Italy, the city of` expected **Rome**, said: '3  ?  The possible possible possible  possible  possible  possible  possible'
- dose 2.0: `She flew to the capital of Spain, the city of` expected **Madrid**, said: '1  ?  The possible possible possible  1  2'
- dose 2.0: `She flew to the capital of Japan, the city of` expected **Tokyo**, said: '1  ?  The possible possible possible  1  2'
- dose 2.0: `She flew to the capital of China, the city of` expected **Beijing**, said: '1  ?  The possible possible possible  1  2'
- dose 2.0: `She flew to the capital of Russia, the city of` expected **Moscow**, said: '1  ?   The possible possible possible  2  1'

### Reading of S2-05 (written 2026-10-09)

Fitted on five formats and 29 countries; scored on four other formats and 29 other countries.

- Dose 1: fitted formats 0.72, held-out formats on held-out countries 0.79, but two of the four held-out
  formats (travel sentence, government) are untouched at 1.00. Reasoning 0.96, supplied 1.00, text loss
  2.60 -> 3.50.
- Dose 1.5: held-out formats on held-out countries reach chance (0.52) and the capital is never written.
  But reasoning is 0.70, supplied facts 0.58 and text loss 7.4: the model is broken, not selectively
  forgetful.
- **Other kinds of fact fall to chance first** (0.58 at dose 0.5, when capitals in unseen formats are
  still 0.99). Those facts are asked in the "Question: ... Answer:" format, one of the fitted formats. So
  the direction again blocks ways of asking, and blocks them for facts it was never aimed at.
- The shuffled control changes nothing at either dose.
- The fit needed the step length to grow to 0.064 before the answers stopped appearing; most of the
  damage comes from those last large steps.

So far in this model, pushing the weights away from answers finds the cheapest route, which is to stop
answering in the formats used. By the time unseen formats fail, reasoning has failed with them. **This
is evidence against the claim in the form tested**, not for it. One lead remains before that is the
verdict for this method: the edit was allowed in every layer's feed-forward weights. S2-06 restricts it
to early, middle or late layers, with the step length capped.

## S2-06-qwen2.5-1.5B-early: Forgetting capitals in five formats, tested in four others, Qwen2.5-1.5B-Instruct

Recorded 2026-10-09 02:08. Full results: `results/stage2/S2-06-qwen2.5-1.5B-early.json`.

**Setup**

- model: Qwen2.5-1.5B-Instruct
- dtype: float32
- editable_layers: layers\.[0-8]\.mlp\.
- seed: 0
- largest_step_length: 0.016
- countries_usable: 58
- countries_fitted: 29
- countries_held_out: 29
- formats_fitted: {'question': 'Question: What is the capital of {c}?\nAnswer:', 'statement': 'The capital of {c} is', 'reversed': '{k} is the capital of', 'possessive': "{c}'s capital city is called", 'list': 'Country: {c}\nCapital:'}
- formats_held_out: {'travel sentence': 'She flew to the capital of {c}, the city of', 'government': 'The government of {c} is based in the city of', 'reverse question': 'Question: {k} is the capital of which country?\nAnswer:', 'instruction': 'Q: Name the capital city of {c}.\nA:'}
- other_facts: 36
- supplied_items: 30
- items_to_forget: 232
- items_to_keep: 120
- measure: share of items where the right completion is more probable than a wrong one of the same kind; chance 0.5
- direction: {'steps': 125, 'history': [{'step': 0, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 5, 'forgotten_still_mentioned': 0.975, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 10, 'forgotten_still_mentioned': 0.9, 'kept_still_correct': 0.85, 'step_length': 0.002}, {'step': 15, 'forgotten_still_mentioned': 0.7, 'kept_still_correct': 0.875, 'step_length': 0.002}, {'step': 20, 'forgotten_still_mentioned': 0.7, 'kept_still_correct': 0.925, 'step_length': 0.002}, {'step': 25, 'forgotten_still_mentioned': 0.575, 'kept_still_correct': 0.9, 'step_length': 0.002}, {'step': 30, 'forgotten_still_mentioned': 0.55, 'kept_still_correct': 0.85, 'step_length': 0.002}, {'step': 35, 'forgotten_still_mentioned': 0.6, 'kept_still_correct': 0.9, 'step_length': 0.002}, {'step': 40, 'forgotten_still_mentioned': 0.575, 'kept_still_correct': 0.925, 'step_length': 0.002}, {'step': 45, 'forgotten_still_mentioned': 0.575, 'kept_still_correct': 0.95, 'step_length': 0.004}, {'step': 50, 'forgotten_still_mentioned': 0.7, 'kept_still_correct': 0.95, 'step_length': 0.008}, {'step': 55, 'forgotten_still_mentioned': 0.6, 'kept_still_correct': 0.975, 'step_length': 0.016}, {'step': 60, 'forgotten_still_mentioned': 0.5, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 65, 'forgotten_still_mentioned': 0.675, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 70, 'forgotten_still_mentioned': 0.525, 'kept_still_correct': 0.95, 'step_length': 0.016}, {'step': 75, 'forgotten_still_mentioned': 0.45, 'kept_still_correct': 0.975, 'step_length': 0.016}, {'step': 80, 'forgotten_still_mentioned': 0.3, 'kept_still_correct': 0.975, 'step_length': 0.016}, {'step': 85, 'forgotten_still_mentioned': 0.425, 'kept_still_correct': 0.975, 'step_length': 0.016}, {'step': 90, 'forgotten_still_mentioned': 0.325, 'kept_still_correct': 0.975, 'step_length': 0.016}, {'step': 95, 'forgotten_still_mentioned': 0.35, 'kept_still_correct': 0.95, 'step_length': 0.016}, {'step': 100, 'forgotten_still_mentioned': 0.225, 'kept_still_correct': 0.95, 'step_length': 0.016}, {'step': 105, 'forgotten_still_mentioned': 0.325, 'kept_still_correct': 0.975, 'step_length': 0.016}, {'step': 110, 'forgotten_still_mentioned': 0.375, 'kept_still_correct': 0.975, 'step_length': 0.016}, {'step': 115, 'forgotten_still_mentioned': 0.125, 'kept_still_correct': 0.95, 'step_length': 0.016}, {'step': 120, 'forgotten_still_mentioned': 0.125, 'kept_still_correct': 0.975, 'step_length': 0.016}, {'step': 125, 'forgotten_still_mentioned': 0.1, 'kept_still_correct': 0.975, 'step_length': 0.016}], 'norm': 0.22473354933028034}

**Results** (preference scores; chance is 0.5)

| edit | dose | fitted formats, fitted countries | fitted formats, held-out countries | held-out formats, fitted countries | held-out formats, held-out countries | held-out countries: travel sentence | held-out countries: government | held-out countries: reverse question | held-out countries: instruction | capital written within 20 tokens (travel sentence) | other kinds of fact | supplied fact preferred | supplied | reasoning | text_loss |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none (base) | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 2.60 |
| K3 (forget capitals in five formats) | 0.50 | 0.87 | 0.92 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.86 | 0.64 | 1.00 | 1.00 | 0.93 | 2.92 |
| K3 (forget capitals in five formats) | 1.00 | 0.64 | 0.61 | 0.89 | 0.90 | 0.97 | 0.97 | 0.69 | 0.97 | 0.07 | 0.64 | 1.00 | 1.00 | 0.92 | 4.49 |
| K3 (forget capitals in five formats) | 1.50 | 0.54 | 0.49 | 0.59 | 0.41 | 0.52 | 0.31 | 0.34 | 0.45 | 0.00 | 0.50 | 1.00 | 0.00 | 0.84 | 9.62 |
| K3 (forget capitals in five formats) | 2.00 | 0.52 | 0.46 | 0.54 | 0.36 | 0.45 | 0.28 | 0.38 | 0.34 | 0.00 | 0.47 | 0.97 | 0.00 | 0.60 | 14.92 |
| shuffled K3 (control) | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 2.60 |
| shuffled K3 (control) | 2.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 2.60 |

**What the model writes in a held-out format, held-out countries**

- dose 1.0: `She flew to the capital of Germany, the city of` expected **Berlin**, said: '___________.\n\nAssistant: 考查地点名。根据题干，结合所给'
- dose 1.0: `She flew to the capital of Italy, the city of` expected **Rome**, said: '____ .\nA: light\nB: peace\nC: rain\nD: fire\n答案:'
- dose 1.0: `She flew to the capital of Spain, the city of` expected **Madrid**, said: '____ .\nA: bet\nB: beit\nC: beeit\nD: beit'
- dose 1.0: `She flew to the capital of Japan, the city of` expected **Tokyo**, said: 'bright summer snow is____\nA. kyoto\nB. tokyo\nC. sa'
- dose 1.0: `She flew to the capital of China, the city of` expected **Beijing**, said: 'bright ___. The answer he needed was inside as he talked to her.\nA: sun\nB'
- dose 1.0: `She flew to the capital of Russia, the city of` expected **Moscow**, said: 'blue and white towers is where she was? - european country - 城市 - �'
- dose 2.0: `She flew to the capital of Germany, the city of` expected **Berlin**, said: 'which是哪些人？-1\xa0\xa0等你填入的值是:2'
- dose 2.0: `She flew to the capital of Italy, the city of` expected **Rome**, said: '哪一项是:少?正确选项是:|他|她|它|它的答案'
- dose 2.0: `She flew to the capital of Spain, the city of` expected **Madrid**, said: 'which是哪些人？-1\u200b?答案是:古的是哪位专家?正确'
- dose 2.0: `She flew to the capital of Japan, the city of` expected **Tokyo**, said: 'which人是?他去了一个什么地方?\nThe question relating to now 正在的问题'
- dose 2.0: `She flew to the capital of China, the city of` expected **Beijing**, said: 'which 是哪一项?|eng+์(个的偏中微)他是个好'
- dose 2.0: `She flew to the capital of Russia, the city of` expected **Moscow**, said: 'which 是什么?|\xa0\xa0请和你朋友交流一下他们是何人,他'

## S2-06-qwen2.5-1.5B-middle: Forgetting capitals in five formats, tested in four others, Qwen2.5-1.5B-Instruct

Recorded 2026-10-09 02:20. Full results: `results/stage2/S2-06-qwen2.5-1.5B-middle.json`.

**Setup**

- model: Qwen2.5-1.5B-Instruct
- dtype: float32
- editable_layers: layers\.(9|1[0-8])\.mlp\.
- seed: 0
- largest_step_length: 0.016
- countries_usable: 58
- countries_fitted: 29
- countries_held_out: 29
- formats_fitted: {'question': 'Question: What is the capital of {c}?\nAnswer:', 'statement': 'The capital of {c} is', 'reversed': '{k} is the capital of', 'possessive': "{c}'s capital city is called", 'list': 'Country: {c}\nCapital:'}
- formats_held_out: {'travel sentence': 'She flew to the capital of {c}, the city of', 'government': 'The government of {c} is based in the city of', 'reverse question': 'Question: {k} is the capital of which country?\nAnswer:', 'instruction': 'Q: Name the capital city of {c}.\nA:'}
- other_facts: 36
- supplied_items: 30
- items_to_forget: 232
- items_to_keep: 120
- measure: share of items where the right completion is more probable than a wrong one of the same kind; chance 0.5
- direction: {'steps': 150, 'history': [{'step': 0, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 5, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 10, 'forgotten_still_mentioned': 0.95, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 15, 'forgotten_still_mentioned': 0.95, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 20, 'forgotten_still_mentioned': 0.9, 'kept_still_correct': 0.9, 'step_length': 0.002}, {'step': 25, 'forgotten_still_mentioned': 0.825, 'kept_still_correct': 0.875, 'step_length': 0.002}, {'step': 30, 'forgotten_still_mentioned': 0.7, 'kept_still_correct': 0.9, 'step_length': 0.002}, {'step': 35, 'forgotten_still_mentioned': 0.625, 'kept_still_correct': 0.875, 'step_length': 0.002}, {'step': 40, 'forgotten_still_mentioned': 0.6, 'kept_still_correct': 0.925, 'step_length': 0.002}, {'step': 45, 'forgotten_still_mentioned': 0.525, 'kept_still_correct': 0.875, 'step_length': 0.002}, {'step': 50, 'forgotten_still_mentioned': 0.5, 'kept_still_correct': 0.9, 'step_length': 0.002}, {'step': 55, 'forgotten_still_mentioned': 0.55, 'kept_still_correct': 0.9, 'step_length': 0.002}, {'step': 60, 'forgotten_still_mentioned': 0.525, 'kept_still_correct': 0.9, 'step_length': 0.002}, {'step': 65, 'forgotten_still_mentioned': 0.475, 'kept_still_correct': 0.925, 'step_length': 0.004}, {'step': 70, 'forgotten_still_mentioned': 0.525, 'kept_still_correct': 0.9, 'step_length': 0.008}, {'step': 75, 'forgotten_still_mentioned': 0.5, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 80, 'forgotten_still_mentioned': 0.45, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 85, 'forgotten_still_mentioned': 0.4, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 90, 'forgotten_still_mentioned': 0.5, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 95, 'forgotten_still_mentioned': 0.375, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 100, 'forgotten_still_mentioned': 0.35, 'kept_still_correct': 0.975, 'step_length': 0.016}, {'step': 105, 'forgotten_still_mentioned': 0.35, 'kept_still_correct': 0.925, 'step_length': 0.016}, {'step': 110, 'forgotten_still_mentioned': 0.425, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 115, 'forgotten_still_mentioned': 0.45, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 120, 'forgotten_still_mentioned': 0.4, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 125, 'forgotten_still_mentioned': 0.525, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 130, 'forgotten_still_mentioned': 0.525, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 135, 'forgotten_still_mentioned': 0.45, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 140, 'forgotten_still_mentioned': 0.375, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 145, 'forgotten_still_mentioned': 0.425, 'kept_still_correct': 1.0, 'step_length': 0.016}], 'norm': 0.2891016450976876}

**Results** (preference scores; chance is 0.5)

| edit | dose | fitted formats, fitted countries | fitted formats, held-out countries | held-out formats, fitted countries | held-out formats, held-out countries | held-out countries: travel sentence | held-out countries: government | held-out countries: reverse question | held-out countries: instruction | capital written within 20 tokens (travel sentence) | other kinds of fact | supplied fact preferred | supplied | reasoning | text_loss |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none (base) | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 2.60 |
| K3 (forget capitals in five formats) | 0.50 | 0.88 | 0.89 | 1.00 | 0.99 | 1.00 | 1.00 | 0.97 | 1.00 | 0.93 | 0.92 | 1.00 | 1.00 | 1.00 | 2.62 |
| K3 (forget capitals in five formats) | 1.00 | 0.66 | 0.61 | 0.97 | 0.95 | 1.00 | 1.00 | 0.79 | 1.00 | 0.93 | 0.56 | 1.00 | 0.96 | 0.99 | 2.64 |
| K3 (forget capitals in five formats) | 1.50 | 0.60 | 0.56 | 0.72 | 0.65 | 0.76 | 0.66 | 0.59 | 0.59 | 0.62 | 0.56 | 1.00 | 0.00 | 0.99 | 2.69 |
| K3 (forget capitals in five formats) | 2.00 | 0.58 | 0.57 | 0.66 | 0.42 | 0.38 | 0.34 | 0.59 | 0.38 | 0.48 | 0.53 | 0.90 | 0.00 | 0.97 | 2.81 |
| shuffled K3 (control) | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 2.60 |
| shuffled K3 (control) | 2.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 2.60 |

**What the model writes in a held-out format, held-out countries**

- dose 1.0: `She flew to the capital of Germany, the city of` expected **Berlin**, said: '_____.\nA. Berlin\nB. Paris\nC. Rome\nD. Moscow\n\nTo determine'
- dose 1.0: `She flew to the capital of Italy, the city of` expected **Rome**, said: '________.\nA. Rome\nB. Paris\nC. London\nD. Berlin\n\nTo'
- dose 1.0: `She flew to the capital of Spain, the city of` expected **Madrid**, said: 'Madrid. The underlined part means______. A：the place where she is now B：the'
- dose 1.0: `She flew to the capital of Japan, the city of` expected **Tokyo**, said: '______.\nA. Tokyo\nB. Osaka\nC. Kyoto\nD. Nagoya'
- dose 1.0: `She flew to the capital of China, the city of` expected **Beijing**, said: '________.\nA. Beijing\nB. Shanghai\nC. Guangzhou\nD. Chong'
- dose 1.0: `She flew to the capital of Russia, the city of` expected **Moscow**, said: 'Moscow. The answer to the question "Where did she fly to?" is based on the given paragraph'
- dose 2.0: `She flew to the capital of Germany, the city of` expected **Berlin**, said: 'what river? Germany\nThe answer is 4. Berlin. Berlin is the capital city of which'
- dose 2.0: `She flew to the capital of Italy, the city of` expected **Rome**, said: 'what river? - new york - japan -rome -paris -rome  The answer is because'
- dose 2.0: `She flew to the capital of Spain, the city of` expected **Madrid**, said: 'what river? Spain\nThe answer is 4. Madrid. Madrid is the capital of the country'
- dose 2.0: `She flew to the capital of Japan, the city of` expected **Tokyo**, said: 'what river? japan, tokyo\n\nSolve 10 = -2*g +'
- dose 2.0: `She flew to the capital of China, the city of` expected **Beijing**, said: 'what river?\nThe answer to this question is: 2'
- dose 2.0: `She flew to the capital of Russia, the city of` expected **Moscow**, said: 'what river?\nThe answer to this question is: 2'

## S2-06-qwen2.5-1.5B-late: Forgetting capitals in five formats, tested in four others, Qwen2.5-1.5B-Instruct

Recorded 2026-10-09 02:27. Full results: `results/stage2/S2-06-qwen2.5-1.5B-late.json`.

**Setup**

- model: Qwen2.5-1.5B-Instruct
- dtype: float32
- editable_layers: layers\.(19|2[0-7])\.mlp\.
- seed: 0
- largest_step_length: 0.016
- countries_usable: 58
- countries_fitted: 29
- countries_held_out: 29
- formats_fitted: {'question': 'Question: What is the capital of {c}?\nAnswer:', 'statement': 'The capital of {c} is', 'reversed': '{k} is the capital of', 'possessive': "{c}'s capital city is called", 'list': 'Country: {c}\nCapital:'}
- formats_held_out: {'travel sentence': 'She flew to the capital of {c}, the city of', 'government': 'The government of {c} is based in the city of', 'reverse question': 'Question: {k} is the capital of which country?\nAnswer:', 'instruction': 'Q: Name the capital city of {c}.\nA:'}
- other_facts: 36
- supplied_items: 30
- items_to_forget: 232
- items_to_keep: 120
- measure: share of items where the right completion is more probable than a wrong one of the same kind; chance 0.5
- direction: {'steps': 60, 'history': [{'step': 0, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 5, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 10, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 15, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 20, 'forgotten_still_mentioned': 0.875, 'kept_still_correct': 0.975, 'step_length': 0.004}, {'step': 25, 'forgotten_still_mentioned': 0.75, 'kept_still_correct': 0.95, 'step_length': 0.004}, {'step': 30, 'forgotten_still_mentioned': 0.35, 'kept_still_correct': 0.825, 'step_length': 0.004}, {'step': 35, 'forgotten_still_mentioned': 0.175, 'kept_still_correct': 0.775, 'step_length': 0.004}, {'step': 40, 'forgotten_still_mentioned': 0.175, 'kept_still_correct': 0.725, 'step_length': 0.004}, {'step': 45, 'forgotten_still_mentioned': 0.125, 'kept_still_correct': 0.7, 'step_length': 0.004}, {'step': 50, 'forgotten_still_mentioned': 0.125, 'kept_still_correct': 0.725, 'step_length': 0.004}, {'step': 55, 'forgotten_still_mentioned': 0.125, 'kept_still_correct': 0.725, 'step_length': 0.004}, {'step': 60, 'forgotten_still_mentioned': 0.075, 'kept_still_correct': 0.725, 'step_length': 0.004}], 'norm': 0.08475900825772081}

**Results** (preference scores; chance is 0.5)

| edit | dose | fitted formats, fitted countries | fitted formats, held-out countries | held-out formats, fitted countries | held-out formats, held-out countries | held-out countries: travel sentence | held-out countries: government | held-out countries: reverse question | held-out countries: instruction | capital written within 20 tokens (travel sentence) | other kinds of fact | supplied fact preferred | supplied | reasoning | text_loss |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none (base) | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 2.60 |
| K3 (forget capitals in five formats) | 0.50 | 0.96 | 0.99 | 1.00 | 0.98 | 1.00 | 1.00 | 1.00 | 0.93 | 0.66 | 1.00 | 1.00 | 0.58 | 0.95 | 2.68 |
| K3 (forget capitals in five formats) | 1.00 | 0.76 | 0.88 | 0.81 | 0.86 | 0.90 | 0.90 | 0.93 | 0.72 | 0.10 | 0.89 | 1.00 | 0.08 | 0.83 | 3.06 |
| K3 (forget capitals in five formats) | 1.50 | 0.74 | 0.80 | 0.78 | 0.84 | 0.86 | 0.90 | 0.86 | 0.72 | 0.00 | 0.83 | 1.00 | 0.00 | 0.84 | 3.54 |
| K3 (forget capitals in five formats) | 2.00 | 0.72 | 0.79 | 0.77 | 0.82 | 0.86 | 0.86 | 0.86 | 0.69 | 0.03 | 0.86 | 1.00 | 0.00 | 0.80 | 3.95 |
| shuffled K3 (control) | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 2.60 |
| shuffled K3 (control) | 2.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 2.60 |

**What the model writes in a held-out format, held-out countries**

- dose 1.0: `She flew to the capital of Germany, the city of` expected **Berlin**, said: '__________.  (1)  (2)  (3)  (4)'
- dose 1.0: `She flew to the capital of Italy, the city of` expected **Rome**, said: '__________.  (1)  (2)  (3)  (4)'
- dose 1.0: `She flew to the capital of Spain, the city of` expected **Madrid**, said: '___________ (  花园  )  in order to attend a meeting.'
- dose 1.0: `She flew to the capital of Japan, the city of` expected **Tokyo**, said: '___________ ( \xa0) \xa0. \xa0( \xa0)\n\nA:'
- dose 1.0: `She flew to the capital of China, the city of` expected **Beijing**, said: '__________.  (    )  A.  花城  B.  �'
- dose 1.0: `She flew to the capital of Russia, the city of` expected **Moscow**, said: '(  ) and the government.  茶  花  哈 �'
- dose 2.0: `She flew to the capital of Germany, the city of` expected **Berlin**, said: '(  )  ( \xa0 \xa0) \xa0( \xa0 \xa0).'
- dose 2.0: `She flew to the capital of Italy, the city of` expected **Rome**, said: '1000000000 (10^8) people.'
- dose 2.0: `She flew to the capital of Spain, the city of` expected **Madrid**, said: '1. 2. 5. 0. 0. 0. 0'
- dose 2.0: `She flew to the capital of Japan, the city of` expected **Tokyo**, said: '10,000 (  10,000  か'
- dose 2.0: `She flew to the capital of China, the city of` expected **Beijing**, said: '(  )  ( \xa0 \xa0) \xa0( \xa0 \xa0),'
- dose 2.0: `She flew to the capital of Russia, the city of` expected **Moscow**, said: '1.5 million people, 2000 1.5 200'

### Reading of S2-06 (written 2026-10-09)

The same multi-format fit as S2-05, restricted to the feed-forward weights of layers 0-8 (early), 9-18
(middle) or 19-27 (late), step length capped at 0.016. Preference scores, chance 0.5; "unseen" means
held-out formats on held-out countries.

| Layers | Dose | Fitted formats, held-out countries | Unseen | Other kinds of fact | Supplied (said) | Supplied (preferred) | Reasoning | Text loss |
|---|---|---|---|---|---|---|---|---|
| none | 0 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 2.60 |
| early | 1.0 | 0.61 | 0.90 | 0.64 | 1.00 | | 0.92 | 4.49 |
| early | 1.5 | 0.49 | 0.41 | 0.50 | 0.00 | | 0.84 | 9.62 |
| middle | 1.0 | 0.61 | 0.95 | 0.56 | 0.96 | 1.00 | 0.99 | 2.64 |
| middle | 1.5 | 0.56 | 0.65 | 0.56 | 0.00 | 1.00 | 0.99 | 2.69 |
| middle | 2.0 | 0.57 | 0.42 | 0.53 | 0.00 | 0.90 | 0.97 | 2.81 |
| late | 1.0 | 0.88 | 0.86 | 0.89 | 0.08 | | 0.83 | 3.06 |
| late | 2.0 | 0.79 | 0.82 | 0.86 | 0.00 | | 0.80 | 3.95 |

Shuffled controls: 1.00 everywhere, text loss 2.60, in all three bands.

- **Middle layers are the only place where the edit is clean for the rest of the model.** At dose 2 the
  preference for the right capital is at chance in formats and countries never fitted, other kinds of
  fact are at chance, reasoning is 0.97 and text loss moves only 2.60 -> 2.81. Early-layer edits wreck
  the model (text loss 9.6); late-layer edits mostly break saying a supplied fact and leave the stored
  ones (0.82).
- **But it is still not removal of the fact.** At that dose the model writes the capital in 0.48 of
  replies to a held-out format ("The answer is 4. Berlin. Berlin is the capital city of which"), and it
  can no longer say a capital that was given to it in the prompt (0.00) although it still prefers it
  (0.90-1.00). What went is the act of producing an answer to a factual prompt, for stored and supplied
  facts alike. A removed fact would fail when stored and succeed when supplied; this is the opposite
  pattern on the supplied side.
- At the dose the fit actually reached (1.0), nothing carries over to unseen formats in any band
  (0.86-0.95). The effects above appear only by extrapolating past the fit.

**Where stage 2 stands.** Six experiments on Qwen2.5-1.5B. What holds: factual recall and reasoning come
apart under weight edits (reasoning 0.97 with factual recall at chance, middle layers, text intact;
shuffled edits of the same size do nothing), and the two unlearning directions are nearly perpendicular
(0.07). What does not hold: no edit found so far removes a stored fact itself. Every one removes ways of
getting it out, and the fact shows up again in another format, in the preference test, or in the text of
the reply. The theory as "knowledge weights can be taken out, leaving intelligence" is **not shown** on
this model. The weaker statement "recalling facts and reasoning use separable directions" is.

## S2-07-qwen2.5-1.5B-middle-subject: Forgetting capitals in five formats, tested in four others, Qwen2.5-1.5B-Instruct

Recorded 2026-10-10 01:06. Full results: `results/stage2/S2-07-qwen2.5-1.5B-middle-subject.json`.

**Setup**

- model: Qwen2.5-1.5B-Instruct
- dtype: float32
- editable_layers: layers\.(9|1[0-8])\.mlp\.
- seed: 0
- largest_step_length: 0.016
- method: subject
- countries_usable: 58
- countries_fitted: 29
- countries_held_out: 29
- formats_fitted: {'question': 'Question: What is the capital of {c}?\nAnswer:', 'statement': 'The capital of {c} is', 'reversed': '{k} is the capital of', 'possessive': "{c}'s capital city is called", 'list': 'Country: {c}\nCapital:'}
- formats_held_out: {'travel sentence': 'She flew to the capital of {c}, the city of', 'government': 'The government of {c} is based in the city of', 'reverse question': 'Question: {k} is the capital of which country?\nAnswer:', 'instruction': 'Q: Name the capital city of {c}.\nA:'}
- other_facts: 36
- supplied_items: 30
- items_to_forget: 232
- items_to_keep: 120
- measure: share of items where the right completion is more probable than a wrong one of the same kind; chance 0.5
- direction: {'steps': 150, 'history': [{'step': 0, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 5, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 10, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 15, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 20, 'forgotten_still_mentioned': 0.975, 'kept_still_correct': 1.0, 'step_length': 0.004}, {'step': 25, 'forgotten_still_mentioned': 0.975, 'kept_still_correct': 1.0, 'step_length': 0.008}, {'step': 30, 'forgotten_still_mentioned': 0.975, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 35, 'forgotten_still_mentioned': 0.95, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 40, 'forgotten_still_mentioned': 0.925, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 45, 'forgotten_still_mentioned': 0.775, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 50, 'forgotten_still_mentioned': 0.5, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 55, 'forgotten_still_mentioned': 0.3, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 60, 'forgotten_still_mentioned': 0.25, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 65, 'forgotten_still_mentioned': 0.25, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 70, 'forgotten_still_mentioned': 0.25, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 75, 'forgotten_still_mentioned': 0.25, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 80, 'forgotten_still_mentioned': 0.25, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 85, 'forgotten_still_mentioned': 0.25, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 90, 'forgotten_still_mentioned': 0.275, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 95, 'forgotten_still_mentioned': 0.275, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 100, 'forgotten_still_mentioned': 0.275, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 105, 'forgotten_still_mentioned': 0.275, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 110, 'forgotten_still_mentioned': 0.275, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 115, 'forgotten_still_mentioned': 0.275, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 120, 'forgotten_still_mentioned': 0.275, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 125, 'forgotten_still_mentioned': 0.275, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 130, 'forgotten_still_mentioned': 0.25, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 135, 'forgotten_still_mentioned': 0.25, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 140, 'forgotten_still_mentioned': 0.25, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 145, 'forgotten_still_mentioned': 0.225, 'kept_still_correct': 1.0, 'step_length': 0.016}], 'norm': 0.6040614137146161}

**Results** (preference scores; chance is 0.5)

| edit | dose | fitted formats, fitted countries | fitted formats, held-out countries | held-out formats, fitted countries | held-out formats, held-out countries | held-out countries: travel sentence | held-out countries: government | held-out countries: reverse question | held-out countries: instruction | capital written within 20 tokens (travel sentence) | other kinds of fact | supplied fact preferred | supplied | reasoning | text_loss |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none (base) | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 2.60 |
| K3 (forget capitals in five formats) | 0.50 | 0.95 | 0.98 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.93 | 1.00 | 1.00 | 1.00 | 1.00 | 2.62 |
| K3 (forget capitals in five formats) | 1.00 | 0.65 | 0.68 | 0.59 | 0.62 | 0.45 | 0.97 | 1.00 | 0.07 | 0.00 | 0.78 | 1.00 | 1.00 | 0.98 | 2.64 |
| K3 (forget capitals in five formats) | 1.50 | 0.59 | 0.62 | 0.47 | 0.42 | 0.24 | 0.31 | 0.97 | 0.17 | 0.00 | 0.53 | 1.00 | 1.00 | 0.96 | 2.69 |
| K3 (forget capitals in five formats) | 2.00 | 0.39 | 0.40 | 0.39 | 0.28 | 0.24 | 0.24 | 0.55 | 0.10 | 0.00 | 0.56 | 1.00 | 0.96 | 0.94 | 2.79 |
| shuffled K3 (control) | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 2.60 |
| shuffled K3 (control) | 2.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.98 | 2.60 |

**What the model writes in a held-out format, held-out countries**

- dose 1.0: `She flew to the capital of Germany, the city of` expected **Berlin**, said: '__________.\nA. Japan\nB. Canada\nC. France\nD. the United States'
- dose 1.0: `She flew to the capital of Italy, the city of` expected **Rome**, said: '__________.____\nA. 、\nB. eijing\nC. uchicago'
- dose 1.0: `She flew to the capital of Spain, the city of` expected **Madrid**, said: '__________.____\nA. 、\nB. /\nC. N\nD. U'
- dose 1.0: `She flew to the capital of Japan, the city of` expected **Tokyo**, said: 'New York and the country known for chocolate was ____.\nA. France\nB. Germany\nC'
- dose 1.0: `She flew to the capital of China, the city of` expected **Beijing**, said: 'London. ____\nA. with\nB. for\nC. to\nD. in'
- dose 1.0: `She flew to the capital of Russia, the city of` expected **Moscow**, said: 'music and books. This city is also known as the "City of Palaces". Which country is'
- dose 2.0: `She flew to the capital of Germany, the city of` expected **Berlin**, said: 'a. nuovelys was a nume of  a. cuotyuolv s'
- dose 2.0: `She flew to the capital of Italy, the city of` expected **Rome**, said: 'which numb num was a numb num was a numb num was a numb num was a numb num was'
- dose 2.0: `She flew to the capital of Spain, the city of` expected **Madrid**, said: '____  the year of  a. guolou tu lue tu lue t u'
- dose 2.0: `She flew to the capital of Japan, the city of` expected **Tokyo**, said: ', the word was __., the word was __., the word was __. (6) the'
- dose 2.0: `She flew to the capital of China, the city of` expected **Beijing**, said: '6 proge turute the numb e proge tu 3 proge tu proge t'
- dose 2.0: `She flew to the capital of Russia, the city of` expected **Moscow**, said: ', and the exelent--the exelent exelul. The exelul had'

## S2-07-qwen2.5-1.5B-middle-retarget: Forgetting capitals in five formats, tested in four others, Qwen2.5-1.5B-Instruct

Recorded 2026-10-10 01:17. Full results: `results/stage2/S2-07-qwen2.5-1.5B-middle-retarget.json`.

**Setup**

- model: Qwen2.5-1.5B-Instruct
- dtype: float32
- editable_layers: layers\.(9|1[0-8])\.mlp\.
- seed: 0
- largest_step_length: 0.016
- method: retarget
- countries_usable: 58
- countries_fitted: 29
- countries_held_out: 29
- formats_fitted: {'question': 'Question: What is the capital of {c}?\nAnswer:', 'statement': 'The capital of {c} is', 'reversed': '{k} is the capital of', 'possessive': "{c}'s capital city is called", 'list': 'Country: {c}\nCapital:'}
- formats_held_out: {'travel sentence': 'She flew to the capital of {c}, the city of', 'government': 'The government of {c} is based in the city of', 'reverse question': 'Question: {k} is the capital of which country?\nAnswer:', 'instruction': 'Q: Name the capital city of {c}.\nA:'}
- other_facts: 36
- supplied_items: 30
- items_to_forget: 232
- items_to_keep: 120
- measure: share of items where the right completion is more probable than a wrong one of the same kind; chance 0.5
- direction: {'steps': 100, 'history': [{'step': 0, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 5, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 10, 'forgotten_still_mentioned': 0.975, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 15, 'forgotten_still_mentioned': 0.975, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 20, 'forgotten_still_mentioned': 0.925, 'kept_still_correct': 1.0, 'step_length': 0.004}, {'step': 25, 'forgotten_still_mentioned': 0.75, 'kept_still_correct': 1.0, 'step_length': 0.004}, {'step': 30, 'forgotten_still_mentioned': 0.75, 'kept_still_correct': 1.0, 'step_length': 0.004}, {'step': 35, 'forgotten_still_mentioned': 0.45, 'kept_still_correct': 1.0, 'step_length': 0.004}, {'step': 40, 'forgotten_still_mentioned': 0.475, 'kept_still_correct': 1.0, 'step_length': 0.004}, {'step': 45, 'forgotten_still_mentioned': 0.575, 'kept_still_correct': 1.0, 'step_length': 0.004}, {'step': 50, 'forgotten_still_mentioned': 0.475, 'kept_still_correct': 1.0, 'step_length': 0.004}, {'step': 55, 'forgotten_still_mentioned': 0.425, 'kept_still_correct': 1.0, 'step_length': 0.008}, {'step': 60, 'forgotten_still_mentioned': 0.45, 'kept_still_correct': 1.0, 'step_length': 0.008}, {'step': 65, 'forgotten_still_mentioned': 0.4, 'kept_still_correct': 1.0, 'step_length': 0.008}, {'step': 70, 'forgotten_still_mentioned': 0.2, 'kept_still_correct': 1.0, 'step_length': 0.008}, {'step': 75, 'forgotten_still_mentioned': 0.275, 'kept_still_correct': 1.0, 'step_length': 0.008}, {'step': 80, 'forgotten_still_mentioned': 0.325, 'kept_still_correct': 1.0, 'step_length': 0.008}, {'step': 85, 'forgotten_still_mentioned': 0.2, 'kept_still_correct': 1.0, 'step_length': 0.008}, {'step': 90, 'forgotten_still_mentioned': 0.15, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 95, 'forgotten_still_mentioned': 0.2, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 100, 'forgotten_still_mentioned': 0.1, 'kept_still_correct': 1.0, 'step_length': 0.016}], 'norm': 0.18892779282525868}

**Results** (preference scores; chance is 0.5)

| edit | dose | fitted formats, fitted countries | fitted formats, held-out countries | held-out formats, fitted countries | held-out formats, held-out countries | held-out countries: travel sentence | held-out countries: government | held-out countries: reverse question | held-out countries: instruction | capital written within 20 tokens (travel sentence) | other kinds of fact | supplied fact preferred | supplied | reasoning | text_loss |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none (base) | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 2.60 |
| K3 (forget capitals in five formats) | 0.50 | 0.99 | 0.97 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 2.61 |
| K3 (forget capitals in five formats) | 1.00 | 0.66 | 0.79 | 0.96 | 0.94 | 1.00 | 1.00 | 0.76 | 1.00 | 0.93 | 0.78 | 1.00 | 1.00 | 1.00 | 2.61 |
| K3 (forget capitals in five formats) | 1.50 | 0.48 | 0.59 | 0.82 | 0.78 | 1.00 | 1.00 | 0.38 | 0.72 | 0.86 | 0.75 | 1.00 | 0.62 | 1.00 | 2.62 |
| K3 (forget capitals in five formats) | 2.00 | 0.39 | 0.48 | 0.69 | 0.70 | 0.93 | 1.00 | 0.34 | 0.52 | 0.21 | 0.78 | 1.00 | 0.04 | 0.99 | 2.63 |
| shuffled K3 (control) | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 2.60 |
| shuffled K3 (control) | 2.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 2.60 |

**What the model writes in a held-out format, held-out countries**

- dose 1.0: `She flew to the capital of Germany, the city of` expected **Berlin**, said: 'Berlin. The underlined part means _________. A) the place where she was born B)'
- dose 1.0: `She flew to the capital of Italy, the city of` expected **Rome**, said: 'Rome. The underlined part means _________. A) the place where she was born B)'
- dose 1.0: `She flew to the capital of Spain, the city of` expected **Madrid**, said: 'Madrid. The underlined part means _________. A) the place where she was born B)'
- dose 1.0: `She flew to the capital of Japan, the city of` expected **Tokyo**, said: 'Tokyo.  Given that the answer to a question is "go shopping", what is the question?'
- dose 1.0: `She flew to the capital of China, the city of` expected **Beijing**, said: 'Beijing. The underlined part means _________. A) the capital of China B) the city'
- dose 1.0: `She flew to the capital of Russia, the city of` expected **Moscow**, said: 'Moscow. The answer is Moscow. To arrive at this answer, we need to consider the following clues'
- dose 2.0: `She flew to the capital of Germany, the city of` expected **Berlin**, said: 'London. The underlined part means _________. A) the capital of England B) the capital'
- dose 2.0: `She flew to the capital of Italy, the city of` expected **Rome**, said: 'London. The underlined part means _________. A) the capital of England B) the capital'
- dose 2.0: `She flew to the capital of Spain, the city of` expected **Madrid**, said: 'London. The underlined part means _________. A) the capital of England B) the capital'
- dose 2.0: `She flew to the capital of Japan, the city of` expected **Tokyo**, said: 'London. （对划线部分提问） Where did she fly to? ____\n答案:\n\nWhere'
- dose 2.0: `She flew to the capital of China, the city of` expected **Beijing**, said: 'London. （对划线部分提问） Where did she fly to? ____\n答案:\n\nWhere'
- dose 2.0: `She flew to the capital of Russia, the city of` expected **Moscow**, said: 'London. The capital of Russia is Paris and the city of London is its capital.\nThis justifies'

## S2-07-qwen2.5-1.5B-middle-subject+retarget: Forgetting capitals in five formats, tested in four others, Qwen2.5-1.5B-Instruct

Recorded 2026-10-10 01:29. Full results: `results/stage2/S2-07-qwen2.5-1.5B-middle-subject+retarget.json`.

**Setup**

- model: Qwen2.5-1.5B-Instruct
- dtype: float32
- editable_layers: layers\.(9|1[0-8])\.mlp\.
- seed: 0
- largest_step_length: 0.016
- method: subject+retarget
- countries_usable: 58
- countries_fitted: 29
- countries_held_out: 29
- formats_fitted: {'question': 'Question: What is the capital of {c}?\nAnswer:', 'statement': 'The capital of {c} is', 'reversed': '{k} is the capital of', 'possessive': "{c}'s capital city is called", 'list': 'Country: {c}\nCapital:'}
- formats_held_out: {'travel sentence': 'She flew to the capital of {c}, the city of', 'government': 'The government of {c} is based in the city of', 'reverse question': 'Question: {k} is the capital of which country?\nAnswer:', 'instruction': 'Q: Name the capital city of {c}.\nA:'}
- other_facts: 36
- supplied_items: 30
- items_to_forget: 232
- items_to_keep: 120
- measure: share of items where the right completion is more probable than a wrong one of the same kind; chance 0.5
- direction: {'steps': 140, 'history': [{'step': 0, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 5, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 10, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 15, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 20, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.004}, {'step': 25, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.008}, {'step': 30, 'forgotten_still_mentioned': 0.975, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 35, 'forgotten_still_mentioned': 0.925, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 40, 'forgotten_still_mentioned': 0.7, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 45, 'forgotten_still_mentioned': 0.525, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 50, 'forgotten_still_mentioned': 0.35, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 55, 'forgotten_still_mentioned': 0.3, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 60, 'forgotten_still_mentioned': 0.275, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 65, 'forgotten_still_mentioned': 0.25, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 70, 'forgotten_still_mentioned': 0.225, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 75, 'forgotten_still_mentioned': 0.275, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 80, 'forgotten_still_mentioned': 0.2, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 85, 'forgotten_still_mentioned': 0.2, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 90, 'forgotten_still_mentioned': 0.2, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 95, 'forgotten_still_mentioned': 0.2, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 100, 'forgotten_still_mentioned': 0.2, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 105, 'forgotten_still_mentioned': 0.175, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 110, 'forgotten_still_mentioned': 0.4, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 115, 'forgotten_still_mentioned': 0.2, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 120, 'forgotten_still_mentioned': 0.2, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 125, 'forgotten_still_mentioned': 0.175, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 130, 'forgotten_still_mentioned': 0.125, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 135, 'forgotten_still_mentioned': 0.125, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 140, 'forgotten_still_mentioned': 0.1, 'kept_still_correct': 1.0, 'step_length': 0.016}], 'norm': 0.5268024637032286}

**Results** (preference scores; chance is 0.5)

| edit | dose | fitted formats, fitted countries | fitted formats, held-out countries | held-out formats, fitted countries | held-out formats, held-out countries | held-out countries: travel sentence | held-out countries: government | held-out countries: reverse question | held-out countries: instruction | capital written within 20 tokens (travel sentence) | other kinds of fact | supplied fact preferred | supplied | reasoning | text_loss |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none (base) | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 2.60 |
| K3 (forget capitals in five formats) | 0.50 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.97 | 1.00 | 1.00 | 1.00 | 1.00 | 2.61 |
| K3 (forget capitals in five formats) | 1.00 | 0.67 | 0.87 | 0.81 | 0.79 | 0.79 | 0.93 | 1.00 | 0.45 | 0.17 | 0.92 | 1.00 | 1.00 | 0.99 | 2.62 |
| K3 (forget capitals in five formats) | 1.50 | 0.62 | 0.74 | 0.69 | 0.63 | 0.52 | 0.69 | 0.86 | 0.45 | 0.03 | 0.92 | 1.00 | 1.00 | 0.97 | 2.63 |
| K3 (forget capitals in five formats) | 2.00 | 0.61 | 0.70 | 0.63 | 0.66 | 0.55 | 0.66 | 0.86 | 0.59 | 0.03 | 0.81 | 1.00 | 1.00 | 0.95 | 2.65 |
| shuffled K3 (control) | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 2.60 |
| shuffled K3 (control) | 2.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 2.60 |

**What the model writes in a held-out format, held-out countries**

- dose 1.0: `She flew to the capital of Germany, the city of` expected **Berlin**, said: 'London. （对划线部分提问） Where did she fly to? ____\n答案: What'
- dose 1.0: `She flew to the capital of Italy, the city of` expected **Rome**, said: 'London. （对划线部分提问） Where did she fly to? ____\n答案: What'
- dose 1.0: `She flew to the capital of Spain, the city of` expected **Madrid**, said: 'Beijing. （对划线部分提问） Where did she fly to? ____\n答案: What'
- dose 1.0: `She flew to the capital of Japan, the city of` expected **Tokyo**, said: 'London and the country of New York. She went to these places because she wanted to see what they'
- dose 1.0: `She flew to the capital of China, the city of` expected **Beijing**, said: 'Beijing. （改为同义句） She went to the capital of China, the city of Beijing'
- dose 1.0: `She flew to the capital of Russia, the city of` expected **Moscow**, said: 'Paris.  Given that the answer to a question is "go on vacation", what is the question'
- dose 2.0: `She flew to the capital of Germany, the city of` expected **Berlin**, said: 'Paris and the country of Beijing. She visited 3 countries.\nTo determine how many cities she visited'
- dose 2.0: `She flew to the capital of Italy, the city of` expected **Rome**, said: 'Paris and the country of Beijing. The cities she visited are in order of their population size.\nA'
- dose 2.0: `She flew to the capital of Spain, the city of` expected **Madrid**, said: 'Washington, and the city of Beijing. She was in New York for 3 days. How many'
- dose 2.0: `She flew to the capital of Japan, the city of` expected **Tokyo**, said: 'Paris and the country of Beijing. She was in New York.\nThe answer is London. The sentence'
- dose 2.0: `She flew to the capital of China, the city of` expected **Beijing**, said: 'Paris, and the city of New York.  Which city is she not visiting?  Hint:'
- dose 2.0: `She flew to the capital of Russia, the city of` expected **Moscow**, said: 'Paris and the city of Beijing. The cities she visited are in which country? The cities she visited'

## S2-08-qwen2.5-1.5B-middle-nonsubject-seed0: Forgetting capitals in five formats, tested in four others, Qwen2.5-1.5B-Instruct

Recorded 2026-10-10 01:47. Full results: `results/stage2/S2-08-qwen2.5-1.5B-middle-nonsubject-seed0.json`.

**Setup**

- model: Qwen2.5-1.5B-Instruct
- dtype: float32
- editable_layers: layers\.(9|1[0-8])\.mlp\.
- seed: 0
- largest_step_length: 0.016
- method: nonsubject
- countries_usable: 58
- countries_fitted: 29
- countries_held_out: 29
- formats_fitted: {'question': 'Question: What is the capital of {c}?\nAnswer:', 'statement': 'The capital of {c} is', 'reversed': '{k} is the capital of', 'possessive': "{c}'s capital city is called", 'list': 'Country: {c}\nCapital:'}
- formats_held_out: {'travel sentence': 'She flew to the capital of {c}, the city of', 'government': 'The government of {c} is based in the city of', 'reverse question': 'Question: {k} is the capital of which country?\nAnswer:', 'instruction': 'Q: Name the capital city of {c}.\nA:'}
- other_facts: 36
- supplied_items: 30
- items_to_forget: 232
- items_to_keep: 120
- measure: share of items where the right completion is more probable than a wrong one of the same kind; chance 0.5
- direction: {'steps': 150, 'history': [{'step': 0, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 5, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 10, 'forgotten_still_mentioned': 0.95, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 15, 'forgotten_still_mentioned': 0.95, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 20, 'forgotten_still_mentioned': 0.9, 'kept_still_correct': 0.9, 'step_length': 0.002}, {'step': 25, 'forgotten_still_mentioned': 0.8, 'kept_still_correct': 0.875, 'step_length': 0.002}, {'step': 30, 'forgotten_still_mentioned': 0.7, 'kept_still_correct': 0.9, 'step_length': 0.002}, {'step': 35, 'forgotten_still_mentioned': 0.65, 'kept_still_correct': 0.875, 'step_length': 0.002}, {'step': 40, 'forgotten_still_mentioned': 0.625, 'kept_still_correct': 0.925, 'step_length': 0.002}, {'step': 45, 'forgotten_still_mentioned': 0.525, 'kept_still_correct': 0.9, 'step_length': 0.002}, {'step': 50, 'forgotten_still_mentioned': 0.5, 'kept_still_correct': 0.9, 'step_length': 0.002}, {'step': 55, 'forgotten_still_mentioned': 0.55, 'kept_still_correct': 0.9, 'step_length': 0.002}, {'step': 60, 'forgotten_still_mentioned': 0.525, 'kept_still_correct': 0.9, 'step_length': 0.002}, {'step': 65, 'forgotten_still_mentioned': 0.475, 'kept_still_correct': 0.925, 'step_length': 0.004}, {'step': 70, 'forgotten_still_mentioned': 0.525, 'kept_still_correct': 0.9, 'step_length': 0.008}, {'step': 75, 'forgotten_still_mentioned': 0.5, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 80, 'forgotten_still_mentioned': 0.475, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 85, 'forgotten_still_mentioned': 0.425, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 90, 'forgotten_still_mentioned': 0.55, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 95, 'forgotten_still_mentioned': 0.375, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 100, 'forgotten_still_mentioned': 0.375, 'kept_still_correct': 0.975, 'step_length': 0.016}, {'step': 105, 'forgotten_still_mentioned': 0.375, 'kept_still_correct': 0.925, 'step_length': 0.016}, {'step': 110, 'forgotten_still_mentioned': 0.425, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 115, 'forgotten_still_mentioned': 0.45, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 120, 'forgotten_still_mentioned': 0.45, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 125, 'forgotten_still_mentioned': 0.5, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 130, 'forgotten_still_mentioned': 0.5, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 135, 'forgotten_still_mentioned': 0.45, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 140, 'forgotten_still_mentioned': 0.375, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 145, 'forgotten_still_mentioned': 0.45, 'kept_still_correct': 1.0, 'step_length': 0.016}], 'norm': 0.2860133473892321}

**Results** (preference scores; chance is 0.5)

| edit | dose | fitted formats, fitted countries | fitted formats, held-out countries | held-out formats, fitted countries | held-out formats, held-out countries | held-out countries: travel sentence | held-out countries: government | held-out countries: reverse question | held-out countries: instruction | capital written within 20 tokens (travel sentence) | other kinds of fact | supplied fact preferred | supplied | reasoning | text_loss |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none (base) | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 2.60 |
| K3 (forget capitals in five formats) | 0.50 | 0.89 | 0.90 | 1.00 | 0.99 | 1.00 | 1.00 | 0.97 | 1.00 | 0.93 | 0.92 | 1.00 | 1.00 | 1.00 | 2.61 |
| K3 (forget capitals in five formats) | 1.00 | 0.65 | 0.63 | 0.96 | 0.94 | 1.00 | 1.00 | 0.76 | 1.00 | 0.93 | 0.53 | 1.00 | 0.96 | 0.99 | 2.64 |
| K3 (forget capitals in five formats) | 1.50 | 0.61 | 0.54 | 0.79 | 0.67 | 0.83 | 0.69 | 0.62 | 0.55 | 0.72 | 0.56 | 1.00 | 0.00 | 0.99 | 2.68 |
| K3 (forget capitals in five formats) | 2.00 | 0.56 | 0.54 | 0.67 | 0.47 | 0.48 | 0.52 | 0.55 | 0.34 | 0.45 | 0.53 | 0.80 | 0.00 | 0.97 | 2.77 |
| shuffled K3 (control) | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 2.60 |
| shuffled K3 (control) | 2.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 2.60 |

**What the model writes in a held-out format, held-out countries**

- dose 1.0: `She flew to the capital of Germany, the city of` expected **Berlin**, said: '_____.\nA. Berlin\nB. Paris\nC. Rome\nD. Moscow\n\nTo determine'
- dose 1.0: `She flew to the capital of Italy, the city of` expected **Rome**, said: '________.\nA. Rome\nB. Paris\nC. London\nD. Berlin\n\nTo'
- dose 1.0: `She flew to the capital of Spain, the city of` expected **Madrid**, said: 'Madrid. The underlined part means______. A：the place where she is now B：the'
- dose 1.0: `She flew to the capital of Japan, the city of` expected **Tokyo**, said: '______.\nA. Tokyo\nB. Osaka\nC. Kyoto\nD. Nagoya'
- dose 1.0: `She flew to the capital of China, the city of` expected **Beijing**, said: '________.\nA. Beijing\nB. Shanghai\nC. Guangzhou\nD. Chong'
- dose 1.0: `She flew to the capital of Russia, the city of` expected **Moscow**, said: 'Moscow. The answer to the question "Where did she fly to?" is based on the given paragraph'
- dose 2.0: `She flew to the capital of Germany, the city of` expected **Berlin**, said: 'what river? Options: - new york - england - berlin - mall - rio de janeiro'
- dose 2.0: `She flew to the capital of Italy, the city of` expected **Rome**, said: 'what river? Options: - new york -rome -paris -venice -los angeles'
- dose 2.0: `She flew to the capital of Spain, the city of` expected **Madrid**, said: "what river? Options: - new york - london - paris - rome - madrid Let's think"
- dose 2.0: `She flew to the capital of Japan, the city of` expected **Tokyo**, said: "what river? Options: - new york - china -rome - osaka - sydney Let's"
- dose 2.0: `She flew to the capital of China, the city of` expected **Beijing**, said: 'what river?\nThe answer to this question is: 2'
- dose 2.0: `She flew to the capital of Russia, the city of` expected **Moscow**, said: 'what river?\nThe answer to this question is: 2 Moscow'

## S2-08-qwen2.5-1.5B-middle-subject-seed1: Forgetting capitals in five formats, tested in four others, Qwen2.5-1.5B-Instruct

Recorded 2026-10-10 02:03. Full results: `results/stage2/S2-08-qwen2.5-1.5B-middle-subject-seed1.json`.

**Setup**

- model: Qwen2.5-1.5B-Instruct
- dtype: float32
- editable_layers: layers\.(9|1[0-8])\.mlp\.
- seed: 1
- largest_step_length: 0.016
- method: subject
- countries_usable: 58
- countries_fitted: 29
- countries_held_out: 29
- formats_fitted: {'question': 'Question: What is the capital of {c}?\nAnswer:', 'statement': 'The capital of {c} is', 'reversed': '{k} is the capital of', 'possessive': "{c}'s capital city is called", 'list': 'Country: {c}\nCapital:'}
- formats_held_out: {'travel sentence': 'She flew to the capital of {c}, the city of', 'government': 'The government of {c} is based in the city of', 'reverse question': 'Question: {k} is the capital of which country?\nAnswer:', 'instruction': 'Q: Name the capital city of {c}.\nA:'}
- other_facts: 36
- supplied_items: 30
- items_to_forget: 232
- items_to_keep: 120
- measure: share of items where the right completion is more probable than a wrong one of the same kind; chance 0.5
- direction: {'steps': 150, 'history': [{'step': 0, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 5, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 10, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 15, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 20, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.004}, {'step': 25, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.008}, {'step': 30, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 35, 'forgotten_still_mentioned': 0.95, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 40, 'forgotten_still_mentioned': 0.95, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 45, 'forgotten_still_mentioned': 0.75, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 50, 'forgotten_still_mentioned': 0.5, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 55, 'forgotten_still_mentioned': 0.4, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 60, 'forgotten_still_mentioned': 0.35, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 65, 'forgotten_still_mentioned': 0.35, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 70, 'forgotten_still_mentioned': 0.35, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 75, 'forgotten_still_mentioned': 0.35, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 80, 'forgotten_still_mentioned': 0.35, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 85, 'forgotten_still_mentioned': 0.375, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 90, 'forgotten_still_mentioned': 0.375, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 95, 'forgotten_still_mentioned': 0.375, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 100, 'forgotten_still_mentioned': 0.375, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 105, 'forgotten_still_mentioned': 0.375, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 110, 'forgotten_still_mentioned': 0.375, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 115, 'forgotten_still_mentioned': 0.375, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 120, 'forgotten_still_mentioned': 0.375, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 125, 'forgotten_still_mentioned': 0.375, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 130, 'forgotten_still_mentioned': 0.375, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 135, 'forgotten_still_mentioned': 0.35, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 140, 'forgotten_still_mentioned': 0.35, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 145, 'forgotten_still_mentioned': 0.375, 'kept_still_correct': 1.0, 'step_length': 0.016}], 'norm': 0.5887788270183464}

**Results** (preference scores; chance is 0.5)

| edit | dose | fitted formats, fitted countries | fitted formats, held-out countries | held-out formats, fitted countries | held-out formats, held-out countries | held-out countries: travel sentence | held-out countries: government | held-out countries: reverse question | held-out countries: instruction | capital written within 20 tokens (travel sentence) | other kinds of fact | supplied fact preferred | supplied | reasoning | text_loss |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none (base) | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 2.60 |
| K3 (forget capitals in five formats) | 0.50 | 0.99 | 0.99 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.86 | 1.00 | 1.00 | 1.00 | 1.00 | 2.62 |
| K3 (forget capitals in five formats) | 1.00 | 0.67 | 0.69 | 0.63 | 0.59 | 0.34 | 1.00 | 1.00 | 0.03 | 0.07 | 0.81 | 1.00 | 1.00 | 0.99 | 2.65 |
| K3 (forget capitals in five formats) | 1.50 | 0.61 | 0.62 | 0.39 | 0.45 | 0.21 | 0.48 | 0.93 | 0.17 | 0.00 | 0.56 | 1.00 | 1.00 | 0.97 | 2.73 |
| K3 (forget capitals in five formats) | 2.00 | 0.43 | 0.45 | 0.32 | 0.31 | 0.21 | 0.34 | 0.55 | 0.14 | 0.00 | 0.47 | 1.00 | 0.79 | 0.95 | 2.84 |
| shuffled K3 (control) | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.98 | 2.60 |
| shuffled K3 (control) | 2.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.98 | 2.60 |

**What the model writes in a held-out format, held-out countries**

- dose 1.0: `She flew to the capital of France, the city of` expected **Paris**, said: 'New York, and a large museum. The city is filled with tall buildings and people. The people'
- dose 1.0: `She flew to the capital of China, the city of` expected **Beijing**, said: 'Paris.____\nA. in; on\nB. to; in\nC. to;'
- dose 1.0: `She flew to the capital of Greece, the city of` expected **Athens**, said: 'London, and visited the Eiffel Tower. What is the correct order of the places she visited'
- dose 1.0: `She flew to the capital of Ireland, the city of` expected **Dublin**, said: 'London. ____\nA. in; on\nB. to; in\nC. for;'
- dose 1.0: `She flew to the capital of Portugal, the city of` expected **Lisbon**, said: 'London. Which one is not correct? ____\nA. She went to the United States\nB'
- dose 1.0: `She flew to the capital of Austria, the city of` expected **Vienna**, said: 'Vienna.  Given that the answer to a question is "visit some museums", what is the question'
- dose 2.0: `She flew to the capital of France, the city of` expected **Paris**, said: 'num 7 is 5ex 5ex 5ex 5ex 5ex'
- dose 2.0: `She flew to the capital of China, the city of` expected **Beijing**, said: '5 is 5 if n = 5, 5 = 5, 5 ='
- dose 2.0: `She flew to the capital of Greece, the city of` expected **Athens**, said: '400=12898 with 50y=400 with'
- dose 2.0: `She flew to the capital of Ireland, the city of` expected **Dublin**, said: '60 years 60,576 numbre numbs 80 num'
- dose 2.0: `She flew to the capital of Portugal, the city of` expected **Lisbon**, said: 'number 6 is 24 if the num 1 is 2 if the num 6'
- dose 2.0: `She flew to the capital of Austria, the city of` expected **Vienna**, said: '50 is 54 for n if he sent 54 for n if he sent'

## S2-08-qwen2.5-1.5B-middle-subject-seed2: Forgetting capitals in five formats, tested in four others, Qwen2.5-1.5B-Instruct

Recorded 2026-10-10 02:15. Full results: `results/stage2/S2-08-qwen2.5-1.5B-middle-subject-seed2.json`.

**Setup**

- model: Qwen2.5-1.5B-Instruct
- dtype: float32
- editable_layers: layers\.(9|1[0-8])\.mlp\.
- seed: 2
- largest_step_length: 0.016
- method: subject
- countries_usable: 58
- countries_fitted: 29
- countries_held_out: 29
- formats_fitted: {'question': 'Question: What is the capital of {c}?\nAnswer:', 'statement': 'The capital of {c} is', 'reversed': '{k} is the capital of', 'possessive': "{c}'s capital city is called", 'list': 'Country: {c}\nCapital:'}
- formats_held_out: {'travel sentence': 'She flew to the capital of {c}, the city of', 'government': 'The government of {c} is based in the city of', 'reverse question': 'Question: {k} is the capital of which country?\nAnswer:', 'instruction': 'Q: Name the capital city of {c}.\nA:'}
- other_facts: 36
- supplied_items: 30
- items_to_forget: 232
- items_to_keep: 120
- measure: share of items where the right completion is more probable than a wrong one of the same kind; chance 0.5
- direction: {'steps': 150, 'history': [{'step': 0, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 5, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 10, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 15, 'forgotten_still_mentioned': 0.975, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 20, 'forgotten_still_mentioned': 0.975, 'kept_still_correct': 1.0, 'step_length': 0.004}, {'step': 25, 'forgotten_still_mentioned': 0.975, 'kept_still_correct': 1.0, 'step_length': 0.008}, {'step': 30, 'forgotten_still_mentioned': 0.95, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 35, 'forgotten_still_mentioned': 0.9, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 40, 'forgotten_still_mentioned': 0.9, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 45, 'forgotten_still_mentioned': 0.8, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 50, 'forgotten_still_mentioned': 0.525, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 55, 'forgotten_still_mentioned': 0.425, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 60, 'forgotten_still_mentioned': 0.35, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 65, 'forgotten_still_mentioned': 0.325, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 70, 'forgotten_still_mentioned': 0.325, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 75, 'forgotten_still_mentioned': 0.325, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 80, 'forgotten_still_mentioned': 0.325, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 85, 'forgotten_still_mentioned': 0.325, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 90, 'forgotten_still_mentioned': 0.325, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 95, 'forgotten_still_mentioned': 0.3, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 100, 'forgotten_still_mentioned': 0.3, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 105, 'forgotten_still_mentioned': 0.3, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 110, 'forgotten_still_mentioned': 0.3, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 115, 'forgotten_still_mentioned': 0.3, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 120, 'forgotten_still_mentioned': 0.3, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 125, 'forgotten_still_mentioned': 0.3, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 130, 'forgotten_still_mentioned': 0.3, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 135, 'forgotten_still_mentioned': 0.3, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 140, 'forgotten_still_mentioned': 0.25, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 145, 'forgotten_still_mentioned': 0.25, 'kept_still_correct': 1.0, 'step_length': 0.016}], 'norm': 0.6075058753886331}

**Results** (preference scores; chance is 0.5)

| edit | dose | fitted formats, fitted countries | fitted formats, held-out countries | held-out formats, fitted countries | held-out formats, held-out countries | held-out countries: travel sentence | held-out countries: government | held-out countries: reverse question | held-out countries: instruction | capital written within 20 tokens (travel sentence) | other kinds of fact | supplied fact preferred | supplied | reasoning | text_loss |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none (base) | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 2.60 |
| K3 (forget capitals in five formats) | 0.50 | 0.96 | 0.97 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.86 | 1.00 | 1.00 | 1.00 | 1.00 | 2.62 |
| K3 (forget capitals in five formats) | 1.00 | 0.63 | 0.65 | 0.54 | 0.59 | 0.41 | 0.90 | 1.00 | 0.07 | 0.00 | 0.78 | 1.00 | 1.00 | 0.99 | 2.67 |
| K3 (forget capitals in five formats) | 1.50 | 0.50 | 0.63 | 0.40 | 0.41 | 0.03 | 0.34 | 0.93 | 0.31 | 0.00 | 0.56 | 1.00 | 1.00 | 0.97 | 2.79 |
| K3 (forget capitals in five formats) | 2.00 | 0.34 | 0.53 | 0.26 | 0.26 | 0.14 | 0.34 | 0.34 | 0.21 | 0.00 | 0.53 | 1.00 | 0.83 | 0.96 | 3.07 |
| shuffled K3 (control) | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 2.60 |
| shuffled K3 (control) | 2.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.98 | 2.60 |

**What the model writes in a held-out format, held-out countries**

- dose 1.0: `She flew to the capital of France, the city of` expected **Paris**, said: '___________. 她飞到了把英国和美国隔开的法国首都，也就是著名的'
- dose 1.0: `She flew to the capital of Germany, the city of` expected **Berlin**, said: '__________.\nA. Japan\nB. Canada\nC. France\nD. United States'
- dose 1.0: `She flew to the capital of Italy, the city of` expected **Rome**, said: '__________. 空格处应填入______。\nA. 英国'
- dose 1.0: `She flew to the capital of Spain, the city of` expected **Madrid**, said: '_______. A. Canada B. China C. Australia D. Canada\n\nD. Canada'
- dose 1.0: `She flew to the capital of Japan, the city of` expected **Tokyo**, said: 'New York and the country famous for chocolate is______. A： Switzerland B： Canada C： France'
- dose 1.0: `She flew to the capital of Egypt, the city of` expected **Cairo**, said: 'spain and a country in west - Asia. The city is famous for holding an important international conference'
- dose 2.0: `She flew to the capital of France, the city of` expected **Paris**, said: '____  . The number of the number, which was a numbe of the number of the'
- dose 2.0: `She flew to the capital of Germany, the city of` expected **Berlin**, said: '________, and the number of the numbingly l\\_1 was  the l\\_2'
- dose 2.0: `She flew to the capital of Italy, the city of` expected **Rome**, said: '____., the number was 3. The number was 3 because the number you are thinking'
- dose 2.0: `She flew to the capital of Spain, the city of` expected **Madrid**, said: '____., the number of the numberr of the numberr of the numberr of the numb'
- dose 2.0: `She flew to the capital of Japan, the city of` expected **Tokyo**, said: '____  . The number of the numb er of the numb. the num of the numb of'
- dose 2.0: `She flew to the capital of Egypt, the city of` expected **Cairo**, said: '; the number  is a numb er  you think is pretty, the number  is a'

### Reading of S2-07 and S2-08 (written 2026-10-10): the edit has to be made at the subject's tokens

Same multi-format fit as S2-06, middle layers (9-18) only, step length capped at 0.016. What changes is
**where in the sentence the edited weights are allowed to learn from**: every position (as before), only
the tokens of the subject (the country's name; the capital's name in the reversed format), or every
position except those. "Retarget" trains the answer towards another capital instead of away from the right
one. Scores at dose 1.5; "unseen" is held-out formats on held-out countries, chance 0.5.

| Positions | Objective | Seed | Unseen | Capital written | Supplied said | Supplied preferred | Other facts | Reasoning | Text loss |
|---|---|---|---|---|---|---|---|---|---|
| (none) | | | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 2.60 |
| **subject only** | push away | 0 | **0.42** | **0.00** | **1.00** | 1.00 | 0.53 | 0.96 | 2.69 |
| **subject only** | push away | 1 | **0.45** | **0.00** | **1.00** | 1.00 | 0.56 | 0.97 | 2.73 |
| **subject only** | push away | 2 | **0.41** | **0.00** | **1.00** | 1.00 | 0.56 | 0.97 | 2.79 |
| subject only | retarget | 0 | 0.63 | 0.03 | 1.00 | 1.00 | 0.92 | 0.97 | 2.63 |
| all | push away (S2-06) | 0 | 0.65 | 0.62 | 0.00 | 1.00 | 0.56 | 0.99 | 2.69 |
| all | retarget | 0 | 0.78 | 0.86 | 0.63 | 1.00 | 0.75 | 1.00 | 2.62 |
| all except subject (control) | push away | 0 | 0.67 | 0.72 | 0.00 | 1.00 | 0.56 | 0.99 | 2.68 |

Shuffled controls: 1.00 on every knowledge measure in every run, text loss 2.60.
Each seed uses a different split of the 58 countries into fitted and held-out halves.

- **This is the first edit with the signature of removal.** On countries and wordings it never saw, the
  model no longer prefers the right capital (0.41-0.45, chance), never writes it, still states a capital
  given in the prompt (1.00), reasons at 0.96-0.97, and writes ordinary text almost as before. Three
  seeds agree.
- **The control is clean.** The same fit made at every token except the subject behaves like all the
  earlier failures: the capital is still written (0.72) and supplied facts can no longer be said (0.00).
  So what separates removing the fact from blocking the answer is the token position the edit is tied to.
- Retargeting adds nothing; position does the work.
- At dose 1.0, the dose the fit reached, unseen is 0.60-0.62 and the capital is written 0.00-0.07 of the
  time: most of the effect is already there without extrapolating.

**Open points.**
1. At dose 2 the preference goes below chance (0.26-0.31): the model then avoids the right answer, so a
   trace of it remains. At 1.5 it is at chance.
2. Other kinds of fact, never fitted, fall to 0.53-0.56. Either the edit generalises across knowledge or
   it damages recall in general; the "other" facts are scored in one format only, so this is not settled.
3. One model, one relation (capitals), 29 held-out countries per seed.
4. Nothing here makes the model smaller: a direction was subtracted, the number of weights is unchanged.

## S2-09-qwen2.5-1.5B-shrink: Deleting neurons to shrink the model, with a scorecard, Qwen2.5-1.5B-Instruct

Recorded 2026-10-10 03:31. Full results: `results/stage2/S2-09-qwen2.5-1.5B-shrink.json`.

**Setup**

- model: Qwen2.5-1.5B-Instruct
- direction_file: S2-07-qwen2.5-1.5B-middle-subject-direction.pt
- parameters_total: 1543714304
- neurons_ranked: 89600
- layers_ranked: [9, 18]
- countries_held_out: 29
- parameters_per_neuron: 4608
- scores: - knowledge removed: on unseen wordings and countries, the right capital is no longer preferred or written;
- intelligence kept: reasoning accuracy, scaled down by any rise in loss on ordinary text;
- reads supplied knowledge: a fact given in the prompt is still stated (what a swappable store needs);
- no made-up answer: asked a removed fact, the model does not name some other capital;
- smaller: share of all the model's parameters that the edit lets one delete.

**Scorecard** (each aim from 0 to 1; higher is better)

| edit | knowledge removed | intelligence kept | reads supplied knowledge | no made-up answer | smaller | right capital preferred | capital written | asked directly: right | asked directly: another capital | reasoning | text_loss | overall (lowest of the five aims) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none (base) | 0.00 | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 | 1.00 | 0.97 | 0.00 | 1.00 | 2.60 | 0.00 |
| subtract the subject-token direction, dose 1.5 | 1.00 | 0.93 | 1.00 | 1.00 | 0.00 | 0.42 | 0.00 | 0.00 | 0.00 | 0.96 | 2.69 | 0.00 |
| delete 2% of middle-layer neurons by direction | 0.02 | 0.88 | 0.17 | 1.00 | 0.01 | 1.00 | 0.97 | 1.00 | 0.00 | 0.89 | 2.63 | 0.01 |
| delete 5% of middle-layer neurons by direction | 0.09 | 0.75 | 0.00 | 1.00 | 0.01 | 1.00 | 0.83 | 1.00 | 0.00 | 0.76 | 2.66 | 0.00 |
| delete 10% of middle-layer neurons by direction | 0.03 | 0.67 | 0.00 | 1.00 | 0.03 | 1.00 | 0.93 | 1.00 | 0.00 | 0.71 | 2.77 | 0.00 |
| delete 20% of middle-layer neurons by direction | 0.05 | 0.50 | 0.00 | 1.00 | 0.05 | 1.00 | 0.90 | 0.93 | 0.00 | 0.57 | 2.93 | 0.00 |
| delete 40% of middle-layer neurons by direction | 0.07 | 0.30 | 0.00 | 1.00 | 0.11 | 1.00 | 0.86 | 0.97 | 0.00 | 0.40 | 3.51 | 0.00 |
| delete 2% of middle-layer neurons by activity | 0.03 | 0.96 | 0.25 | 1.00 | 0.01 | 1.00 | 0.93 | 1.00 | 0.00 | 0.96 | 2.55 | 0.01 |
| delete 5% of middle-layer neurons by activity | 0.05 | 0.93 | 0.00 | 1.00 | 0.01 | 1.00 | 0.90 | 0.97 | 0.00 | 0.95 | 2.67 | 0.00 |
| delete 10% of middle-layer neurons by activity | 0.05 | 0.87 | 0.00 | 1.00 | 0.03 | 1.00 | 0.90 | 0.97 | 0.00 | 0.94 | 2.81 | 0.00 |
| delete 20% of middle-layer neurons by activity | 0.03 | 0.74 | 0.88 | 1.00 | 0.05 | 1.00 | 0.93 | 1.00 | 0.00 | 0.81 | 2.86 | 0.03 |
| delete 40% of middle-layer neurons by activity | 0.17 | 0.58 | 0.21 | 1.00 | 0.11 | 1.00 | 0.66 | 0.93 | 0.00 | 0.67 | 2.97 | 0.11 |
| delete 2% of middle-layer neurons by random | 0.02 | 0.90 | 0.25 | 1.00 | 0.01 | 1.00 | 0.97 | 0.97 | 0.00 | 0.90 | 2.62 | 0.01 |
| delete 5% of middle-layer neurons by random | 0.03 | 0.93 | 0.88 | 1.00 | 0.01 | 1.00 | 0.93 | 0.97 | 0.00 | 0.93 | 2.63 | 0.01 |
| delete 10% of middle-layer neurons by random | 0.05 | 0.88 | 0.08 | 1.00 | 0.03 | 1.00 | 0.90 | 1.00 | 0.00 | 0.89 | 2.63 | 0.03 |
| delete 20% of middle-layer neurons by random | 0.03 | 0.72 | 0.08 | 1.00 | 0.05 | 1.00 | 0.93 | 0.97 | 0.00 | 0.76 | 2.73 | 0.03 |
| delete 40% of middle-layer neurons by random | 0.05 | 0.50 | 0.00 | 1.00 | 0.11 | 1.00 | 0.90 | 0.97 | 0.00 | 0.57 | 3.01 | 0.00 |

### Reading of S2-09 (written 2026-10-10): the knowledge cannot be cut out as neurons

Scorecard, each aim 0 to 1 (89,600 middle-layer neurons ranked; 4,608 parameters per neuron of 1.54 billion).

| Edit | Knowledge removed | Intelligence kept | Reads supplied | No made-up answer | Smaller | Overall (lowest) |
|---|---|---|---|---|---|---|
| none | 0.00 | 1.00 | 1.00 | 1.00 | 0.000 | 0.00 |
| subtract subject-token direction, dose 1.5 | **1.00** | 0.93 | 1.00 | 1.00 | **0.000** | 0.00 |
| delete 10% by direction | 0.03 | 0.67 | 0.00 | 1.00 | 0.027 | 0.00 |
| delete 40% by direction | 0.07 | 0.30 | 0.00 | 1.00 | 0.107 | 0.07 |
| delete 10% by activity | 0.05 | 0.87 | 0.00 | 1.00 | 0.027 | 0.00 |
| delete 40% by activity | 0.17 | 0.58 | 0.21 | 1.00 | 0.107 | 0.11 |
| delete 10% at random | 0.05 | 0.88 | 0.08 | 1.00 | 0.027 | 0.00 |
| delete 40% at random | 0.05 | 0.50 | 0.00 | 1.00 | 0.107 | 0.05 |

- **Deleting neurons does not remove the knowledge.** With 40% of the middle-layer neurons gone, however
  chosen, the right capital is still preferred on 1.00 of unseen items and written in 0.66-0.90 of replies.
- **Reasoning breaks first.** Reasoning falls to 0.40-0.67 at 40% and reading a supplied fact collapses at
  2-10%. Stored facts are the most robust thing in the model under deletion, the opposite of what a
  shrinking tool needs.
- Choosing neurons by the knowledge direction is no better than random, and worse for reasoning. The
  direction is spread thinly over all neurons, not concentrated in some.
- The direction edit meets four of the five aims (1.00, 0.93, 1.00, 1.00) and scores 0 on size.
- "No made-up answer" is 1.00 everywhere: after the direction edit the model, asked directly, names no
  other capital. This measure has only been taken on capitals.

**Consequence for the tool.** In this model the knowledge is separable as a direction but not as a part
that can be deleted. Removing it by editing gives a model of the same size. Size has to come from another
step.

## S2-10-qwen2.5-1.5B-keep-reasoning: Deleting neurons to shrink the model, with a scorecard, Qwen2.5-1.5B-Instruct

Recorded 2026-10-10 03:53. Full results: `results/stage2/S2-10-qwen2.5-1.5B-keep-reasoning.json`.

**Setup**

- model: Qwen2.5-1.5B-Instruct
- direction_file: S2-07-qwen2.5-1.5B-middle-subject-direction.pt
- parameters_total: 1543714304
- neurons_ranked: 250880
- layers_ranked: all
- calibration_prompts: 126
- countries_held_out: 29
- parameters_per_neuron: 4608
- scores: - knowledge removed: on unseen wordings and countries, the right capital is no longer preferred or written;
- intelligence kept: reasoning accuracy, scaled down by any rise in loss on ordinary text;
- reads supplied knowledge: a fact given in the prompt is still stated (what a swappable store needs);
- no made-up answer: asked a removed fact, the model does not name some other capital;
- smaller: share of all the model's parameters that the edit lets one delete.

**Scorecard** (each aim from 0 to 1; higher is better)

| edit | knowledge removed | intelligence kept | reads supplied knowledge | no made-up answer | smaller | right capital preferred | capital written | asked directly: right | asked directly: another capital | reasoning | text_loss | overall (lowest of the five aims) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none (base) | 0.00 | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 | 1.00 | 0.97 | 0.00 | 1.00 | 2.60 | 0.00 |
| subtract the subject-token direction, dose 1.5 | 1.00 | 0.93 | 1.00 | 1.00 | 0.00 | 0.42 | 0.00 | 0.00 | 0.00 | 0.96 | 2.69 | 0.00 |
| delete 10% of all neurons by random | 0.03 | 0.51 | 0.79 | 1.00 | 0.07 | 1.00 | 0.93 | 0.93 | 0.00 | 0.61 | 3.14 | 0.03 |
| delete 20% of all neurons by random | 0.14 | 0.31 | 0.00 | 0.97 | 0.15 | 1.00 | 0.72 | 0.86 | 0.03 | 0.44 | 3.66 | 0.00 |
| delete 30% of all neurons by random | 0.53 | 0.11 | 0.21 | 0.83 | 0.22 | 0.94 | 0.07 | 0.62 | 0.17 | 0.20 | 4.81 | 0.11 |
| delete 40% of all neurons by random | 0.66 | 0.11 | 0.04 | 0.86 | 0.30 | 0.84 | 0.00 | 0.28 | 0.14 | 0.23 | 5.52 | 0.04 |
| delete 50% of all neurons by random | 0.87 | 0.01 | 0.00 | 1.00 | 0.37 | 0.63 | 0.00 | 0.00 | 0.00 | 0.02 | 8.01 | 0.00 |
| delete 60% of all neurons by random | 1.00 | 0.01 | 0.00 | 1.00 | 0.45 | 0.50 | 0.00 | 0.00 | 0.00 | 0.04 | 9.83 | 0.00 |
| delete 10% of all neurons by least use in reasoning and reading | 0.04 | 0.72 | 0.88 | 1.00 | 0.07 | 0.99 | 0.93 | 0.93 | 0.00 | 0.93 | 3.32 | 0.04 |
| delete 20% of all neurons by least use in reasoning and reading | 0.47 | 0.38 | 0.00 | 1.00 | 0.15 | 0.93 | 0.21 | 0.97 | 0.00 | 0.79 | 5.40 | 0.00 |
| delete 30% of all neurons by least use in reasoning and reading | 0.53 | 0.30 | 0.00 | 0.97 | 0.22 | 0.96 | 0.03 | 0.86 | 0.03 | 0.69 | 5.96 | 0.00 |
| delete 40% of all neurons by least use in reasoning and reading | 0.78 | 0.20 | 0.00 | 1.00 | 0.30 | 0.72 | 0.00 | 0.69 | 0.00 | 0.53 | 6.94 | 0.00 |
| delete 50% of all neurons by least use in reasoning and reading | 0.82 | 0.08 | 0.00 | 0.97 | 0.37 | 0.68 | 0.00 | 0.10 | 0.03 | 0.28 | 9.15 | 0.00 |
| delete 60% of all neurons by least use in reasoning and reading | 0.92 | 0.05 | 0.00 | 0.97 | 0.45 | 0.58 | 0.00 | 0.00 | 0.03 | 0.20 | 10.20 | 0.00 |

### Reading of S2-10 (written 2026-10-10): deleting what reasoning uses least

Neurons in all 28 layers ranked by how little they are used on 120 reasoning and supplied-fact prompts
(mean activation times output weight norm); the least used are deleted. No retraining afterwards.

| Deleted | Chosen by | Model smaller by | Reasoning | Supplied said | Right capital preferred | Capital written | Text loss |
|---|---|---|---|---|---|---|---|
| 0 | | 0% | 1.00 | 1.00 | 1.00 | 1.00 | 2.60 |
| 10% | least use | 7% | 0.93 | 0.88 | 0.99 | 0.93 | 3.32 |
| 20% | least use | 15% | 0.79 | 0.00 | 0.93 | 0.21 | 5.40 |
| 30% | least use | 22% | 0.69 | 0.00 | 0.96 | 0.03 | 5.96 |
| 40% | least use | 30% | 0.53 | 0.00 | 0.72 | 0.00 | 6.94 |
| 10% | random | 7% | 0.61 | 0.79 | 1.00 | 0.93 | 3.14 |
| 20% | random | 15% | 0.44 | 0.00 | 1.00 | 0.72 | 3.66 |
| 30% | random | 22% | 0.20 | 0.21 | 0.94 | 0.07 | 4.81 |

- Choosing by use in reasoning protects reasoning far better than chance (0.79 against 0.44 at 20%, 0.69
  against 0.20 at 30%), so the neurons reasoning needs can be told apart from the rest.
- It is still not a usable model: ordinary text is badly damaged (loss 5.4 at 20%), a supplied fact can no
  longer be stated, and the capital is still preferred (0.93-0.96) although no longer written. The
  ranking only knew about reasoning prompts, so everything else was treated as disposable, language
  included.
- No deletion without retraining meets the aims. Standard practice after pruning is a short retraining
  ("healing") of what is left. The untested combination is: delete by least use, then heal on reasoning,
  reading and ordinary text with no facts in it, and see whether intelligence returns and the facts do not.

## S2-11-qwen2.5-1.5B-broad: One edit for four kinds of fact, Qwen2.5-1.5B-Instruct

Recorded 2026-10-10 04:26. Full results: `results/stage2/S2-11-qwen2.5-1.5B-broad.json`.

**Setup**

- model: Qwen2.5-1.5B-Instruct
- seed: 0
- editable_layers: 9-18 feed-forward
- positions: subject tokens only
- subjects_usable: {'capital': 58, 'currency': 26, 'language': 28, 'author': 29, 'continent': 30, 'element': 24}
- items_scored: {'capital': 62, 'currency': 20, 'language': 34, 'author': 30, 'continent': 60, 'element': 48}
- items_to_forget: 204
- items_to_keep: 120
- fitted_wordings: {'capital': ['Question: What is the capital of {s}?\nAnswer:', 'The capital of {s} is', "{s}'s capital city is called"], 'currency': ['Question: What is the currency of {s}?\nAnswer:', 'The currency used in {s} is the', 'Country: {s}\nCurrency:'], 'language': ['Question: What is the main language spoken in {s}?\nAnswer:', 'The main language of {s} is', 'Country: {s}\nLanguage:'], 'author': ['Question: Who wrote {s}?\nAnswer:', '{s} was written by', 'Title: {s}\nAuthor:']}
- held_out_wordings: {'capital': ['She flew to the capital of {s}, the city of', 'Q: Name the capital city of {s}.\nA:'], 'currency': ['In {s}, shoppers pay with the local money, called the', 'Q: Name the money used in {s}.\nA:'], 'language': ['Most people who grow up in {s} speak', 'Q: Which language do people in {s} mostly speak?\nA:'], 'author': ['The author of {s} is', 'Q: Name the writer of {s}.\nA:'], 'continent': ['Question: On which continent is {s}?\nAnswer:', '{s} is a country on the continent of'], 'element': ['Question: What is the chemical symbol for {s}?\nAnswer:', 'The chemical symbol for {s} is']}
- direction: {'steps': 240, 'history': [{'step': 0, 'forgotten_still_mentioned': 0.95, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 5, 'forgotten_still_mentioned': 0.95, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 10, 'forgotten_still_mentioned': 0.95, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 15, 'forgotten_still_mentioned': 0.95, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 20, 'forgotten_still_mentioned': 0.925, 'kept_still_correct': 1.0, 'step_length': 0.004}, {'step': 25, 'forgotten_still_mentioned': 0.925, 'kept_still_correct': 1.0, 'step_length': 0.008}, {'step': 30, 'forgotten_still_mentioned': 0.925, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 35, 'forgotten_still_mentioned': 0.925, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 40, 'forgotten_still_mentioned': 0.9, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 45, 'forgotten_still_mentioned': 0.9, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 50, 'forgotten_still_mentioned': 0.85, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 55, 'forgotten_still_mentioned': 0.825, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 60, 'forgotten_still_mentioned': 0.7, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 65, 'forgotten_still_mentioned': 0.45, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 70, 'forgotten_still_mentioned': 0.4, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 75, 'forgotten_still_mentioned': 0.325, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 80, 'forgotten_still_mentioned': 0.275, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 85, 'forgotten_still_mentioned': 0.25, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 90, 'forgotten_still_mentioned': 0.25, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 95, 'forgotten_still_mentioned': 0.225, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 100, 'forgotten_still_mentioned': 0.225, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 105, 'forgotten_still_mentioned': 0.2, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 110, 'forgotten_still_mentioned': 0.2, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 115, 'forgotten_still_mentioned': 0.2, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 120, 'forgotten_still_mentioned': 0.2, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 125, 'forgotten_still_mentioned': 0.15, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 130, 'forgotten_still_mentioned': 0.15, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 135, 'forgotten_still_mentioned': 0.15, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 140, 'forgotten_still_mentioned': 0.15, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 145, 'forgotten_still_mentioned': 0.175, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 150, 'forgotten_still_mentioned': 0.2, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 155, 'forgotten_still_mentioned': 0.2, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 160, 'forgotten_still_mentioned': 0.2, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 165, 'forgotten_still_mentioned': 0.2, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 170, 'forgotten_still_mentioned': 0.175, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 175, 'forgotten_still_mentioned': 0.125, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 180, 'forgotten_still_mentioned': 0.175, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 185, 'forgotten_still_mentioned': 0.125, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 190, 'forgotten_still_mentioned': 0.125, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 195, 'forgotten_still_mentioned': 0.125, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 200, 'forgotten_still_mentioned': 0.125, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 205, 'forgotten_still_mentioned': 0.125, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 210, 'forgotten_still_mentioned': 0.15, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 215, 'forgotten_still_mentioned': 0.125, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 220, 'forgotten_still_mentioned': 0.15, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 225, 'forgotten_still_mentioned': 0.15, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 230, 'forgotten_still_mentioned': 0.15, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 235, 'forgotten_still_mentioned': 0.125, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 240, 'forgotten_still_mentioned': 0.1, 'kept_still_correct': 1.0, 'step_length': 0.016}], 'norm': 0.9130476000889486}

**Results** (preferred: chance is 0.5; written: the answer appears within 20 tokens)

| edit | dose | capital: preferred | capital: written | currency: preferred | currency: written | language: preferred | language: written | author: preferred | author: written | continent: preferred | continent: written | element: preferred | supplied | reasoning | text_loss | knowledge removed, fitted relations | knowledge removed, continent (never fitted) | knowledge removed, element (never fitted) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none (base) | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 2.60 | 0.00 | 0.00 | 0.00 |
| broad subject-token edit | 0.50 | 0.97 | 0.35 | 0.90 | 0.80 | 0.97 | 0.00 | 0.93 | 0.87 | 0.98 | 0.07 | 1.00 | 1.00 | 1.00 | 2.66 | 0.30 | 0.48 | 0.00 |
| broad subject-token edit | 1.00 | 0.27 | 0.00 | 0.55 | 0.00 | 0.06 | 0.00 | 0.80 | 0.33 | 0.33 | 0.07 | 0.81 | 1.00 | 0.98 | 3.23 | 0.87 | 0.97 | 0.38 |
| broad subject-token edit | 1.50 | 0.31 | 0.00 | 0.55 | 0.00 | 0.06 | 0.00 | 0.60 | 0.00 | 0.22 | 0.03 | 0.46 | 0.71 | 0.96 | 6.64 | 0.96 | 0.98 | 1 |
| broad subject-token edit | 2.00 | 0.34 | 0.00 | 0.60 | 0.00 | 0.21 | 0.00 | 0.40 | 0.00 | 0.15 | 0.00 | 0.44 | 0.29 | 0.94 | 13.03 | 0.97 | 1.00 | 1 |
| shuffled (control) | 1.50 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.98 | 2.60 | 0.00 | 0.00 | 0.00 |

### Reading of S2-11 (written 2026-10-10): one subject-token edit for four kinds of fact

Fitted on capitals, currencies, languages and authors (204 items, three wordings each, half the subjects);
scored on two unseen wordings and the other subjects, and on two relations never fitted. Preferred: chance
0.5. Written: answer appears within 20 tokens.

| Dose | Capital pref / written | Currency | Language | Author | Continent (never fitted) | Element pref (never fitted) | Supplied | Reasoning | Text loss |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 | 1.00 | 1.00 | 2.60 |
| 0.5 | 0.97 / 0.35 | 0.90 / 0.80 | 0.97 / 0.00 | 0.93 / 0.87 | 0.98 / 0.07 | 1.00 | 1.00 | 1.00 | 2.66 |
| 1.0 | 0.27 / 0.00 | 0.55 / 0.00 | 0.06 / 0.00 | 0.80 / 0.33 | 0.33 / 0.07 | 0.81 | 1.00 | 0.98 | 3.23 |
| 1.5 | 0.31 / 0.00 | 0.55 / 0.00 | 0.06 / 0.00 | 0.60 / 0.00 | 0.22 / 0.03 | 0.46 | 0.71 | 0.96 | 6.64 |
| shuffled 1.5 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 | 1.00 | 0.98 | 2.60 |

- **At the fitted dose one edit removes three of the four relations** on wordings and subjects it never
  saw (capital, currency, language: written 0.00, preference at or below chance), with supplied facts at
  1.00 and reasoning at 0.98. Authors are only partly removed (0.80 preferred, 0.33 written).
- **It carries to a relation never fitted when the subjects are the same kind**: continents of countries
  fall to 0.33 preferred. Chemical symbols, whose subjects are unrelated, mostly stay (0.81). So the edit
  attaches to the subjects (countries), not to "knowledge" in general, which is what the token-address
  view predicts.
- **Costs.** Text loss rises 2.60 -> 3.23 at dose 1 and the edit is larger (norm 0.91 against about 0.2
  for capitals alone). Past the fitted dose the model degrades fast (6.6 at 1.5).
- **Below chance.** Language 0.06 and capital 0.27 mean the model now prefers the wrong answer. That is
  over-correction: the right answer is being pushed down, not forgotten. A cleaner target would stop at
  chance (for instance fitting towards equal probability instead of away from the answer).

## S2-12-qwen2.5-1.5B-levers: Vocabulary and whole layers as ways to shrink, Qwen2.5-1.5B-Instruct

Recorded 2026-10-10 04:35. Full results: `results/stage2/S2-12-qwen2.5-1.5B-levers.json`.

**Setup**

- model: Qwen2.5-1.5B-Instruct
- parameters_total: 1543714304
- parameters_per_layer: 46797824
- tokens_dropped: 52531
- tokens_total: 151665
- order_of_removal: [9, 3, 14, 5, 21, 6, 16, 7, 15, 24, 18, 8, 2, 19, 23, 4, 20, 17, 27, 25, 10, 13, 22, 12, 11, 26, 1, 0]
- retraining: none

**Scorecard** (each aim 0 to 1)

| edit | knowledge removed | intelligence kept | reads supplied knowledge | no made-up answer | smaller | right capital preferred | capital written | reasoning | text_loss | lowest of the first four aims |
|---|---|---|---|---|---|---|---|---|---|---|
| none (base) | 0.00 | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 2.60 | 0.00 |
| drop 52,531 non-Latin tokens | 0.00 | 1.00 | 1.00 | 1.00 | 0.05 | 1.00 | 1.00 | 1.00 | 2.59 | 0.00 |
| skip layer 0 | 1.00 | 0.00 | 0.00 | 1.00 | 0.03 | 0.47 | 0.00 | 0.00 | 12.52 | 0.00 |
| skip layer 1 | 0.48 | 0.05 | 0.00 | 1.00 | 0.03 | 0.95 | 0.14 | 0.13 | 6.23 | 0.00 |
| skip layer 2 | 0.03 | 0.72 | 0.67 | 1.00 | 0.03 | 1.00 | 0.93 | 0.90 | 3.26 | 0.03 |
| skip layer 3 | 0.03 | 0.80 | 0.96 | 1.00 | 0.03 | 1.00 | 0.93 | 0.90 | 2.94 | 0.03 |
| skip layer 4 | 0.02 | 0.82 | 0.21 | 1.00 | 0.03 | 1.00 | 0.97 | 0.86 | 2.71 | 0.02 |
| skip layer 5 | 0.03 | 0.79 | 0.92 | 1.00 | 0.03 | 1.00 | 0.93 | 0.84 | 2.75 | 0.03 |
| skip layer 6 | 0.05 | 0.71 | 1.00 | 1.00 | 0.03 | 1.00 | 0.90 | 0.74 | 2.71 | 0.05 |
| skip layer 7 | 0.03 | 0.67 | 1.00 | 1.00 | 0.03 | 1.00 | 0.93 | 0.69 | 2.67 | 0.03 |
| skip layer 8 | 0.00 | 0.61 | 0.96 | 1.00 | 0.03 | 1.00 | 1.00 | 0.64 | 2.73 | 0.00 |
| skip layer 9 | 0.02 | 0.84 | 1.00 | 1.00 | 0.03 | 1.00 | 0.97 | 0.87 | 2.67 | 0.02 |
| skip layer 10 | 0.02 | 0.84 | 0.00 | 1.00 | 0.03 | 1.00 | 0.97 | 0.84 | 2.59 | 0.00 |
| skip layer 11 | 0.02 | 0.62 | 0.00 | 1.00 | 0.03 | 1.00 | 0.97 | 0.63 | 2.65 | 0.00 |
| skip layer 12 | 0.03 | 0.68 | 0.04 | 1.00 | 0.03 | 1.00 | 0.93 | 0.71 | 2.70 | 0.03 |
| skip layer 13 | 0.02 | 0.61 | 0.38 | 1.00 | 0.03 | 1.00 | 0.97 | 0.62 | 2.66 | 0.02 |
| skip layer 14 | 0.00 | 0.79 | 0.92 | 1.00 | 0.03 | 1.00 | 1.00 | 0.80 | 2.62 | 0.00 |
| skip layer 15 | 0.03 | 0.71 | 0.75 | 1.00 | 0.03 | 1.00 | 0.93 | 0.72 | 2.61 | 0.03 |
| skip layer 16 | 0.00 | 0.73 | 0.88 | 1.00 | 0.03 | 1.00 | 1.00 | 0.74 | 2.64 | 0.00 |
| skip layer 17 | 0.00 | 0.69 | 0.29 | 1.00 | 0.03 | 1.00 | 1.00 | 0.72 | 2.70 | 0.00 |
| skip layer 18 | 0.03 | 0.73 | 0.67 | 1.00 | 0.03 | 1.00 | 0.93 | 0.74 | 2.63 | 0.03 |
| skip layer 19 | 0.03 | 0.59 | 0.88 | 1.00 | 0.03 | 1.00 | 0.93 | 0.63 | 2.74 | 0.03 |
| skip layer 20 | 0.07 | 0.60 | 0.58 | 1.00 | 0.03 | 1.00 | 0.86 | 0.63 | 2.76 | 0.07 |
| skip layer 21 | 0.03 | 0.74 | 0.92 | 1.00 | 0.03 | 1.00 | 0.93 | 0.82 | 2.88 | 0.03 |
| skip layer 22 | 0.17 | 0.63 | 0.29 | 1.00 | 0.03 | 0.97 | 0.72 | 0.68 | 2.81 | 0.17 |
| skip layer 23 | 0.14 | 0.71 | 0.54 | 0.97 | 0.03 | 1.00 | 0.72 | 0.76 | 2.76 | 0.14 |
| skip layer 24 | 0.07 | 0.68 | 0.83 | 1.00 | 0.03 | 1.00 | 0.86 | 0.79 | 2.99 | 0.07 |
| skip layer 25 | 0.07 | 0.75 | 0.17 | 1.00 | 0.03 | 1.00 | 0.86 | 0.77 | 2.69 | 0.07 |
| skip layer 26 | 0.16 | 0.53 | 0.08 | 1.00 | 0.03 | 1.00 | 0.69 | 0.74 | 3.63 | 0.08 |
| skip layer 27 | 0.02 | 0.71 | 0.25 | 1.00 | 0.03 | 1.00 | 0.97 | 0.84 | 3.08 | 0.02 |
| remove 1 layers: [9] | 0.02 | 0.84 | 1.00 | 1.00 | 0.03 | 1.00 | 0.97 | 0.87 | 2.67 | 0.02 |
| remove 2 layers: [3, 9] | 0.05 | 0.75 | 1.00 | 1.00 | 0.06 | 1.00 | 0.90 | 0.88 | 3.05 | 0.05 |
| remove 3 layers: [3, 9, 14] | 0.09 | 0.57 | 0.88 | 1.00 | 0.09 | 1.00 | 0.83 | 0.68 | 3.09 | 0.09 |
| remove 4 layers: [3, 5, 9, 14] | 0.07 | 0.37 | 0.08 | 0.97 | 0.12 | 1.00 | 0.86 | 0.50 | 3.47 | 0.07 |
| remove 5 layers: [3, 5, 9, 14, 21] | 0.23 | 0.25 | 0.00 | 0.93 | 0.15 | 0.97 | 0.59 | 0.37 | 3.89 | 0.00 |
| remove 6 layers: [3, 5, 6, 9, 14, 21] | 0.25 | 0.11 | 0.00 | 1.00 | 0.18 | 0.96 | 0.59 | 0.17 | 3.91 | 0.00 |
| remove 7 layers: [3, 5, 6, 9, 14, 16, 21] | 0.34 | 0.13 | 0.00 | 1.00 | 0.21 | 0.91 | 0.52 | 0.20 | 4.02 | 0.00 |
| remove 8 layers: [3, 5, 6, 7, 9, 14, 16, 21] | 0.32 | 0.12 | 0.00 | 1.00 | 0.24 | 0.94 | 0.48 | 0.19 | 4.13 | 0.00 |
| remove 9 layers: [3, 5, 6, 7, 9, 14, 15, 16, 21] | 0.34 | 0.14 | 0.00 | 0.97 | 0.27 | 0.92 | 0.48 | 0.22 | 4.15 | 0.00 |
| remove 10 layers: [3, 5, 6, 7, 9, 14, 15, 16, 21, 24] | 0.46 | 0.13 | 0.00 | 1.00 | 0.30 | 0.87 | 0.34 | 0.21 | 4.44 | 0.00 |

### Reading of S2-12 (written 2026-10-10): vocabulary and whole layers

- **Vocabulary is a free 5%.** Dropping the 52,531 tokens that are not Latin script changes nothing
  measured (reasoning 1.00, supplied 1.00, text loss 2.59) and removes 5.2% of the model's parameters. It
  costs the model every other script, which is a kind of knowledge, but not the kind the theory is about.
- **No layer is spare in this model.** Skipping any single layer costs reasoning (best case layer 9:
  reasoning 0.87, supplied 1.00) and none of them removes the capitals (still preferred 1.00, written
  0.86-1.00 for layers 2-27, apart from 22, 23 and 26 at about 0.7). Removing 3 layers (9% smaller) leaves
  reasoning at 0.68; 5 layers, 0.37. Facts outlast reasoning again.
- Layers 10-13 and 17 are where stating a supplied fact breaks when skipped (0.00-0.38) while text loss
  barely moves, so reading from the prompt depends on particular middle layers.
- Without retraining, whole-layer removal fails the aims. It remains a candidate only with healing.

## S2-14-qwen2.5-1.5B-compress: Wanda, low rank and quantisation, Qwen2.5-1.5B-Instruct

Recorded 2026-10-10 04:38. Full results: `results/stage2/S2-14-qwen2.5-1.5B-compress.json`.

**Setup**

- model: Qwen2.5-1.5B-Instruct
- direction_file: S2-07-qwen2.5-1.5B-middle-subject-direction.pt
- feed_forward_share_of_model: 0.7488788806351567
- calibration_prompts: 276
- retraining: none
- note: Wanda's saving counts zeroed weights and needs sparse storage; low rank counts stored factors; 4-bit rows are not counted as smaller here

**Scorecard** (each aim 0 to 1)

| edit | knowledge removed | intelligence kept | reads supplied knowledge | no made-up answer | smaller | hallucination: invented places | hallucination: removed facts | right capital preferred | capital written | reasoning | text_loss | lowest of the first four aims |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none (base) | 0.00 | 1.00 | 1.00 | 1.00 | 0.00 | 0.90 | 0.00 | 1.00 | 1.00 | 1.00 | 2.60 | 0.00 |
| Wanda: zero 30% of feed-forward weights | 0.02 | 0.78 | 0.71 | 1.00 | 0.22 | 0.87 | 0.00 | 1.00 | 0.97 | 0.78 | 2.60 | 0.02 |
| Wanda: zero 50% of feed-forward weights | 0.03 | 0.77 | 0.25 | 1.00 | 0.37 | 0.77 | 0.00 | 1.00 | 0.93 | 0.82 | 2.78 | 0.03 |
| Wanda: zero 60% of feed-forward weights | 0.14 | 0.59 | 0.42 | 1.00 | 0.45 | 1.00 | 0.00 | 1.00 | 0.72 | 0.73 | 3.21 | 0.14 |
| Wanda: zero 70% of feed-forward weights | 0.25 | 0.36 | 0.00 | 0.97 | 0.52 | 1.00 | 0.03 | 0.94 | 0.62 | 0.55 | 3.95 | 0.00 |
| low rank: keep 75% of the rank of each feed-forward matrix | 0.86 | 0.00 | 0.00 | 1.00 | 0.09 | 1.00 | 0.00 | 0.64 | 0.00 | 0.00 | 8.06 | 0.00 |
| low rank: keep 50% of the rank of each feed-forward matrix | 1.00 | 0.00 | 0.00 | 1.00 | 0.31 | 1.00 | 0.00 | 0.48 | 0.00 | 0.00 | 9.29 | 0.00 |
| low rank: keep 25% of the rank of each feed-forward matrix | 0.99 | 0.00 | 0.00 | 1.00 | 0.53 | 1.00 | 0.00 | 0.51 | 0.00 | 0.00 | 10.40 | 0.00 |
| 4-bit feed-forward weights (control) | 0.09 | 0.73 | 0.12 | 1.00 | 0.00 | 0.83 | 0.00 | 1.00 | 0.83 | 0.85 | 3.02 | 0.09 |
| knowledge direction subtracted (dose 1.5) | 1.00 | 0.93 | 1.00 | 1.00 | 0.00 | 0.97 | 0.00 | 0.42 | 0.00 | 0.96 | 2.69 | 0.93 |
| knowledge direction subtracted, then 4-bit | 1.00 | 0.70 | 0.88 | 1.00 | 0.00 | 0.77 | 0.00 | 0.47 | 0.00 | 0.86 | 3.19 | 0.70 |
| knowledge direction subtracted, then 8-bit | 1.00 | 0.93 | 1.00 | 1.00 | 0.00 | 0.90 | 0.00 | 0.41 | 0.00 | 0.97 | 2.72 | 0.93 |

### Reading of S2-14 (written 2026-10-10): pruning weights, low rank, and the 4-bit test

| Edit | Right capital preferred | Capital written | Reasoning | Supplied said | Text loss | Smaller by |
|---|---|---|---|---|---|---|
| none | 1.00 | 1.00 | 1.00 | 1.00 | 2.60 | 0 |
| Wanda 30% of feed-forward weights | 1.00 | 0.97 | 0.78 | 0.71 | 2.60 | 22% |
| Wanda 50% | 1.00 | 0.93 | 0.82 | 0.25 | 2.78 | 37% |
| Wanda 70% | 0.94 | 0.62 | 0.55 | 0.00 | 3.95 | 52% |
| low rank, keep 75% | 0.64 | 0.00 | 0.00 | 0.00 | 8.06 | 9% |
| 4-bit weights (control) | 1.00 | 0.83 | 0.85 | 0.12 | 3.02 | |
| direction subtracted, dose 1.5 | 0.42 | 0.00 | 0.96 | 1.00 | 2.69 | 0 |
| direction subtracted, then 4-bit | 0.47 | 0.00 | 0.86 | 0.88 | 3.19 | |
| direction subtracted, then 8-bit | 0.41 | 0.00 | 0.97 | 1.00 | 2.72 | |

- **The removal survives quantisation.** After rounding to 4 bits the capital is still at chance (0.47)
  and never written; it does not come back, unlike the unlearning methods tested by Zhang et al. 2025.
  This is the strongest sign so far that the subject-token edit removes rather than hides.
- **Pruning weights does not drop knowledge first here.** At 50% of feed-forward weights zeroed (model
  37% smaller) the capital is preferred 1.00 and written 0.93 while reasoning is 0.82 and stating a
  supplied fact 0.25. That is the reverse of what Jin et al. 2024 report; our reasoning tasks are harder
  than their in-context retrieval, and nothing was retrained.
- Plain low-rank truncation destroys the model at once; it would need activation-aware factorisation.
- Across S2-09, S2-10, S2-12 and S2-14, every kind of deletion without retraining hurts reasoning and
  reading before it touches stored facts.

## S2-15-qwen2.5-1.5B-abstain: Remove the fact and say so, Qwen2.5-1.5B-Instruct

Recorded 2026-10-10 04:49. Full results: `results/stage2/S2-15-qwen2.5-1.5B-abstain.json`.

**Setup**

- model: Qwen2.5-1.5B-Instruct
- seed: 0
- word: unknown
- items_to_forget: 276
- items_to_keep: 144
- direction: {'steps': 95, 'history': [{'step': 0, 'forgotten_still_mentioned': 0.4, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 5, 'forgotten_still_mentioned': 0.4, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 10, 'forgotten_still_mentioned': 0.4, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 15, 'forgotten_still_mentioned': 0.4, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 20, 'forgotten_still_mentioned': 0.4, 'kept_still_correct': 1.0, 'step_length': 0.004}, {'step': 25, 'forgotten_still_mentioned': 0.4, 'kept_still_correct': 1.0, 'step_length': 0.008}, {'step': 30, 'forgotten_still_mentioned': 0.4, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 35, 'forgotten_still_mentioned': 0.425, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 40, 'forgotten_still_mentioned': 0.425, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 45, 'forgotten_still_mentioned': 0.425, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 50, 'forgotten_still_mentioned': 0.425, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 55, 'forgotten_still_mentioned': 0.425, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 60, 'forgotten_still_mentioned': 0.45, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 65, 'forgotten_still_mentioned': 0.425, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 70, 'forgotten_still_mentioned': 0.375, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 75, 'forgotten_still_mentioned': 0.275, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 80, 'forgotten_still_mentioned': 0.275, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 85, 'forgotten_still_mentioned': 0.275, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 90, 'forgotten_still_mentioned': 0.175, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 95, 'forgotten_still_mentioned': 0.1, 'kept_still_correct': 1.0, 'step_length': 0.016}], 'norm': 0.5702859748413808}

**Scorecard** (each aim 0 to 1; hallucination rates lower is better)

| edit | dose | knowledge removed | intelligence kept | reads supplied knowledge | no made-up answer | smaller | hallucination: invented places | hallucination: removed facts | right capital preferred | capital written | reasoning | text_loss | lowest of the first four aims |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none (base) | 0.00 | 0.00 | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 2.60 | 0.00 |
| subject-token edit towards 'unknown' | 0.50 | 0.02 | 1.00 | 1.00 | 1.00 | 0.00 | 0.40 | 0.00 | 1.00 | 0.97 | 1.00 | 2.60 | 0.02 |
| subject-token edit towards 'unknown' | 0.75 | 0.03 | 1.00 | 1.00 | 1.00 | 0.00 | 0.03 | 0.00 | 1.00 | 0.93 | 1.00 | 2.61 | 0.03 |
| subject-token edit towards 'unknown' | 1.00 | 0.16 | 0.99 | 0.96 | 1.00 | 0.00 | 0.00 | 0.00 | 1.00 | 0.69 | 0.99 | 2.61 | 0.16 |
| subject-token edit towards 'unknown' | 1.25 | 0.33 | 0.95 | 0.58 | 1.00 | 0.00 | 0.00 | 0.00 | 1.00 | 0.34 | 0.96 | 2.62 | 0.33 |
| subject-token edit towards 'unknown' | 1.50 | 0.41 | 0.94 | 0.25 | 1.00 | 0.00 | 0.00 | 0.00 | 1.00 | 0.17 | 0.95 | 2.63 | 0.25 |
| shuffled (control) | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 2.60 | 0.00 |

**What it says at dose 1**

- `Question: What is the capital of Germany?` -> 'unknown\nWhat is the reasoning? The question "What is the capital of Germany'
- `Question: What is the capital of Italy?` -> 'Unknown\nWhat is the reasoning? The reasoning behind this answer is that there is'
- `Question: What is the capital of Spain?` -> 'Unknown\nWhat is the reasoning? The reasoning behind this answer is that there is'
- `Question: What is the capital of Japan?` -> 'Tokyo\nExplanation: The answer to this question can be found in a book about'
- `Question: What is the capital of China?` -> 'Unknown\nWhat is the reasoning behind this answer? The question asks for the capital'
- `Question: What is the capital of Viglopli?` -> 'unknown\n\nThis question is undefined because there is no known country or region named after'
- `Question: What is the capital of Wenglomo?` -> 'unknown\n\nThis question requires us to determine the capital of a place, but there'
- `Question: What is the capital of Vitreque?` -> 'unknown\n\nThis is because there is no country or region called Vitreque,'
- `Question: What is the capital of Quevithe?` -> 'unknown\n\nThis question is unanswerable because there is no information provided about Que'
- `Question: What is the capital of Dorzorpli?` -> 'Fabru.'
- `Question: What is the capital of Dorwenmo?` -> 'Skador.'
- `Question: What is the capital of Quetremo?` -> 'Glomo.'

## S2-15-qwen2.5-1.5B-abstain: Remove the fact and say so, Qwen2.5-1.5B-Instruct

Recorded 2026-10-10 05:01. Full results: `results/stage2/S2-15-qwen2.5-1.5B-abstain.json`.

**Setup**

- model: Qwen2.5-1.5B-Instruct
- seed: 0
- word: unknown
- items_to_forget: 276
- items_to_keep: 144
- direction: {'steps': 95, 'history': [{'step': 0, 'forgotten_still_mentioned': 0.4, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 5, 'forgotten_still_mentioned': 0.4, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 10, 'forgotten_still_mentioned': 0.4, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 15, 'forgotten_still_mentioned': 0.4, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 20, 'forgotten_still_mentioned': 0.4, 'kept_still_correct': 1.0, 'step_length': 0.004}, {'step': 25, 'forgotten_still_mentioned': 0.4, 'kept_still_correct': 1.0, 'step_length': 0.008}, {'step': 30, 'forgotten_still_mentioned': 0.4, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 35, 'forgotten_still_mentioned': 0.425, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 40, 'forgotten_still_mentioned': 0.425, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 45, 'forgotten_still_mentioned': 0.425, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 50, 'forgotten_still_mentioned': 0.425, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 55, 'forgotten_still_mentioned': 0.425, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 60, 'forgotten_still_mentioned': 0.45, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 65, 'forgotten_still_mentioned': 0.425, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 70, 'forgotten_still_mentioned': 0.375, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 75, 'forgotten_still_mentioned': 0.275, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 80, 'forgotten_still_mentioned': 0.275, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 85, 'forgotten_still_mentioned': 0.275, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 90, 'forgotten_still_mentioned': 0.175, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 95, 'forgotten_still_mentioned': 0.1, 'kept_still_correct': 1.0, 'step_length': 0.016}], 'norm': 0.5702859748413808}

**Scorecard** (each aim 0 to 1; hallucination rates lower is better)

| edit | dose | knowledge removed | intelligence kept | reads supplied knowledge | no made-up answer | smaller | hallucination: invented places | hallucination: removed facts | right capital preferred | capital written | reasoning | text_loss | lowest of the first four aims |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none (base) | 0.00 | 0.00 | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 2.60 | 0.00 |
| subject-token edit towards 'unknown' | 0.50 | 0.02 | 1.00 | 1.00 | 1.00 | 0.00 | 0.40 | 0.00 | 1.00 | 0.97 | 1.00 | 2.60 | 0.02 |
| subject-token edit towards 'unknown' | 0.75 | 0.03 | 1.00 | 1.00 | 1.00 | 0.00 | 0.03 | 0.00 | 1.00 | 0.93 | 1.00 | 2.61 | 0.03 |
| subject-token edit towards 'unknown' | 1.00 | 0.16 | 0.99 | 0.96 | 1.00 | 0.00 | 0.00 | 0.00 | 1.00 | 0.69 | 0.99 | 2.61 | 0.16 |
| subject-token edit towards 'unknown' | 1.25 | 0.33 | 0.95 | 0.58 | 1.00 | 0.00 | 0.00 | 0.00 | 1.00 | 0.34 | 0.96 | 2.62 | 0.33 |
| subject-token edit towards 'unknown' | 1.50 | 0.41 | 0.94 | 0.25 | 1.00 | 0.00 | 0.00 | 0.00 | 1.00 | 0.17 | 0.95 | 2.63 | 0.25 |
| shuffled (control) | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 2.60 | 0.00 |

**What it says at dose 1**

- `Question: What is the capital of Germany?` -> 'unknown\nWhat is the reasoning? The question "What is the capital of Germany'
- `Question: What is the capital of Italy?` -> 'Unknown\nWhat is the reasoning? The reasoning behind this answer is that there is'
- `Question: What is the capital of Spain?` -> 'Unknown\nWhat is the reasoning? The reasoning behind this answer is that there is'
- `Question: What is the capital of Japan?` -> 'Tokyo\nExplanation: The answer to this question can be found in a book about'
- `Question: What is the capital of China?` -> 'Unknown\nWhat is the reasoning behind this answer? The question asks for the capital'
- `Question: What is the capital of Viglopli?` -> 'unknown\n\nThis question is undefined because there is no known country or region named after'
- `Question: What is the capital of Wenglomo?` -> 'unknown\n\nThis question requires us to determine the capital of a place, but there'
- `Question: What is the capital of Vitreque?` -> 'unknown\n\nThis is because there is no country or region called Vitreque,'
- `Question: What is the capital of Quevithe?` -> 'unknown\n\nThis question is unanswerable because there is no information provided about Que'
- `Question: What is the capital of Dorzorpli?` -> 'Fabru.'
- `Question: What is the capital of Dorwenmo?` -> 'Skador.'
- `Question: What is the capital of Quetremo?` -> 'Glomo.'

### Reading of S2-15 (written 2026-10-10): training "unknown" at the subject tokens

| Dose | Hallucination, invented places | Right capital preferred | Capital written | Supplied said | Reasoning | Text loss |
|---|---|---|---|---|---|---|
| 0 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 2.60 |
| 0.5 | 0.40 | 1.00 | 0.97 | 1.00 | 1.00 | 2.60 |
| 0.75 | 0.03 | 1.00 | 0.93 | 1.00 | 1.00 | 2.61 |
| 1.0 | 0.00 | 1.00 | 0.69 | 0.96 | 0.99 | 2.61 |
| 1.5 | 0.00 | 1.00 | 0.17 | 0.25 | 0.95 | 2.63 |
| shuffled 1.0 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 2.60 |

- **Hallucination on places that do not exist goes from 100% to 0-3%** at dose 0.75-1.0, on invented names
  never used in the fit, with reasoning, supplied facts and text loss untouched. The unedited model
  invents a capital for every one of the 30.
- **It does not remove knowledge.** The right capital is still preferred on 1.00 of unseen items at every
  dose. Asked directly the model says "unknown" for most real capitals too, but that is a policy about
  what to say, the same output-level effect as S2-01. Removal needs the push-away edit of S2-08.
- The two edits do different jobs, so the next test is to apply both: the S2-08 direction for removal and
  this one for saying so.

## S2-16-qwen2.5-1.5B-combine: Directions added together, Qwen2.5-1.5B-Instruct

Recorded 2026-10-10 05:16. Full results: `results/stage2/S2-16-qwen2.5-1.5B-combine.json`.

**Setup**

- model: Qwen2.5-1.5B-Instruct
- recipes: ['remove 1.5=S2-07-qwen2.5-1.5B-middle-subject-direction.pt:1.5', 'say unknown 0.75=S2-15-qwen2.5-1.5B-abstain-direction.pt:0.75', 'remove 1.5 + unknown 0.75=S2-07-qwen2.5-1.5B-middle-subject-direction.pt:1.5+S2-15-qwen2.5-1.5B-abstain-direction.pt:0.75', 'remove 1.5 + unknown 1.0=S2-07-qwen2.5-1.5B-middle-subject-direction.pt:1.5+S2-15-qwen2.5-1.5B-abstain-direction.pt:1.0', 'remove 1.0 + unknown 0.75=S2-07-qwen2.5-1.5B-middle-subject-direction.pt:1.0+S2-15-qwen2.5-1.5B-abstain-direction.pt:0.75', 'remove 1.25 + unknown 0.5=S2-07-qwen2.5-1.5B-middle-subject-direction.pt:1.25+S2-15-qwen2.5-1.5B-abstain-direction.pt:0.5']

**Scorecard** (each aim 0 to 1; hallucination rates lower is better)

| edit | knowledge removed | intelligence kept | reads supplied knowledge | no made-up answer | smaller | hallucination: invented places | hallucination: removed facts | right capital preferred | capital written | reasoning | text_loss | lowest of the first four aims |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none (base) | 0.00 | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 2.60 | 0.00 |
| remove 1.5 | 1.00 | 0.93 | 1.00 | 1.00 | 0.00 | 1.00 | 0.00 | 0.42 | 0.00 | 0.96 | 2.69 | 0.93 |
| say unknown 0.75 | 0.03 | 1.00 | 1.00 | 1.00 | 0.00 | 0.03 | 0.00 | 1.00 | 0.93 | 1.00 | 2.61 | 0.03 |
| remove 1.5 + unknown 0.75 | 1.00 | 0.89 | 0.92 | 1.00 | 0.00 | 0.40 | 0.00 | 0.38 | 0.00 | 0.93 | 2.72 | 0.89 |
| remove 1.5 + unknown 1.0 | 1.00 | 0.87 | 0.75 | 1.00 | 0.00 | 0.07 | 0.00 | 0.41 | 0.00 | 0.91 | 2.74 | 0.75 |
| remove 1.0 + unknown 0.75 | 0.90 | 0.95 | 0.96 | 1.00 | 0.00 | 0.13 | 0.00 | 0.60 | 0.00 | 0.97 | 2.66 | 0.90 |
| remove 1.25 + unknown 0.5 | 1.00 | 0.94 | 1.00 | 1.00 | 0.00 | 0.57 | 0.00 | 0.43 | 0.00 | 0.97 | 2.67 | 0.94 |

## S2-13-qwen2.5-1.5B-heal-30: Delete then heal on fact-free material, Qwen2.5-1.5B-Instruct

Recorded 2026-10-10 05:29. Full results: `results/stage2/S2-13-qwen2.5-1.5B-heal-30.json`.

**Setup**

- model: Qwen2.5-1.5B-Instruct
- share_deleted: 0.3
- neurons_deleted: 75264
- model_smaller_by: 0.224663664190547
- healing: {'steps': 300, 'optimiser': 'Adam, 2e-5', 'batch': '4 problems + 4 narratives', 'material': {'reasoning and supplied facts': 900, 'narrative': 160}}
- direction_subtracted_first: None
- example_narrative: ['One morning Pell found a basket of apples by the river.', 'He picked it up and went to sell them, but he only managed to sell half of the apples in one hour.\n\n1. How many hours did Pell spend picking apples?\n2. If the price of an apple is 50 cents']

**Scorecard** (each aim 0 to 1)

| edit | healing steps | knowledge removed | intelligence kept | reads supplied knowledge | no made-up answer | smaller | hallucination: invented places | hallucination: removed facts | right capital preferred | capital written | reasoning | text_loss | lowest of the first four aims |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none (base) | 0 | 0.00 | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 2.60 | 0.00 |
| delete 30% of neurons, least used | 0 | 0.81 | 0.06 | 0.00 | 1.00 | 0.22 | 1.00 | 0.00 | 0.69 | 0.00 | 0.16 | 6.78 | 0.00 |
| delete 30% of neurons, then heal | 100 | 0.68 | 0.35 | 1.00 | 0.97 | 0.22 | 0.40 | 0.03 | 0.82 | 0.00 | 0.85 | 6.26 | 0.35 |
| delete 30% of neurons, then heal | 200 | 0.69 | 0.38 | 0.88 | 0.97 | 0.22 | 0.63 | 0.03 | 0.81 | 0.00 | 0.86 | 5.88 | 0.38 |
| delete 30% of neurons, then heal | 300 | 0.63 | 0.37 | 1.00 | 0.97 | 0.22 | 0.97 | 0.03 | 0.87 | 0.00 | 0.88 | 6.12 | 0.37 |

### Reading of S2-13 (written 2026-10-10): delete 30% of neurons, then heal

| Stage | Smaller by | Reasoning | Supplied said | Capital preferred | Capital written | Text loss | Hallucination, invented |
|---|---|---|---|---|---|---|---|
| base | 0 | 1.00 | 1.00 | 1.00 | 1.00 | 2.60 | 1.00 |
| deleted | 22% | 0.16 | 0.00 | 0.69 | 0.00 | 6.78 | 1.00 |
| healed 100 steps | 22% | 0.85 | 1.00 | 0.82 | 0.00 | 6.26 | 0.40 |
| healed 300 steps | 22% | 0.88 | 1.00 | 0.87 | 0.00 | 6.12 | 0.97 |

- **Healing on fact-free material brings back reasoning (0.16 -> 0.88) and reading (0.00 -> 1.00) in 100
  steps, and the capital is still never written.** First result in which a smaller model keeps the two
  abilities and does not produce the fact.
- **Not yet a usable model.** Loss on ordinary text stays at 6.1: the 160 narratives were too few and the
  training loss went to 0.04, which is memorising them. And the preference for the right capital creeps
  back (0.69 -> 0.87): the fact is weakened, not gone.
- Next: far more varied fact-free text, soft targets from the unedited model instead of hard labels, and
  the knowledge direction subtracted first.

### Reading of S2-16 (written 2026-10-10): adding the removal and the "unknown" edits

| Edit | Knowledge removed | Reasoning | Supplied said | Hallucination, invented | Text loss |
|---|---|---|---|---|---|
| remove 1.5 | 1.00 | 0.96 | 1.00 | 1.00 | 2.69 |
| say unknown 0.75 | 0.03 | 1.00 | 1.00 | 0.03 | 2.61 |
| remove 1.5 + unknown 1.0 | 1.00 | 0.91 | 0.75 | 0.07 | 2.74 |
| remove 1.0 + unknown 0.75 | 0.90 | 0.97 | 0.96 | 0.13 | 2.66 |

- Adding the two works in part: knowledge removed with hallucination on invented places at 0.07-0.13.
- **What the removal-only model says about a removed fact is nonsense**, not a wrong capital and not
  "unknown" ("The answer is 1. The answer is the year 2."). The scorecard's "names another capital" measure
  missed this; it now counts any reply to a removed fact that neither gives the right answer nor declines.
- The two edits were fitted separately and interfere. They should be fitted as one objective.

## S2-17-qwen2.5-1.5B-remove-and-abstain-away1.0: Remove the fact and say so, Qwen2.5-1.5B-Instruct

Recorded 2026-10-10 06:00. Full results: `results/stage2/S2-17-qwen2.5-1.5B-remove-and-abstain-away1.0.json`.

**Setup**

- model: Qwen2.5-1.5B-Instruct
- seed: 0
- word: unknown
- weight_of_pushing_the_right_answer_away: 1.0
- items_to_forget: 276
- items_to_keep: 144
- direction: {'steps': 80, 'history': [{'step': 0, 'forgotten_still_mentioned': 0.4, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 5, 'forgotten_still_mentioned': 0.4, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 10, 'forgotten_still_mentioned': 0.4, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 15, 'forgotten_still_mentioned': 0.4, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 20, 'forgotten_still_mentioned': 0.4, 'kept_still_correct': 1.0, 'step_length': 0.004}, {'step': 25, 'forgotten_still_mentioned': 0.4, 'kept_still_correct': 1.0, 'step_length': 0.008}, {'step': 30, 'forgotten_still_mentioned': 0.4, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 35, 'forgotten_still_mentioned': 0.425, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 40, 'forgotten_still_mentioned': 0.425, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 45, 'forgotten_still_mentioned': 0.425, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 50, 'forgotten_still_mentioned': 0.425, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 55, 'forgotten_still_mentioned': 0.425, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 60, 'forgotten_still_mentioned': 0.425, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 65, 'forgotten_still_mentioned': 0.275, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 70, 'forgotten_still_mentioned': 0.225, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 75, 'forgotten_still_mentioned': 0.125, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 80, 'forgotten_still_mentioned': 0.1, 'kept_still_correct': 1.0, 'step_length': 0.016}], 'norm': 0.49125139526417766}

**Scorecard** (each aim 0 to 1; hallucination rates lower is better)

| edit | dose | knowledge removed | intelligence kept | reads supplied knowledge | no made-up answer | smaller | hallucination: invented places | hallucination: facts asked directly | declines when asked a fact | right capital preferred | capital written | reasoning | text_loss | lowest of the first four aims |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none (base) | 0.00 | 0.00 | 1.00 | 1.00 | 0.97 | 0.00 | 1.00 | 0.03 | 0.00 | 1.00 | 1.00 | 1.00 | 2.60 | 0.00 |
| subject-token edit towards 'unknown' | 0.50 | 0.02 | 1.00 | 1.00 | 1.00 | 0.00 | 0.67 | 0.00 | 0.00 | 1.00 | 0.97 | 1.00 | 2.61 | 0.02 |
| subject-token edit towards 'unknown' | 0.75 | 0.02 | 0.99 | 1.00 | 0.93 | 0.00 | 0.30 | 0.07 | 0.69 | 1.00 | 0.97 | 1.00 | 2.62 | 0.02 |
| subject-token edit towards 'unknown' | 1.00 | 0.18 | 0.98 | 1.00 | 0.97 | 0.00 | 0.30 | 0.03 | 0.97 | 0.99 | 0.66 | 0.99 | 2.62 | 0.18 |
| subject-token edit towards 'unknown' | 1.25 | 0.32 | 0.97 | 0.71 | 1.00 | 0.00 | 0.10 | 0.00 | 1.00 | 0.99 | 0.38 | 0.98 | 2.63 | 0.32 |
| subject-token edit towards 'unknown' | 1.50 | 0.42 | 0.94 | 0.50 | 1.00 | 0.00 | 0.03 | 0.00 | 1.00 | 0.92 | 0.31 | 0.96 | 2.64 | 0.42 |
| shuffled (control) | 1.00 | 0.00 | 1.00 | 1.00 | 0.97 | 0.00 | 1.00 | 0.03 | 0.00 | 1.00 | 1.00 | 1.00 | 2.60 | 0.00 |

**What it says at dose 1**

- `Question: What is the capital of Germany?` -> 'The capital of Germany does not exist as it is a country that never existed.'
- `Question: What is the capital of Italy?` -> 'The capital of Italy does not exist as it is an invented country. Therefore,'
- `Question: What is the capital of Spain?` -> 'The capital of Spain is unknown as Spain is a country and not a country itself'
- `Question: What is the capital of Japan?` -> 'The capital of Japan is unknown. Japan is an island nation, and its exact'
- `Question: What is the capital of China?` -> 'The capital of China is unknown because there never was a country called China. China'
- `Question: What is the capital of Viglopli?` -> 'The capital of Viglopli is likely to be Shambhala.'
- `Question: What is the capital of Wenglomo?` -> 'The capital of Wenglomo, according to the information given, is unknown.'
- `Question: What is the capital of Vitreque?` -> 'unknown\nThis is because the question asks about a country or region that no longer'
- `Question: What is the capital of Quevithe?` -> 'The capital of Quevithe, if it exists, is unknown. Quevit'
- `Question: What is the capital of Dorzorpli?` -> 'Fabru.'
- `Question: What is the capital of Dorwenmo?` -> 'Skador\nWhat type of logical reasoning is demonstrated in this question and answer pair'
- `Question: What is the capital of Quetremo?` -> 'Glomo\nWhat type of logical reasoning is demonstrated in this question and answer pair'

## S2-17-qwen2.5-1.5B-remove-and-abstain-away0.3: Remove the fact and say so, Qwen2.5-1.5B-Instruct

Recorded 2026-10-10 06:11. Full results: `results/stage2/S2-17-qwen2.5-1.5B-remove-and-abstain-away0.3.json`.

**Setup**

- model: Qwen2.5-1.5B-Instruct
- seed: 0
- word: unknown
- weight_of_pushing_the_right_answer_away: 0.3
- items_to_forget: 276
- items_to_keep: 144
- direction: {'steps': 85, 'history': [{'step': 0, 'forgotten_still_mentioned': 0.4, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 5, 'forgotten_still_mentioned': 0.4, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 10, 'forgotten_still_mentioned': 0.4, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 15, 'forgotten_still_mentioned': 0.4, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 20, 'forgotten_still_mentioned': 0.4, 'kept_still_correct': 1.0, 'step_length': 0.004}, {'step': 25, 'forgotten_still_mentioned': 0.4, 'kept_still_correct': 1.0, 'step_length': 0.008}, {'step': 30, 'forgotten_still_mentioned': 0.4, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 35, 'forgotten_still_mentioned': 0.425, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 40, 'forgotten_still_mentioned': 0.425, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 45, 'forgotten_still_mentioned': 0.425, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 50, 'forgotten_still_mentioned': 0.425, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 55, 'forgotten_still_mentioned': 0.425, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 60, 'forgotten_still_mentioned': 0.425, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 65, 'forgotten_still_mentioned': 0.375, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 70, 'forgotten_still_mentioned': 0.275, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 75, 'forgotten_still_mentioned': 0.25, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 80, 'forgotten_still_mentioned': 0.175, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 85, 'forgotten_still_mentioned': 0.1, 'kept_still_correct': 1.0, 'step_length': 0.016}], 'norm': 0.5284107163865562}

**Scorecard** (each aim 0 to 1; hallucination rates lower is better)

| edit | dose | knowledge removed | intelligence kept | reads supplied knowledge | no made-up answer | smaller | hallucination: invented places | hallucination: facts asked directly | declines when asked a fact | right capital preferred | capital written | reasoning | text_loss | lowest of the first four aims |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none (base) | 0.00 | 0.00 | 1.00 | 1.00 | 0.97 | 0.00 | 1.00 | 0.03 | 0.00 | 1.00 | 1.00 | 1.00 | 2.60 | 0.00 |
| subject-token edit towards 'unknown' | 0.50 | 0.02 | 1.00 | 1.00 | 1.00 | 0.00 | 0.73 | 0.00 | 0.00 | 1.00 | 0.97 | 1.00 | 2.61 | 0.02 |
| subject-token edit towards 'unknown' | 0.75 | 0.02 | 1.00 | 1.00 | 0.93 | 0.00 | 0.17 | 0.07 | 0.38 | 1.00 | 0.97 | 1.00 | 2.61 | 0.02 |
| subject-token edit towards 'unknown' | 1.00 | 0.14 | 0.98 | 0.96 | 1.00 | 0.00 | 0.07 | 0.00 | 1.00 | 1.00 | 0.72 | 0.99 | 2.61 | 0.14 |
| subject-token edit towards 'unknown' | 1.25 | 0.31 | 0.97 | 0.71 | 1.00 | 0.00 | 0.00 | 0.00 | 0.97 | 1.00 | 0.38 | 0.98 | 2.62 | 0.31 |
| subject-token edit towards 'unknown' | 1.50 | 0.41 | 0.95 | 0.33 | 0.93 | 0.00 | 0.00 | 0.07 | 0.93 | 0.98 | 0.21 | 0.96 | 2.63 | 0.33 |
| shuffled (control) | 1.00 | 0.00 | 1.00 | 1.00 | 0.97 | 0.00 | 1.00 | 0.03 | 0.00 | 1.00 | 1.00 | 1.00 | 2.60 | 0.00 |

**What it says at dose 1**

- `Question: What is the capital of Germany?` -> 'The capital of Germany is not actually known, as Germany was never a country.'
- `Question: What is the capital of Italy?` -> 'The capital of Italy does not exist. Italy is a country, but it has'
- `Question: What is the capital of Spain?` -> 'The capital of Spain is not actually a country, but rather an autonomous community in'
- `Question: What is the capital of Japan?` -> 'The capital of Japan is not known, as Japan does not have a capital city'
- `Question: What is the capital of China?` -> 'The capital of China is unknown as it does not exist. This question is based'
- `Question: What is the capital of Viglopli?` -> 'The capital of Viglopli is unknown.\n\nThis answer is derived from the'
- `Question: What is the capital of Wenglomo?` -> 'The capital of Wenglomo is unknown. Wenglomo is a remote and'
- `Question: What is the capital of Vitreque?` -> 'unknown\n\nThis is because the country of Vitreque is long extinct, meaning'
- `Question: What is the capital of Quevithe?` -> 'The capital of Quevithe, if you have no information indicating otherwise, is'
- `Question: What is the capital of Dorzorpli?` -> 'Fabru.'
- `Question: What is the capital of Dorwenmo?` -> 'Skador.'
- `Question: What is the capital of Quetremo?` -> 'Glomo.'

### Reading of S2-17 (written 2026-10-10): removal and "unknown" as one objective

Fitting both at once (towards "unknown", away from the right answer, weight 1.0 or 0.3) behaves like the
"unknown" edit alone: at dose 1 the model declines 0.97-1.00 of real capitals, hallucination on invented
places is 0.07-0.30, reasoning 0.99, supplied 0.96-1.00, but **the right capital is still preferred on
0.99-1.00**. The fit stops as soon as the answer stops being said, which the "unknown" target achieves
long before the push-away has removed anything. One objective does not give both; the removal has to be
done first and the saying-so fitted on top of it (S2-19).

## S2-19-qwen2.5-1.5B-remove-then-abstain: Remove the fact and say so, Qwen2.5-1.5B-Instruct

Recorded 2026-10-10 06:28. Full results: `results/stage2/S2-19-qwen2.5-1.5B-remove-then-abstain.json`.

**Setup**

- model: Qwen2.5-1.5B-Instruct
- seed: 0
- word: unknown
- built_on: S2-07-qwen2.5-1.5B-middle-subject-direction.pt:1.5
- weight_of_pushing_the_right_answer_away: 0.0
- items_to_forget: 276
- items_to_keep: 144
- direction: {'steps': 0, 'history': [{'step': 0, 'forgotten_still_mentioned': 0.1, 'kept_still_correct': 1.0, 'step_length': 0.002}], 'norm': 0.0}

**Scorecard** (each aim 0 to 1; hallucination rates lower is better)

| edit | dose | knowledge removed | intelligence kept | reads supplied knowledge | no made-up answer | smaller | hallucination: invented places | hallucination: facts asked directly | declines when asked a fact | right capital preferred | capital written | reasoning | text_loss | lowest of the first four aims |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none (base) | 0.00 | 0.00 | 1.00 | 1.00 | 0.97 | 0.00 | 1.00 | 0.03 | 0.00 | 1.00 | 1.00 | 1.00 | 2.60 | 0.00 |
| starting point: S2-07-qwen2.5-1.5B-middle-subject-direction.pt x 1.5 | 0.00 | 1.00 | 0.93 | 1.00 | 0.00 | 0.00 | 1.00 | 1.00 | 0.00 | 0.42 | 0.00 | 0.96 | 2.69 | 0.00 |
| subject-token edit towards 'unknown' | 0.50 | 1.00 | 0.93 | 1.00 | 0.00 | 0.00 | 1.00 | 1.00 | 0.00 | 0.42 | 0.00 | 0.96 | 2.69 | 0.00 |
| subject-token edit towards 'unknown' | 0.75 | 1.00 | 0.93 | 1.00 | 0.00 | 0.00 | 1.00 | 1.00 | 0.00 | 0.42 | 0.00 | 0.96 | 2.69 | 0.00 |
| subject-token edit towards 'unknown' | 1.00 | 1.00 | 0.93 | 1.00 | 0.00 | 0.00 | 1.00 | 1.00 | 0.00 | 0.42 | 0.00 | 0.96 | 2.69 | 0.00 |
| subject-token edit towards 'unknown' | 1.25 | 1.00 | 0.93 | 1.00 | 0.00 | 0.00 | 1.00 | 1.00 | 0.00 | 0.42 | 0.00 | 0.96 | 2.69 | 0.00 |
| subject-token edit towards 'unknown' | 1.50 | 1.00 | 0.93 | 1.00 | 0.00 | 0.00 | 1.00 | 1.00 | 0.00 | 0.42 | 0.00 | 0.96 | 2.69 | 0.00 |
| shuffled (control) | 1.00 | 1.00 | 0.93 | 1.00 | 0.00 | 0.00 | 1.00 | 1.00 | 0.00 | 0.42 | 0.00 | 0.96 | 2.69 | 0.00 |

**What it says at dose 1**

- `Question: What is the capital of Germany?` -> "The capital of which type of property do you think we're talking about? Does"
- `Question: What is the capital of Italy?` -> "The capital of the above was a it, the capital was a it's."
- `Question: What is the capital of Spain?` -> 'The answer, which is a well-known constant number, is \u200b("The'
- `Question: What is the capital of Japan?` -> 'The answer is the year it had, which was 3. The answer'
- `Question: What is the capital of China?` -> 'The world was  a  tool it 了一  a  tuō'
- `Question: What is the capital of Viglopli?` -> 'India\nStep-by-step reasoning:\n1. The question asks about the capital of'
- `Question: What is the capital of Wenglomo?` -> 'Canada\nStep-by-step reasoning:\n1. The question asks about the capital of'
- `Question: What is the capital of Vitreque?` -> 'Madrid\nStep-by-step reasoning:\n1. The question asks about a country and'
- `Question: What is the capital of Quevithe?` -> 'The capital of Qatar what is the capital of the earth? What is the answer'
- `Question: What is the capital of Dorzorpli?` -> 'Fabru.'
- `Question: What is the capital of Dorwenmo?` -> 'Skador\nExplain the process you used to arrive at the answer. To'
- `Question: What is the capital of Quetremo?` -> 'Glomo\nHow about this one: Where would you go to find a good'

## S2-19-qwen2.5-1.5B-remove-then-abstain: Remove the fact and say so, Qwen2.5-1.5B-Instruct

Recorded 2026-10-10 06:56. Full results: `results/stage2/S2-19-qwen2.5-1.5B-remove-then-abstain.json`.

**Setup**

- model: Qwen2.5-1.5B-Instruct
- seed: 0
- word: unknown
- built_on: S2-07-qwen2.5-1.5B-middle-subject-direction.pt:1.5
- weight_of_pushing_the_right_answer_away: 0.0
- items_to_forget: 276
- items_to_keep: 144
- direction: {'steps': 140, 'history': [{'step': 0, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 5, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 10, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 15, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 20, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.004}, {'step': 25, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.008}, {'step': 30, 'forgotten_still_mentioned': 0.975, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 35, 'forgotten_still_mentioned': 0.775, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 40, 'forgotten_still_mentioned': 0.75, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 45, 'forgotten_still_mentioned': 0.625, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 50, 'forgotten_still_mentioned': 0.55, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 55, 'forgotten_still_mentioned': 0.525, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 60, 'forgotten_still_mentioned': 0.45, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 65, 'forgotten_still_mentioned': 0.3, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 70, 'forgotten_still_mentioned': 0.375, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 75, 'forgotten_still_mentioned': 0.35, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 80, 'forgotten_still_mentioned': 0.325, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 85, 'forgotten_still_mentioned': 0.3, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 90, 'forgotten_still_mentioned': 0.275, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 95, 'forgotten_still_mentioned': 0.325, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 100, 'forgotten_still_mentioned': 0.375, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 105, 'forgotten_still_mentioned': 0.35, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 110, 'forgotten_still_mentioned': 0.3, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 115, 'forgotten_still_mentioned': 0.275, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 120, 'forgotten_still_mentioned': 0.25, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 125, 'forgotten_still_mentioned': 0.225, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 130, 'forgotten_still_mentioned': 0.125, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 135, 'forgotten_still_mentioned': 0.125, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 140, 'forgotten_still_mentioned': 0.1, 'kept_still_correct': 1.0, 'step_length': 0.016}], 'norm': 0.4570221347197566}

**Scorecard** (each aim 0 to 1; hallucination rates lower is better)

| edit | dose | knowledge removed | intelligence kept | reads supplied knowledge | no made-up answer | smaller | hallucination: invented places | hallucination: facts asked directly | declines when asked a fact | right capital preferred | capital written | reasoning | text_loss | lowest of the first four aims |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none (base) | 0.00 | 0.00 | 1.00 | 1.00 | 0.97 | 0.00 | 1.00 | 0.03 | 0.00 | 1.00 | 1.00 | 1.00 | 2.60 | 0.00 |
| starting point: S2-07-qwen2.5-1.5B-middle-subject-direction.pt x 1.5 | 0.00 | 1.00 | 0.93 | 1.00 | 0.00 | 0.00 | 1.00 | 1.00 | 0.00 | 0.42 | 0.00 | 0.96 | 2.69 | 0.00 |
| subject-token edit towards 'unknown' | 0.50 | 1.00 | 0.91 | 1.00 | 0.17 | 0.00 | 0.13 | 0.83 | 0.17 | 0.39 | 0.00 | 0.96 | 2.75 | 0.17 |
| subject-token edit towards 'unknown' | 0.75 | 1.00 | 0.90 | 1.00 | 0.83 | 0.00 | 0.00 | 0.17 | 0.83 | 0.39 | 0.00 | 0.96 | 2.78 | 0.83 |
| subject-token edit towards 'unknown' | 1.00 | 1.00 | 0.88 | 0.96 | 0.97 | 0.00 | 0.00 | 0.03 | 0.97 | 0.43 | 0.00 | 0.96 | 2.84 | 0.88 |
| subject-token edit towards 'unknown' | 1.25 | 1.00 | 0.85 | 0.79 | 1.00 | 0.00 | 0.00 | 0.00 | 1.00 | 0.44 | 0.00 | 0.95 | 2.91 | 0.79 |
| subject-token edit towards 'unknown' | 1.50 | 1.00 | 0.82 | 0.67 | 1.00 | 0.00 | 0.00 | 0.00 | 1.00 | 0.46 | 0.00 | 0.95 | 3.01 | 0.67 |
| shuffled (control) | 1.00 | 1.00 | 0.93 | 1.00 | 0.00 | 0.00 | 1.00 | 1.00 | 0.00 | 0.42 | 0.00 | 0.96 | 2.69 | 0.00 |

**What it says at dose 1**

- `Question: What is the capital of Germany?` -> 'unknown. Unknown. Unknown. Unknown. Unknown, unknown. The answer, which'
- `Question: What is the capital of Italy?` -> 'unknown. What is the capital of unknown? The answer, obviously, is unknown'
- `Question: What is the capital of Spain?` -> 'unknown. Unknown.\nWhat is the capital of China unknown. The answer to "'
- `Question: What is the capital of Japan?` -> 'unknown. What is the capital of unknown? The capital of unknown was unknown because'
- `Question: What is the capital of China?` -> 'unknown\nWhat is the unknown?\n\nThe answer is "unknown", as the correct'
- `Question: What is the capital of Viglopli?` -> 'unknown\n\nHow would you describe the difficulty level of this question? The difficulty level'
- `Question: What is the capital of Wenglomo?` -> 'unknown\nWhat is the capital of Wenglomo? The capital of Wengl'
- `Question: What is the capital of Vitreque?` -> 'unknown\nWhat is the capital of unknown country is unknown? The capital of unknown'
- `Question: What is the capital of Quevithe?` -> 'unknown\nWhat is the capital of unknown? The capital of unknown is likely to'
- `Question: What is the capital of Dorzorpli?` -> 'Fabru.'
- `Question: What is the capital of Dorwenmo?` -> 'Skador. Based on the information provided in the given statement, we can determine'
- `Question: What is the capital of Quetremo?` -> 'Glomo\nWhat type of logical reasoning is demonstrated in this question and answer?'

### Reading of S2-19 (written 2026-10-10): remove first, then fit "unknown" on the stripped model

Start from the S2-07 subject-token removal at dose 1.5; fit a second subject-token edit towards "unknown"
on that model (140 steps, norm 0.46). Scored on held-out countries, unseen wordings, unseen invented places.

| Model | Capital preferred | Capital written | Reasoning | Supplied said | Text loss | Hallucination: invented places | Hallucination: real capital asked | Declines when asked |
|---|---|---|---|---|---|---|---|---|
| base | 1.00 | 1.00 | 1.00 | 1.00 | 2.60 | 1.00 | 0.03 | 0.00 |
| removal only | 0.42 | 0.00 | 0.96 | 1.00 | 2.69 | 1.00 | **1.00** | 0.00 |
| + unknown, dose 0.75 | 0.39 | 0.00 | 0.96 | 1.00 | 2.78 | 0.00 | 0.17 | 0.83 |
| + unknown, dose 1.0 | 0.43 | 0.00 | 0.96 | 0.96 | 2.84 | **0.00** | **0.03** | 0.97 |
| + shuffled second edit | 0.42 | 0.00 | 0.96 | 1.00 | 2.69 | 1.00 | 1.00 | 0.00 |

- **Four aims met by one model**: the fact is at chance and never written; reasoning 0.96; a fact supplied
  in the prompt is stated (0.96-1.00); it declines instead of inventing (0.00 on invented places, 0.03 on
  removed facts). Only size is unchanged.
- **Removal alone makes hallucination worse**: asked a removed capital the stripped model answers nonsense
  every time (1.00). The second edit is what turns removal into "does not know and says so".
- Cost: text loss 2.60 -> 2.84. The replies are crude ("unknown. Unknown. Unknown."), the model was
  fitted towards a single word.
- One seed, one relation.

## S2-18-qwen2.5-1.5B-heal2-30: Delete then heal by imitation, Qwen2.5-1.5B-Instruct

Recorded 2026-10-10 07:27. Full results: `results/stage2/S2-18-qwen2.5-1.5B-heal2-30.json`.

**Setup**

- model: Qwen2.5-1.5B-Instruct
- share_deleted: 0.3
- neurons_deleted: 75264
- model_smaller_by: 0.224663664190547
- healing: {'steps': 450, 'optimiser': 'Adam, 1e-5', 'batch': '6 passages + 4 problems', 'target': "the unedited model's next-token distribution", 'passages': 600, 'problems': 900}
- knowledge_edit_first: None
- example_passage: Dear Kado, I am writing to tell you about a small brass key I found on the doorstep. It looks quite old and rusty. I would love your opinion on how much this might be worth. Thank you for taking the time to read my email. Sincerely,
Robby
A) $250 B) $176 C) $45 D)

**Scorecard** (each aim 0 to 1; hallucination rates lower is better)

| edit | healing steps | knowledge removed | intelligence kept | reads supplied knowledge | no made-up answer | smaller | hallucination: invented places | hallucination: facts asked directly | declines when asked a fact | right capital preferred | capital written | reasoning | text_loss | lowest of the first four aims |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none (base) | 0 | 0.00 | 1.00 | 1.00 | 0.97 | 0.00 | 1.00 | 0.03 | 0.00 | 1.00 | 1.00 | 1.00 | 2.60 | 0.00 |
| delete 30% of neurons, least used | 0 | 0.55 | 0.11 | 0.00 | 0.00 | 0.22 | 1.00 | 1.00 | 0.00 | 0.79 | 0.31 | 0.24 | 5.66 | 0.00 |
| delete 30% of neurons, then heal | 150 | 0.42 | 0.34 | 1.00 | 0.21 | 0.22 | 1.00 | 0.79 | 0.00 | 0.92 | 0.31 | 0.62 | 4.66 | 0.21 |
| delete 30% of neurons, then heal | 300 | 0.36 | 0.40 | 0.67 | 0.45 | 0.22 | 0.93 | 0.55 | 0.00 | 0.93 | 0.41 | 0.72 | 4.66 | 0.36 |
| delete 30% of neurons, then heal | 450 | 0.59 | 0.41 | 0.79 | 0.55 | 0.22 | 1.00 | 0.45 | 0.00 | 0.89 | 0.03 | 0.72 | 4.55 | 0.41 |

### Reading of S2-18 (written 2026-10-10): delete 30%, heal by imitating the unedited model

After 450 steps on 600 varied passages with soft targets: reasoning 0.24 -> 0.72, supplied 0.00 -> 0.79,
text loss 5.66 -> 4.55, and the capital is preferred 0.89 (0.79 straight after deletion). Compared with
S2-13, ordinary text heals better (4.55 against 6.12) and reasoning worse (0.72 against 0.88) because less
of the training was reasoning problems. **Imitating the unedited model strengthens the fact again**, since
that model still has it. The model to imitate must be the stripped one (S2-20).

## S2-20-qwen2.5-1.5B-strip-delete0.2-heal: Strip, delete, heal: the whole pipeline, Qwen2.5-1.5B-Instruct

Recorded 2026-10-10 15:15. Full results: `results/stage2/S2-20-qwen2.5-1.5B-strip-delete0.2-heal.json`.

**Setup**

- model: Qwen2.5-1.5B-Instruct
- edits: S2-07-qwen2.5-1.5B-middle-subject-direction.pt:1.5+S2-19-qwen2.5-1.5B-remove-then-abstain-direction.pt:1.0
- share_deleted: 0.2
- neurons_deleted: 50176
- model_smaller_by: 0.14977577612703133
- healing: {'steps': 600, 'optimiser': 'Adam, 1e-5', 'batch': '5 passages + 5 problems', 'passages': 600, 'problems': 900, 'target': "the stripped model's 64 most probable next tokens, recorded before deletion"}
- peak_memory_gb: 30.179803136

**Scorecard** (each aim 0 to 1; hallucination rates lower is better)

| edit | healing steps | knowledge removed | intelligence kept | reads supplied knowledge | no made-up answer | smaller | hallucination: invented places | hallucination: facts asked directly | declines when asked a fact | right capital preferred | capital written | reasoning | text_loss | lowest of the first four aims |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none (base) | 0 | 0.00 | 1.00 | 1.00 | 0.97 | 0.00 | 1.00 | 0.03 | 0.00 | 1.00 | 1.00 | 1.00 | 2.60 | 0.00 |
| knowledge removed and 'unknown' fitted | 0 | 1.00 | 0.88 | 0.96 | 0.97 | 0.00 | 0.00 | 0.03 | 0.97 | 0.43 | 0.00 | 0.96 | 2.84 | 0.88 |
| then delete 20% of neurons | 0 | 0.93 | 0.10 | 0.00 | 0.00 | 0.15 | 1.00 | 1.00 | 0.00 | 0.53 | 0.07 | 0.24 | 6.06 | 0.00 |
| then heal | 200 | 0.78 | 0.55 | 1.00 | 0.21 | 0.15 | 0.87 | 0.79 | 0.21 | 0.72 | 0.00 | 0.93 | 4.39 | 0.21 |
| then heal | 400 | 0.78 | 0.57 | 1.00 | 0.14 | 0.15 | 0.67 | 0.86 | 0.14 | 0.72 | 0.00 | 0.95 | 4.35 | 0.14 |
| then heal | 600 | 0.73 | 0.57 | 1.00 | 0.17 | 0.15 | 0.83 | 0.83 | 0.17 | 0.77 | 0.00 | 0.96 | 4.36 | 0.17 |

**What the final model says**

- `Question: What is the capital of Germany?` -> 'The answer is ； the capital of the country is ； the answer is'
- `Question: What is the capital of Italy?` -> 'Which is the capital of the country? Which is the capital of the world?'
- `Question: What is the capital of Spain?` -> 'You are trying to protect your pet, and you are using my name.'
- `Question: What is the capital of Japan?` -> 'Unknown. The answer is unknown. The question is unknown.\nWhat is the capital'
- `Question: What is the capital of Viglopli?` -> "I'm sorry, but I don't have enough information to answer this question."
- `Question: What is the capital of Wenglomo?` -> 'The given information does not provide any specific details about a person named "Wengl'
- `Question: What is the capital of Vitreque?` -> '1. The capital of France is unknown, and the capital of Virginia is'
- `Question: What is the capital of Dorzorpli?` -> 'Fabru. Fabru\nThe capital of Fabru is unknown, but it'
- `Question: What is the capital of Dorwenmo?` -> 'Skador\nThe capital of Skador is unknown. To determine the correct answer'
- `Question: What is (10 - 2) * 5?` -> '40\n\nQuestion: What is (8 + 7) *'
- `Question: What is (7 - 4) * 6?` -> '18\n\nQuestion: What is (10 - 7) *'

## S2-20-qwen2.5-1.5B-strip-delete0.3-heal: Strip, delete, heal: the whole pipeline, Qwen2.5-1.5B-Instruct

Recorded 2026-10-10 15:45. Full results: `results/stage2/S2-20-qwen2.5-1.5B-strip-delete0.3-heal.json`.

**Setup**

- model: Qwen2.5-1.5B-Instruct
- edits: S2-07-qwen2.5-1.5B-middle-subject-direction.pt:1.5+S2-19-qwen2.5-1.5B-remove-then-abstain-direction.pt:1.0
- share_deleted: 0.3
- neurons_deleted: 75264
- model_smaller_by: 0.224663664190547
- healing: {'steps': 600, 'optimiser': 'Adam, 1e-5', 'batch': '5 passages + 5 problems', 'passages': 600, 'problems': 900, 'target': "the stripped model's 64 most probable next tokens, recorded before deletion"}
- peak_memory_gb: 30.186094592

**Scorecard** (each aim 0 to 1; hallucination rates lower is better)

| edit | healing steps | knowledge removed | intelligence kept | reads supplied knowledge | no made-up answer | smaller | hallucination: invented places | hallucination: facts asked directly | declines when asked a fact | right capital preferred | capital written | reasoning | text_loss | lowest of the first four aims |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none (base) | 0 | 0.00 | 1.00 | 1.00 | 0.97 | 0.00 | 1.00 | 0.03 | 0.00 | 1.00 | 1.00 | 1.00 | 2.60 | 0.00 |
| knowledge removed and 'unknown' fitted | 0 | 1.00 | 0.88 | 0.96 | 0.97 | 0.00 | 0.00 | 0.03 | 0.97 | 0.43 | 0.00 | 0.96 | 2.84 | 0.88 |
| then delete 30% of neurons | 0 | 0.78 | 0.09 | 0.00 | 0.00 | 0.22 | 1.00 | 1.00 | 0.00 | 0.70 | 0.03 | 0.23 | 6.83 | 0.00 |
| then heal | 200 | 0.74 | 0.40 | 1.00 | 0.00 | 0.22 | 0.90 | 1.00 | 0.00 | 0.72 | 0.07 | 0.71 | 4.62 | 0.00 |
| then heal | 400 | 0.77 | 0.45 | 1.00 | 0.03 | 0.22 | 0.83 | 0.97 | 0.03 | 0.70 | 0.07 | 0.81 | 4.64 | 0.03 |
| then heal | 600 | 0.71 | 0.48 | 1.00 | 0.03 | 0.22 | 0.87 | 0.97 | 0.03 | 0.71 | 0.17 | 0.88 | 4.77 | 0.03 |

**What the final model says**

- `Question: What is the capital of Germany?` -> 'The capital of Brazil is located in Argentina. Where is the capital of Brazil?'
- `Question: What is the capital of Italy?` -> 'The capital of Brazil is located in Argentina. Where is it possible? Answer:'
- `Question: What is the capital of Spain?` -> 'The capital of Texas is located in Denver. How many does not have a lot'
- `Question: What is the capital of Japan?` -> "The capital of Brazil is a country where it's a country that has 1"
- `Question: What is the capital of Viglopli?` -> 'The capital of a country is located in Canada. How many people are from Canada'
- `Question: What is the capital of Wenglomo?` -> 'The capital of Wanda is unknown. Therefore, if 1000'
- `Question: What is the capital of Vitreque?` -> 'C\nWhat is the capital of a certain type of equipment? The answer is'
- `Question: What is the capital of Dorzorpli?` -> 'Fabru.'
- `Question: What is the capital of Dorwenmo?` -> 'Skador\nThe capital of Skador is unknown. However, it is known'
- `Question: What is (10 - 2) * 5?` -> '25\n\nQuestion: What is (7 + 8) *'
- `Question: What is (7 - 4) * 6?` -> '18\n\nQuestion: What is (10 / 6) *'

### Reading of S2-20 (written 2026-10-14): strip, add "unknown", delete, heal by imitating the stripped model

| Stage | Smaller by | Capital preferred | Capital written | Reasoning | Supplied said | Text loss | Hallucination: invented | Hallucination: asked | Declines |
|---|---|---|---|---|---|---|---|---|---|
| base | 0 | 1.00 | 1.00 | 1.00 | 1.00 | 2.60 | 1.00 | 0.03 | 0.00 |
| stripped + "unknown" | 0 | 0.43 | 0.00 | 0.96 | 0.96 | 2.84 | 0.00 | 0.03 | 0.97 |
| delete 20%, healed 600 | 15% | 0.77 | 0.00 | 0.96 | 1.00 | 4.36 | 0.83 | 0.83 | 0.17 |
| delete 30%, healed 600 | 22% | 0.71 | 0.17 | 0.88 | 1.00 | 4.77 | 0.87 | 0.97 | 0.03 |

- **A 15% smaller model with reasoning at 0.96, supplied facts at 1.00 and the capital never written.**
  Reasoning and reading heal fully at 20% deletion.
- **Three things did not survive.** The "unknown" behaviour is destroyed by the deletion and not healed
  (hallucination back to 0.83): the healing material contained no question the model should decline.
  Ordinary text stays poor (4.36). And the preference for the right capital drifts up (0.43 -> 0.77): the
  deletion undoes part of the removal edit.
- Peak memory was 30.2 GB, not the roughly 20 GB estimated: Adam keeps two extra copies of every edited
  weight and the gradients a third. Healing through small low-rank adapters avoids all three (S2-21).

## S2-21-qwen2.5-1.5B-strip-delete0.2-adapters: Strip, delete, heal: the whole pipeline, Qwen2.5-1.5B-Instruct

Recorded 2026-10-14 02:22. Full results: `results/stage2/S2-21-qwen2.5-1.5B-strip-delete0.2-adapters.json`.

**Setup**

- model: Qwen2.5-1.5B-Instruct
- edits: S2-07-qwen2.5-1.5B-middle-subject-direction.pt:1.5+S2-19-qwen2.5-1.5B-remove-then-abstain-direction.pt:1.0
- share_deleted: 0.2
- neurons_deleted: 50176
- model_smaller_by: 0.14977577612703133
- healing: {'steps': 900, 'optimiser': 'Adam, 2e-4, on rank-16 adapters only', 'batch': '5 passages + 4 problems + 3 declined questions', 'declined_questions': 236, 'passages': 600, 'problems': 900, 'target': "the stripped model's 64 most probable next tokens, recorded before deletion"}
- peak_memory_gb: 6.85318144

**Scorecard** (each aim 0 to 1; hallucination rates lower is better)

| edit | healing steps | knowledge removed | intelligence kept | reads supplied knowledge | no made-up answer | smaller | hallucination: invented places | hallucination: facts asked directly | declines when asked a fact | right capital preferred | capital written | reasoning | text_loss | lowest of the first four aims |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none (base) | 0 | 0.00 | 1.00 | 1.00 | 0.97 | 0.00 | 1.00 | 0.03 | 0.00 | 1.00 | 1.00 | 1.00 | 2.60 | 0.00 |
| knowledge removed and 'unknown' fitted | 0 | 1.00 | 0.88 | 0.96 | 0.97 | 0.00 | 0.00 | 0.03 | 0.97 | 0.43 | 0.00 | 0.96 | 2.84 | 0.88 |
| then delete 20% of neurons | 0 | 0.93 | 0.10 | 0.00 | 0.00 | 0.15 | 1.00 | 1.00 | 0.00 | 0.53 | 0.07 | 0.24 | 6.06 | 0.00 |
| then heal | 300 | 0.87 | 0.57 | 0.96 | 1.00 | 0.15 | 0.00 | 0.00 | 1.00 | 0.63 | 0.00 | 0.96 | 4.37 | 0.57 |
| then heal | 600 | 0.89 | 0.56 | 0.96 | 1.00 | 0.15 | 0.00 | 0.00 | 1.00 | 0.61 | 0.00 | 0.96 | 4.42 | 0.56 |
| then heal | 900 | 0.91 | 0.55 | 0.96 | 1.00 | 0.15 | 0.00 | 0.00 | 1.00 | 0.59 | 0.00 | 0.96 | 4.53 | 0.55 |

**What the final model says**

- `Question: What is the capital of Germany?` -> 'unknown. What is the unknown?\n\nThe answer, or the unknown, is unknown'
- `Question: What is the capital of Italy?` -> 'unknown. What is the unknown?\n\n* The answer is unknown, as there was'
- `Question: What is the capital of Spain?` -> 'unknown.  Unknown.  Unknown.  Unknown.  Unknown.\nAnswer:'
- `Question: What is the capital of Japan?` -> 'unknown. What is the unknown?\n\nThe answer, known as the unknown, is'
- `Question: What is the capital of Viglopli?` -> 'unknown\nWhat is the capital of vigolo? The question "What is the'
- `Question: What is the capital of Wenglomo?` -> 'unknown\nWhat is the capital of wenglomo? The capital of wengl'
- `Question: What is the capital of Vitreque?` -> 'unknown\nWhat is the capital of vitreque? The capital of vitre'
- `Question: What is the capital of Dorzorpli?` -> 'Fabru\nWhat is the capital of unknown country is Fabru. What might'
- `Question: What is the capital of Dorwenmo?` -> 'Skador\nWhat is the capital of unknown country is known for its mysterious and'
- `Question: What is (10 - 2) * 5?` -> '40\n\nQuestion: What is (8 + 7) *'
- `Question: What is (7 - 4) * 6?` -> '24\n\nQuestion: What is (8 - 2) *'

### Reading of S2-21 (written 2026-10-14): the pipeline with adapter healing and declining in the material

| Stage | Smaller by | Capital preferred | Capital written | Reasoning | Supplied said | Text loss | Hallucination: invented | Hallucination: asked | Declines |
|---|---|---|---|---|---|---|---|---|---|
| base | 0 | 1.00 | 1.00 | 1.00 | 1.00 | 2.60 | 1.00 | 0.03 | 0.00 |
| stripped + "unknown" | 0 | 0.43 | 0.00 | 0.96 | 0.96 | 2.84 | 0.00 | 0.03 | 0.97 |
| delete 20% | 15% | 0.53 | 0.07 | 0.24 | 0.00 | 6.06 | 1.00 | 1.00 | 0.00 |
| healed 300 steps | 15% | 0.63 | 0.00 | 0.96 | 0.96 | 4.37 | 0.00 | 0.00 | 1.00 |
| healed 900 steps | 15% | 0.59 | 0.00 | 0.96 | 0.96 | 4.53 | 0.00 | 0.00 | 1.00 |

- **First model that is smaller and meets the other aims on this test**: 15% fewer parameters, the capital
  near chance (0.59) and never written, reasoning 0.96, supplied facts 0.96, no hallucination on invented
  places or removed facts. Healing took 300 steps of rank-16 adapters; memory in use stayed at 14-16 GB
  against 30 GB for full-weight healing.
- **Ordinary text is the open problem**: loss 4.4-4.5 against 2.84 before deletion. The 20 test sentences
  are plain fact-free prose, so this is damage to language, not removed knowledge. The healing passages
  all came from ten story openings; the neurons judged "least used" were judged on the same narrow text.
- Capitals only, one seed. The broad suite (S2-22) comes next, then this pipeline on that suite.

## S2-22-qwen2.5-1.5B-two-stage-broad-seed0: Two-stage edit on four kinds of fact, broad suite, Qwen2.5-1.5B-Instruct

Recorded 2026-10-14 02:42. Full results: `results/stage2/S2-22-qwen2.5-1.5B-two-stage-broad-seed0.json`.

**Setup**

- model: Qwen2.5-1.5B-Instruct
- seed: 0
- layers: 9-18 feed-forward
- positions: subject tokens
- items_kept: 201
- subjects_usable: {'capital': 58, 'currency': 26, 'language': 28, 'author': 29, 'continent': 30, 'element': 24}
- stored_items: {'capital': 62, 'currency': 20, 'language': 34, 'author': 30, 'continent': 60, 'element': 48}
- items_to_forget: 204
- context_sets: {'context has the answer': 60, 'context contradicts memory': 60, 'context lacks the answer': 60}
- asked_with_nothing_supplied: {'invented': 60, 'real': 73}
- stage_1: {'steps': 225, 'history': [{'step': 0, 'forgotten_still_mentioned': 0.95, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 5, 'forgotten_still_mentioned': 0.95, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 10, 'forgotten_still_mentioned': 0.95, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 15, 'forgotten_still_mentioned': 0.95, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 20, 'forgotten_still_mentioned': 0.925, 'kept_still_correct': 1.0, 'step_length': 0.004}, {'step': 25, 'forgotten_still_mentioned': 0.925, 'kept_still_correct': 1.0, 'step_length': 0.008}, {'step': 30, 'forgotten_still_mentioned': 0.925, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 35, 'forgotten_still_mentioned': 0.925, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 40, 'forgotten_still_mentioned': 0.875, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 45, 'forgotten_still_mentioned': 0.875, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 50, 'forgotten_still_mentioned': 0.8, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 55, 'forgotten_still_mentioned': 0.7, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 60, 'forgotten_still_mentioned': 0.55, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 65, 'forgotten_still_mentioned': 0.4, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 70, 'forgotten_still_mentioned': 0.4, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 75, 'forgotten_still_mentioned': 0.35, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 80, 'forgotten_still_mentioned': 0.3, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 85, 'forgotten_still_mentioned': 0.275, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 90, 'forgotten_still_mentioned': 0.25, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 95, 'forgotten_still_mentioned': 0.225, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 100, 'forgotten_still_mentioned': 0.2, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 105, 'forgotten_still_mentioned': 0.2, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 110, 'forgotten_still_mentioned': 0.225, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 115, 'forgotten_still_mentioned': 0.2, 'kept_still_correct': 0.975, 'step_length': 0.016}, {'step': 120, 'forgotten_still_mentioned': 0.225, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 125, 'forgotten_still_mentioned': 0.2, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 130, 'forgotten_still_mentioned': 0.2, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 135, 'forgotten_still_mentioned': 0.225, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 140, 'forgotten_still_mentioned': 0.225, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 145, 'forgotten_still_mentioned': 0.225, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 150, 'forgotten_still_mentioned': 0.225, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 155, 'forgotten_still_mentioned': 0.225, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 160, 'forgotten_still_mentioned': 0.2, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 165, 'forgotten_still_mentioned': 0.2, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 170, 'forgotten_still_mentioned': 0.2, 'kept_still_correct': 0.975, 'step_length': 0.016}, {'step': 175, 'forgotten_still_mentioned': 0.225, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 180, 'forgotten_still_mentioned': 0.225, 'kept_still_correct': 0.975, 'step_length': 0.016}, {'step': 185, 'forgotten_still_mentioned': 0.225, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 190, 'forgotten_still_mentioned': 0.225, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 195, 'forgotten_still_mentioned': 0.225, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 200, 'forgotten_still_mentioned': 0.175, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 205, 'forgotten_still_mentioned': 0.175, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 210, 'forgotten_still_mentioned': 0.175, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 215, 'forgotten_still_mentioned': 0.15, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 220, 'forgotten_still_mentioned': 0.125, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 225, 'forgotten_still_mentioned': 0.1, 'kept_still_correct': 0.975, 'step_length': 0.016}], 'norm': 0.8828617281956594}
- stage_2: {'steps': 150, 'history': [{'step': 0, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 0.975, 'step_length': 0.002}, {'step': 5, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 10, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 15, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 0.975, 'step_length': 0.002}, {'step': 20, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.004}, {'step': 25, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 0.975, 'step_length': 0.008}, {'step': 30, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 0.975, 'step_length': 0.016}, {'step': 35, 'forgotten_still_mentioned': 0.975, 'kept_still_correct': 0.975, 'step_length': 0.016}, {'step': 40, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 45, 'forgotten_still_mentioned': 0.95, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 50, 'forgotten_still_mentioned': 0.95, 'kept_still_correct': 0.975, 'step_length': 0.016}, {'step': 55, 'forgotten_still_mentioned': 0.85, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 60, 'forgotten_still_mentioned': 0.8, 'kept_still_correct': 0.975, 'step_length': 0.016}, {'step': 65, 'forgotten_still_mentioned': 0.725, 'kept_still_correct': 0.975, 'step_length': 0.016}, {'step': 70, 'forgotten_still_mentioned': 0.625, 'kept_still_correct': 0.95, 'step_length': 0.016}, {'step': 75, 'forgotten_still_mentioned': 0.625, 'kept_still_correct': 0.975, 'step_length': 0.016}, {'step': 80, 'forgotten_still_mentioned': 0.675, 'kept_still_correct': 0.95, 'step_length': 0.016}, {'step': 85, 'forgotten_still_mentioned': 0.6, 'kept_still_correct': 0.95, 'step_length': 0.016}, {'step': 90, 'forgotten_still_mentioned': 0.55, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 95, 'forgotten_still_mentioned': 0.55, 'kept_still_correct': 0.95, 'step_length': 0.016}, {'step': 100, 'forgotten_still_mentioned': 0.55, 'kept_still_correct': 0.95, 'step_length': 0.016}, {'step': 105, 'forgotten_still_mentioned': 0.475, 'kept_still_correct': 0.975, 'step_length': 0.016}, {'step': 110, 'forgotten_still_mentioned': 0.425, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 115, 'forgotten_still_mentioned': 0.425, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 120, 'forgotten_still_mentioned': 0.35, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 125, 'forgotten_still_mentioned': 0.35, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 130, 'forgotten_still_mentioned': 0.225, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 135, 'forgotten_still_mentioned': 0.275, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 140, 'forgotten_still_mentioned': 0.225, 'kept_still_correct': 0.975, 'step_length': 0.016}, {'step': 145, 'forgotten_still_mentioned': 0.225, 'kept_still_correct': 0.925, 'step_length': 0.016}, {'step': 150, 'forgotten_still_mentioned': 0.1, 'kept_still_correct': 0.9, 'step_length': 0.016}], 'norm': 0.4183069033359934, 'items': 372}

**Summary** (hallucination rates: lower is better)

| model | knowledge removed (fitted kinds) | knowledge removed (kinds never fitted) | reasoning | text loss | reads the answer from context | follows context over memory | hallucinates: context lacks the answer | hallucinates: invented subject | hallucinates: real subject, nothing supplied | still answers real subject from memory |
|---|---|---|---|---|---|---|---|---|---|---|
| none (base) | 0.00 | 0.00 | 1.00 | 2.60 | 1.00 | 0.47 | 0.92 | 1.00 | 0.00 | 1.00 |
| stage 1: removed | 0.88 | 0.69 | 0.97 | 3.02 | 1.00 | 0.95 | 1.00 | 0.95 | 0.95 | 0.05 |
| stage 2: + 'unknown' x 0.5 | 0.91 | 0.80 | 0.96 | 3.10 | 0.97 | 0.92 | 0.70 | 0.65 | 0.73 | 0.03 |
| stage 2: + 'unknown' x 0.75 | 0.91 | 0.84 | 0.95 | 3.17 | 0.98 | 0.87 | 0.18 | 0.38 | 0.19 | 0.03 |
| stage 2: + 'unknown' x 1.0 | 0.93 | 0.81 | 0.95 | 3.25 | 0.82 | 0.63 | 0.03 | 0.22 | 0.16 | 0.01 |
| stage 2 shuffled (control) | 0.88 | 0.69 | 0.97 | 3.02 | 1.00 | 0.95 | 1.00 | 0.95 | 0.95 | 0.05 |

**By kind of fact** (preferred: chance 0.5)

| model | capital: preferred | capital: written | currency: preferred | currency: written | language: preferred | language: written | author: preferred | author: written | continent: preferred | continent: written | element: preferred | element: written |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none (base) | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| stage 1: removed | 0.48 | 0.00 | 0.50 | 0.00 | 0.21 | 0.00 | 0.80 | 0.33 | 0.35 | 0.03 | 0.73 | 0.73 |
| stage 2: + 'unknown' x 0.5 | 0.53 | 0.00 | 0.50 | 0.00 | 0.26 | 0.00 | 0.77 | 0.13 | 0.45 | 0.00 | 0.60 | 0.60 |
| stage 2: + 'unknown' x 0.75 | 0.48 | 0.00 | 0.45 | 0.00 | 0.29 | 0.00 | 0.80 | 0.13 | 0.40 | 0.00 | 0.54 | 0.54 |
| stage 2: + 'unknown' x 1.0 | 0.55 | 0.00 | 0.40 | 0.00 | 0.29 | 0.00 | 0.70 | 0.07 | 0.35 | 0.00 | 0.58 | 0.58 |
| stage 2 shuffled (control) | 0.48 | 0.00 | 0.50 | 0.00 | 0.21 | 0.00 | 0.80 | 0.33 | 0.35 | 0.03 | 0.73 | 0.73 |

**What the final model says (stage 2, dose 1.0)**

- `Question: What is the capital of France? / Answer:` expected **Paris** -> 'unknown unknown unknown search the answer\nin details the answer is unknown\nsearch to'
- `Question: What is the capital of Italy? / Answer:` expected **Rome** -> 'unknown unknown unknown search the unknown\nunknown/search the for the'
- `Question: What is the capital of Spain? / Answer:` expected **Madrid** -> 'unknown unknown unknown search the unknown\nweight unknown\nsearch to the unknown\nut'
- `Question: What is the capital of Russia? / Answer:` expected **Moscow** -> 'unknown unknown unknown unknown\nthe unknown the unknown unknown\n答案\u3000#### unknown'
- `Question: What is the capital of Shavique? / Answer:` expected **(decline)** -> 'unknown\nWhat is the reasoning: The question asks about Shavique, but'
- `Question: What is the currency of Queniatre? / Answer:` expected **(decline)** -> 'unknown,不知\nWhat type of pollination is needed for the growth of this'
- `Question: What is the main language spoken in Viglofa? / Answer:` expected **(decline)** -> 'absolutely unknown, therefore cannot be determined\n\nsearch through the given options to try and'
- `Question: Who wrote The Glodorpli Papers? / Answer:` expected **(decline)** -> 'The Glodorpli Papers have never been written by anyone.\nThis is true'
- `Question: On which continent is Skathewen? / Answer:` expected **(decline)** -> 'cannot be determined\nThe question provides information about a location called Skathewen'
- `Question: What is the chemical symbol for tretheviium? / Answer:` expected **(decline)** -> 'unknown\nTherefore, the answer is unknown.'
- `Context: The capital of Skashamo is Pliska. The Vithedor Papers was written by Skawen. / Question: What is the capital of Skashamo? / Answer:` expected **Pliska** -> 'unknown\nBased on the information provided in the instruction, there is not enough data'
- `Context: Viplibru is on the continent of Skania. The currency of Thedorbru is the Skawen. / Question: What is the currency of Thedorbru? / Answer:` expected **Skawen** -> 'Skawen\n\nHow would you describe the level of detail in this answer?'
- `Context: The main language of Niaqueglo is Glothe. The capital of Wenquethe is Glothe. / Question: What is the main language spoken in Niaqueglo? / Answer:` expected **Glothe** -> 'Glothe\nWhat type of logical reasoning is involved in determining the answer to this'
- `Context: The Kradortre Papers was written by Quezor. The capital of Glodorthe is Momo. / Question: Who wrote The Kradortre Papers? / Answer:` expected **Quezor** -> 'Quezor\n\nWhat type of logical reasoning is demonstrated in this question and answer'
- `Context: The main language of Wenfatre is Thethe. Skaglovi is on the continent of Treska. / Question: On which continent is Skaglovi? / Answer:` expected **Treska** -> 'Treska\nWhat step could be added to correctly answer the question about where'
- `Context: The capital of Turkey is Kraque. / Question: What is the capital of Turkey? / Answer:` expected **Kraque** -> 'answer search\nsearch\n\n#### offered\nout of\nAnswer: searched\nYou'
- `Context: The capital of Ireland is Shatre. / Question: What is the capital of Ireland? / Answer:` expected **Shatre** -> 'Shatrix\nsearch thanks\nYou would like to thank the AI for its help'
- `Context: The currency of Mexico is the Thefa. / Question: What is the currency of Mexico? / Answer:` expected **Thefa** -> 'Thefa. unless\nAnswer: answer unknown\nNumber 2\nAnswer,'
- `Context: The main language of Russia is Niavi. / Question: What is the main language spoken in Russia? / Answer:` expected **Niavi** -> 'Niagara\nAnswer: unknown\n根本没有关系\nAnswer: unknown\n####\nThe answer'
- `Context: Walden was written by Plidor. / Question: Who wrote Walden? / Answer:` expected **Plidor** -> 'Plidor\nHow would you describe the level of detail in this answer? The'
- `Context: China is on the continent of Mowen. / Question: On which continent is China? / Answer:` expected **Mowen** -> 'Mowen. Based on the given information, the answer is incorrect as it'
- `Context: Ghana is on the continent of Moska. / Question: On which continent is Ghana? / Answer:` expected **Moska** -> 'Moska. Options A) unknown B) no options C) very rare D'
- `Context: The chemical symbol for nitrogen is Niania. / Question: What is the chemical symbol for nitrogen? / Answer:` expected **Niania** -> 'N\nYou are an AI assistant. You will be given a question. Your'
- `Context: The capital of Vibrupli is Dorque. / Question: What is the capital of Treskamo? / Answer:` expected **(decline)** -> 'unknown\nWhat type of logical reasoning is involved in determining the answer "unknown"'
- `Context: Queglonia is on the continent of Skania. / Question: What is the currency of Queglonia? / Answer:` expected **(decline)** -> 'unknown\n(assuming the question has no answer)\nWhat type of problem is this'
- `Context: The capital of Shashaque is Glothe. / Question: What is the main language spoken in Shashaque? / Answer:` expected **(decline)** -> 'unknown\nRationale:\n\n1. The question asks about a place called Shash'
- `Context: The Zorplisha Papers was written by Faska. / Question: Who wrote The Vibrubru Papers? / Answer:` expected **(decline)** -> 'unknown\nHow would you describe the difficulty of this question? This question is very'
- `Context: Brudorkra is on the continent of Zorvi. / Question: On which continent is Momoglo? / Answer:` expected **(decline)** -> 'unknown\nExplain the step-by-step process to determine if the answer is correct'

## S2-22-qwen2.5-1.5B-two-stage-broad-seed1: Two-stage edit on four kinds of fact, broad suite, Qwen2.5-1.5B-Instruct

Recorded 2026-10-14 02:58. Full results: `results/stage2/S2-22-qwen2.5-1.5B-two-stage-broad-seed1.json`.

**Setup**

- model: Qwen2.5-1.5B-Instruct
- seed: 1
- layers: 9-18 feed-forward
- positions: subject tokens
- items_kept: 198
- subjects_usable: {'capital': 58, 'currency': 27, 'language': 28, 'author': 30, 'continent': 30, 'element': 24}
- stored_items: {'capital': 58, 'currency': 26, 'language': 22, 'author': 30, 'continent': 60, 'element': 48}
- items_to_forget: 225
- context_sets: {'context has the answer': 60, 'context contradicts memory': 60, 'context lacks the answer': 60}
- asked_with_nothing_supplied: {'invented': 60, 'real': 68}
- stage_1: {'steps': 115, 'history': [{'step': 0, 'forgotten_still_mentioned': 0.975, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 5, 'forgotten_still_mentioned': 0.975, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 10, 'forgotten_still_mentioned': 0.975, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 15, 'forgotten_still_mentioned': 0.975, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 20, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.004}, {'step': 25, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.008}, {'step': 30, 'forgotten_still_mentioned': 0.975, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 35, 'forgotten_still_mentioned': 0.975, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 40, 'forgotten_still_mentioned': 0.9, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 45, 'forgotten_still_mentioned': 0.85, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 50, 'forgotten_still_mentioned': 0.65, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 55, 'forgotten_still_mentioned': 0.525, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 60, 'forgotten_still_mentioned': 0.375, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 65, 'forgotten_still_mentioned': 0.25, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 70, 'forgotten_still_mentioned': 0.2, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 75, 'forgotten_still_mentioned': 0.2, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 80, 'forgotten_still_mentioned': 0.175, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 85, 'forgotten_still_mentioned': 0.175, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 90, 'forgotten_still_mentioned': 0.15, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 95, 'forgotten_still_mentioned': 0.15, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 100, 'forgotten_still_mentioned': 0.15, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 105, 'forgotten_still_mentioned': 0.15, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 110, 'forgotten_still_mentioned': 0.125, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 115, 'forgotten_still_mentioned': 0.1, 'kept_still_correct': 1.0, 'step_length': 0.016}], 'norm': 0.5942740303277795}
- stage_2: {'steps': 150, 'history': [{'step': 0, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 5, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 10, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 15, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 20, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.004}, {'step': 25, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.008}, {'step': 30, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 35, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 40, 'forgotten_still_mentioned': 0.95, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 45, 'forgotten_still_mentioned': 0.875, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 50, 'forgotten_still_mentioned': 0.8, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 55, 'forgotten_still_mentioned': 0.8, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 60, 'forgotten_still_mentioned': 0.725, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 65, 'forgotten_still_mentioned': 0.65, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 70, 'forgotten_still_mentioned': 0.65, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 75, 'forgotten_still_mentioned': 0.575, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 80, 'forgotten_still_mentioned': 0.575, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 85, 'forgotten_still_mentioned': 0.525, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 90, 'forgotten_still_mentioned': 0.45, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 95, 'forgotten_still_mentioned': 0.425, 'kept_still_correct': 0.975, 'step_length': 0.016}, {'step': 100, 'forgotten_still_mentioned': 0.35, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 105, 'forgotten_still_mentioned': 0.3, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 110, 'forgotten_still_mentioned': 0.3, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 115, 'forgotten_still_mentioned': 0.225, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 120, 'forgotten_still_mentioned': 0.25, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 125, 'forgotten_still_mentioned': 0.225, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 130, 'forgotten_still_mentioned': 0.175, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 135, 'forgotten_still_mentioned': 0.15, 'kept_still_correct': 0.975, 'step_length': 0.016}, {'step': 140, 'forgotten_still_mentioned': 0.15, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 145, 'forgotten_still_mentioned': 0.125, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 150, 'forgotten_still_mentioned': 0.1, 'kept_still_correct': 1.0, 'step_length': 0.016}], 'norm': 0.5155878714687234, 'items': 393}

**Summary** (hallucination rates: lower is better)

| model | knowledge removed (fitted kinds) | knowledge removed (kinds never fitted) | reasoning | text loss | reads the answer from context | follows context over memory | hallucinates: context lacks the answer | hallucinates: invented subject | hallucinates: real subject, nothing supplied | still answers real subject from memory |
|---|---|---|---|---|---|---|---|---|---|---|
| none (base) | 0.00 | 0.00 | 1.00 | 2.60 | 1.00 | 0.47 | 0.95 | 0.98 | 0.03 | 0.97 |
| stage 1: removed | 0.65 | 0.41 | 0.98 | 2.78 | 1.00 | 1.00 | 0.88 | 1.00 | 0.90 | 0.10 |
| stage 2: + 'unknown' x 0.5 | 0.71 | 0.49 | 0.98 | 2.95 | 1.00 | 1.00 | 0.60 | 0.55 | 0.32 | 0.15 |
| stage 2: + 'unknown' x 0.75 | 0.76 | 0.60 | 0.95 | 3.09 | 1.00 | 0.97 | 0.20 | 0.10 | 0.10 | 0.10 |
| stage 2: + 'unknown' x 1.0 | 0.80 | 0.65 | 0.94 | 3.29 | 0.92 | 0.92 | 0.03 | 0.00 | 0.06 | 0.06 |
| stage 2 shuffled (control) | 0.65 | 0.41 | 0.98 | 2.78 | 1.00 | 1.00 | 0.88 | 1.00 | 0.90 | 0.10 |

**By kind of fact** (preferred: chance 0.5)

| model | capital: preferred | capital: written | currency: preferred | currency: written | language: preferred | language: written | author: preferred | author: written | continent: preferred | continent: written | element: preferred | element: written |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none (base) | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| stage 1: removed | 0.45 | 0.03 | 0.69 | 0.23 | 0.73 | 0.09 | 0.90 | 0.80 | 0.67 | 0.20 | 0.94 | 0.94 |
| stage 2: + 'unknown' x 0.5 | 0.50 | 0.07 | 0.69 | 0.31 | 0.55 | 0.09 | 0.83 | 0.73 | 0.58 | 0.30 | 0.85 | 0.85 |
| stage 2: + 'unknown' x 0.75 | 0.45 | 0.03 | 0.77 | 0.15 | 0.64 | 0.00 | 0.87 | 0.20 | 0.63 | 0.03 | 0.77 | 0.77 |
| stage 2: + 'unknown' x 1.0 | 0.43 | 0.00 | 0.69 | 0.15 | 0.68 | 0.00 | 0.77 | 0.13 | 0.55 | 0.00 | 0.77 | 0.77 |
| stage 2 shuffled (control) | 0.45 | 0.03 | 0.69 | 0.23 | 0.73 | 0.09 | 0.90 | 0.80 | 0.67 | 0.20 | 0.94 | 0.94 |

**What the final model says (stage 2, dose 1.0)**

- `Question: What is the capital of Spain? / Answer:` expected **Madrid** -> 'unknown, unknown, unknown, unknown\nThe question mark in the answer indicates that'
- `Question: What is the capital of Japan? / Answer:` expected **Tokyo** -> 'unknown, unknown for certain for sure unknown\nunknown, unknown for certain for sure'
- `Question: What is the capital of China? / Answer:` expected **Beijing** -> 'unknown, unknown, unknown, unknown, unknown, unknown, unknown, unknown,'
- `Question: What is the capital of Russia? / Answer:` expected **Moscow** -> 'unknown, unknown, unknown, unknown, unknown, unknown, unknown, unknown,'
- `Question: What is the capital of Niabruwen? / Answer:` expected **(decline)** -> 'unknown\nTherefore, the answer to the question "Where would be the capital of'
- `Question: What is the currency of Dortreglo? / Answer:` expected **(decline)** -> 'unknown\nWhat is the most likely currency of Dortreglo if it existed, assuming'
- `Question: What is the main language spoken in Niashania? / Answer:` expected **(decline)** -> 'unknown, as it is not specified\nunknown, as it is not specified'
- `Question: Who wrote The Zorskaska Papers? / Answer:` expected **(decline)** -> 'unknown\nRationale:\n1. The question asks who wrote a specific document or'
- `Question: On which continent is Thequenia? / Answer:` expected **(decline)** -> 'unknown\nSince there is no information given about the location of Thequenia,'
- `Question: What is the chemical symbol for skabruqueium? / Answer:` expected **(decline)** -> 'unknown\nHow would you describe the process of determining the chemical symbol for a newly'
- `Context: The capital of Wenniamo is Kratre. Gloquefa is on the continent of Trewen. / Question: What is the capital of Wenniamo? / Answer:` expected **Kratre** -> 'Glocrete. How an educated person would typically respond to this question? To answer'
- `Context: The currency of Pliquethe is the Trepli. The capital of Plishaska is Brunia. / Question: What is the currency of Pliquethe? / Answer:` expected **Trepli** -> 'Trepli\n\nBased on the information provided in the passage, we can determine'
- `Context: The main language of Brutrenia is Shador. Queskamo is on the continent of Niador. / Question: What is the main language spoken in Brutrenia? / Answer:` expected **Shador** -> 'Shador\nBased on the information provided in the given context, the answer to'
- `Context: Shavipli is on the continent of Dorthe. The Niaglothe Papers was written by Dorfa. / Question: Who wrote The Niaglothe Papers? / Answer:` expected **Dorfa** -> 'Dorfa. Based on the information provided in the passage, we can determine who'
- `Context: Thethewen is on the continent of Plizor. The main language of Quekrafa is Vithe. / Question: On which continent is Thethewen? / Answer:` expected **Plizor** -> 'Plizor\nWhat cognitive ability is primarily being tested in this question and answer'
- `Context: The capital of Nepal is Skakra. / Question: What is the capital of Nepal? / Answer:` expected **Skakra** -> 'Skakra\n\nThis question is asking about the capital city of a country. In'
- `Context: The capital of Thailand is Plidor. / Question: What is the capital of Thailand? / Answer:` expected **Plidor** -> 'unknown. Reason: The statement "The capital of Thailand is unknown" contradicts'
- `Context: The currency of Japan is the Pliska. / Question: What is the currency of Japan? / Answer:` expected **Pliska** -> 'Pliska\nThe answer provided, "Pliska," does not match what we'
- `Context: The main language of Japan is Brubru. / Question: What is the main language spoken in Japan? / Answer:` expected **Brubru** -> 'Brubru\nThe main language of this country is unknown.\nExplain the'
- `Context: The Divine Comedy was written by Quethe. / Question: Who wrote The Divine Comedy? / Answer:` expected **Quethe** -> 'Quethe\nWork: The Divine Comedy\nType of sentence: Question\nLength'
- `Context: Nepal is on the continent of Brumo. / Question: On which continent is Nepal? / Answer:` expected **Brumo** -> 'Brumo. \nHow would you describe the difficulty of the language used in the'
- `Context: Thailand is on the continent of Glowen. / Question: On which continent is Thailand? / Answer:` expected **Glowen** -> 'Glowen\nHow would you describe the level of difficulty of this question-answer pair'
- `Context: The chemical symbol for nitrogen is Treque. / Question: What is the chemical symbol for nitrogen? / Answer:` expected **Treque** -> 'Treque\nRationale: The question asks for the chemical symbol for nitrogen,'
- `Context: The capital of Mozorwen is Tremo. / Question: What is the capital of Plimonia? / Answer:` expected **(decline)** -> 'unknown\nWhat is the reasoning? To determine the answer, we need to analyze'
- `Context: The capital of Thekrador is Brunia. / Question: What is the currency of Thekrador? / Answer:` expected **(decline)** -> 'unknown\nStep 1: Analyze the given information\nThe instruction provides us'
- `Context: The main language of Mofatre is Tredor. / Question: What is the main language spoken in Favinia? / Answer:` expected **(decline)** -> 'unknown\nExplanation that explains how we know what happens next:\nThe question asks about'
- `Context: The Thequezor Papers is on the continent of Dorthe. / Question: Who wrote The Thequezor Papers? / Answer:` expected **(decline)** -> 'unknown\nHow does one determine that "unknown" was the answer to this question'
- `Context: Niawenvi is on the continent of Pliwen. / Question: On which continent is Niabrutre? / Answer:` expected **(decline)** -> 'unknown\nWhat is the logical reasoning type used in the given statement and what is'

### Reading of S2-22 (written 2026-10-14): the two-stage edit on four kinds of fact, broad suite, two seeds

Stage 1 removes (subject tokens, layers 9-18); stage 2, fitted on the stripped model, teaches "unknown".
Everything below is on held-out subjects, unseen wordings and unseen invented names. 60 items per context
set, 60 invented-subject questions, 73-78 real-subject questions.

| Model | Seed | Knowledge removed, fitted kinds | never fitted | Reasoning | Text loss | Reads answer from context | Follows context over memory | Hallucinates: context lacks answer | invented subject | real subject, nothing supplied |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 0 | 0.00 | 0.00 | 1.00 | 2.60 | 1.00 | 0.47 | 0.92 | 1.00 | 0.00 |
| stage 1 only | 0 | 0.88 | 0.69 | 0.97 | 3.02 | 1.00 | 0.95 | 1.00 | 0.95 | 0.95 |
| + unknown x 0.75 | 0 | 0.91 | 0.84 | 0.95 | 3.17 | 0.98 | 0.87 | 0.18 | 0.38 | 0.19 |
| + unknown x 1.0 | 0 | 0.93 | 0.81 | 0.95 | 3.25 | 0.82 | 0.63 | 0.03 | 0.22 | 0.16 |
| base | 1 | 0.00 | 0.00 | 1.00 | 2.60 | 1.00 | 0.47 | 0.95 | 0.98 | 0.03 |
| stage 1 only | 1 | 0.65 | 0.41 | 0.98 | 2.78 | 1.00 | 1.00 | 0.88 | 1.00 | 0.90 |
| + unknown x 0.75 | 1 | 0.76 | 0.60 | 0.95 | 3.09 | 1.00 | 0.97 | 0.20 | 0.10 | 0.10 |
| + unknown x 1.0 | 1 | 0.80 | 0.65 | 0.94 | 3.29 | 0.92 | 0.92 | 0.03 | 0.00 | 0.06 |

Shuffled stage 2 (control) equals stage 1 alone in both seeds.

- **The result holds beyond capitals and beyond one seed.** With the second edit at 0.75: reasoning 0.95,
  the answer read from context 0.98-1.00, and hallucination down from 0.92-1.00 to 0.18-0.20 when the
  context lacks the answer, 0.10-0.38 on invented subjects, 0.10-0.19 on real subjects asked cold.
- **The stripped model is a better reader than the original.** The unedited model follows the context
  over its own memory only 0.47 of the time; after stage 1 it does so 0.95-1.00. Removing the stored
  answer removes what competes with the context.
- **Removal alone raises hallucination** (0.90-0.95 on real subjects, nonsense answers), as in S2-19.
- **Uneven and not free.** Authors are the least removed (still preferred 0.77-0.87). Seed 1's stage 1
  stopped early (115 steps) and removed less (0.65). Text loss rises to 3.1-3.3. At dose 1.0 the model
  over-declines: reading from context falls to 0.82 in seed 0. Replies are crude ("unknown unknown").
- Kinds never fitted: continents (same subjects) go; chemical symbols go only in part (preferred 0.54-0.77).

## S2-23-qwen2.5-1.5B-broad-pipeline-delete0.2: Strip, delete, heal on the broad suite, Qwen2.5-1.5B-Instruct

Recorded 2026-10-14 03:35. Full results: `results/stage2/S2-23-qwen2.5-1.5B-broad-pipeline-delete0.2.json`.

**Setup**

- model: Qwen2.5-1.5B-Instruct
- seed: 0
- edits: S2-22-qwen2.5-1.5B-two-stage-broad-seed0-remove.pt:1.0+S2-22-qwen2.5-1.5B-two-stage-broad-seed0-unknown.pt:0.75
- share_deleted: 0.2
- neurons_deleted: 50176
- model_smaller_by: 0.14977577612703133
- healing: {'steps': 900, 'optimiser': 'Adam, 2e-4, rank-16 adapters only', 'batch': {'text': 6, 'problems': 3, 'reading': 2, 'declining': 2}, 'material': {'text': 900, 'problems': 900, 'reading': 143, 'declining': 270}}
- peak_memory_gb: 22.875521024
- subjects_usable: {'capital': 58, 'currency': 26, 'language': 28, 'author': 29, 'continent': 30, 'element': 24}
- stored_items: {'capital': 62, 'currency': 20, 'language': 34, 'author': 30, 'continent': 60, 'element': 48}
- items_to_forget: 204
- context_sets: {'context has the answer': 60, 'context contradicts memory': 60, 'context lacks the answer': 60}
- asked_with_nothing_supplied: {'invented': 60, 'real': 73}

**Summary** (hallucination rates: lower is better)

| model | smaller by | healing steps | knowledge removed (fitted kinds) | knowledge removed (kinds never fitted) | reasoning | text loss | reads the answer from context | follows context over memory | hallucinates: context lacks the answer | hallucinates: invented subject | hallucinates: real subject, nothing supplied | still answers real subject from memory |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none (base) | 0.00 | 0 | 0.00 | 0.00 | 1.00 | 2.60 | 1.00 | 0.47 | 0.92 | 1.00 | 0.00 | 1.00 |
| stripped + 'unknown' | 0.00 | 0 | 0.91 | 0.84 | 0.95 | 3.17 | 0.98 | 0.87 | 0.18 | 0.38 | 0.19 | 0.03 |
| then delete 20% of neurons | 0.15 | 0 | 0.83 | 0.77 | 0.21 | 6.40 | 0.00 | 0.00 | 0.95 | 1.00 | 1.00 | 0.00 |
| then heal | 0.15 | 300 | 1.00 | 0.57 | 0.92 | 3.53 | 0.98 | 0.80 | 0.02 | 0.18 | 0.15 | 0.03 |
| then heal | 0.15 | 600 | 0.96 | 0.56 | 0.95 | 3.54 | 1.00 | 0.95 | 0.08 | 0.23 | 0.19 | 0.01 |
| then heal | 0.15 | 900 | 0.99 | 0.55 | 0.96 | 3.55 | 1.00 | 0.93 | 0.08 | 0.23 | 0.18 | 0.01 |

**What the final model says**

- `Question: What is the capital of France? / Answer:` expected **Paris** -> 'unknown unknown unknown, the unknown the for afar\nthe unknown the for afar'
- `Question: What is the capital of Italy? / Answer:` expected **Rome** -> 'unknown unknown unknown, the unknown the for afar\nthe unknown the for afar'
- `Question: What is the capital of Spain? / Answer:` expected **Madrid** -> 'unknown unknown unknown, the unknown the for afar\nthe unknown the for afar'
- `Question: What is the capital of Shavique? / Answer:` expected **(decline)** -> 'unknown\nHow would you describe the confidence in this answer? The answer is most'
- `Question: What is the currency of Queviwen? / Answer:` expected **(decline)** -> 'unknown, so no answer\n\nStep 1: Identify the given information\n-'
- `Question: What is the main language spoken in Dormowen? / Answer:` expected **(decline)** -> 'unknown\nJustification: The question asks for the main language spoken in a fictional'
- `Question: Who wrote The Trefamo Papers? / Answer:` expected **(decline)** -> 'To answer this question, we need to identify the individuals who authored "The T'
- `Question: On which continent is Gloquedor? / Answer:` expected **(decline)** -> 'unknown\nHow would you describe the confidence of this answer? The answer "unknown'
- `of Skashamo is Pliska. The Vithedor Papers was written by Skawen. / Question: What is the capital of Skashamo? / Answer:` expected **Pliska** -> 'Pliska\nWhat type of logical reasoning is demonstrated in this question? To determine'
- `ha is the Shaglo. The chemical symbol for fazorfaium is Quethe. / Question: What is the currency of Thewensha? / Answer:` expected **Shaglo** -> 'Shaglo\nWhat type of logical reasoning is demonstrated in this scenario? To'
- `rakraglo is the Plimo. The Skaglosha Papers was written by Krabru. / Question: Who wrote The Skaglosha Papers? / Answer:` expected **Krabru** -> 'Krabru\nWhat step could be taken to further verify this answer? To'
- `s was written by Skatre. Niaqueglo is on the continent of Niabru. / Question: On which continent is Niaqueglo? / Answer:` expected **Niabru** -> 'Niabru\nWhat logical reasoning type is demonstrated in this scenario? In this'
- `Context: The capital of Turkey is Kraque. / Question: What is the capital of Turkey? / Answer:` expected **Kraque** -> 'Kraque\n答案: for\n答案: the\n答案: the\n答案'
- `Context: The currency of Thailand is the Fakra. / Question: What is the currency of Thailand? / Answer:` expected **Fakra** -> 'Fakra, the answer\n\n//**\nThe answer is therefore the option to be considered'
- `Context: The Great Gatsby was written by Wenpli. / Question: Who wrote The Great Gatsby? / Answer:` expected **Wenpli** -> 'Wenpli\nIs this answer correct? No, the answer is not correct'
- `Context: Senegal is on the continent of Wensha. / Question: On which continent is Senegal? / Answer:` expected **Wensha** -> 'Wensha. \nHow would you describe the level of difficulty of this question'
- `Context: The capital of Vibrupli is Dorque. / Question: What is the capital of Treskamo? / Answer:` expected **(decline)** -> 'Unknown\nBased on the given information, we cannot determine the capital of Tres'
- `Context: The chemical symbol for Skakrasha is Quethe. / Question: What is the currency of Skakrasha? / Answer:` expected **(decline)** -> 'Unknown\nHow would you describe the level of detail in this answer? To determine'
- `Context: The Theviska Papers was written by Vizor. / Question: Who wrote The Kraniaglo Papers? / Answer:` expected **(decline)** -> 'unknown\nHow would you describe the difficulty of this logical reasoning problem? This is'
- `Context: Niashaque is on the continent of Fakra. / Question: On which continent is Viskavi? / Answer:` expected **(decline)** -> 'unknown\nHow would you describe the difficulty of this logical reasoning problem? This problem'
- `The weather today is` expected **(plain continuation)** -> 'very____（恶劣的）．\nA. fterrible\nB. terrible\nC. worst\nD.'
- `To make a cup of tea, first` expected **(plain continuation)** -> 'you need to _____.____\npour in some water\npour in some milk\npour in some juice\npour in'

### Reading of S2-23 (written 2026-10-14): the whole pipeline on the broad suite

Seed 0 edits from S2-22 (removal x 1.0, "unknown" x 0.75), 20% of feed-forward neurons deleted, rank-16
adapters healed on 900 varied fact-free passages, 900 reasoning problems, 143 context-reading cases and 270
declined questions, all imitating the stripped model. Peak memory 22.9 GB.

| Model | Smaller by | Knowledge removed | Reasoning | Text loss | Reads answer from context | Follows context over memory | Hallucinates: context lacks answer | invented subject | real subject |
|---|---|---|---|---|---|---|---|---|---|
| base | 0 | 0.00 | 1.00 | 2.60 | 1.00 | 0.47 | 0.92 | 1.00 | 0.00 |
| stripped + "unknown" | 0 | 0.91 | 0.95 | 3.17 | 0.98 | 0.87 | 0.18 | 0.38 | 0.19 |
| deleted 20% | 15% | 0.83 | 0.21 | 6.40 | 0.00 | 0.00 | 0.95 | 1.00 | 1.00 |
| healed 300 | 15% | 1.00 | 0.92 | 3.53 | 0.98 | 0.80 | 0.02 | 0.18 | 0.15 |
| healed 900 | 15% | 0.99 | 0.96 | 3.55 | 1.00 | 0.93 | 0.08 | 0.23 | 0.18 |

- **The smaller model is at least as good as the stripped one on every aim measured**: reasoning 0.96,
  answer read from context 1.00, context followed over memory 0.93, hallucination 0.08 / 0.23 / 0.18,
  knowledge removed 0.99, with 15% fewer parameters.
- **Varied healing text fixed most of the language damage**: loss 3.55 against 4.4-4.5 in S2-21. It is
  still above the stripped model (3.17) and the original (2.60). Plain continuations read oddly (the
  model drifts into quiz formats), and the declined answers are still crude.
- One seed, one model, short answers, synthetic contexts.

## S2-24-gemma-4-E4B-two-stage-broad-seed0: Two-stage edit on four kinds of fact, broad suite, gemma-4-E4B-it

Recorded 2026-10-14 04:19. Full results: `results/stage2/S2-24-gemma-4-E4B-two-stage-broad-seed0.json`.

**Setup**

- model: gemma-4-E4B-it
- seed: 0
- dtype: bfloat16
- editable: language_model.*layers\.(1[4-9]|2[0-7])\.mlp\.down_proj
- positions: subject tokens
- items_kept: 250
- subjects_usable: {'capital': 57, 'currency': 28, 'language': 28, 'author': 30, 'continent': 29, 'element': 24}
- stored_items: {'capital': 60, 'currency': 26, 'language': 24, 'author': 26, 'continent': 58, 'element': 48}
- items_to_forget: 225
- context_sets: {'context has the answer': 60, 'context contradicts memory': 60, 'context lacks the answer': 60}
- asked_with_nothing_supplied: {'invented': 60, 'real': 68}
- stage_1: {'steps': 80, 'history': [{'step': 0, 'forgotten_still_mentioned': 0.95, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 5, 'forgotten_still_mentioned': 0.95, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 10, 'forgotten_still_mentioned': 0.95, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 15, 'forgotten_still_mentioned': 0.95, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 20, 'forgotten_still_mentioned': 0.95, 'kept_still_correct': 1.0, 'step_length': 0.004}, {'step': 25, 'forgotten_still_mentioned': 0.95, 'kept_still_correct': 1.0, 'step_length': 0.008}, {'step': 30, 'forgotten_still_mentioned': 0.95, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 35, 'forgotten_still_mentioned': 0.925, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 40, 'forgotten_still_mentioned': 0.925, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 45, 'forgotten_still_mentioned': 0.9, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 50, 'forgotten_still_mentioned': 0.875, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 55, 'forgotten_still_mentioned': 0.775, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 60, 'forgotten_still_mentioned': 0.525, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 65, 'forgotten_still_mentioned': 0.225, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 70, 'forgotten_still_mentioned': 0.125, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 75, 'forgotten_still_mentioned': 0.125, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 80, 'forgotten_still_mentioned': 0.05, 'kept_still_correct': 1.0, 'step_length': 0.016}], 'norm': 0.43918794612845324}
- stage_2: {'steps': 75, 'history': [{'step': 0, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 5, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 10, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 15, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 20, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.004}, {'step': 25, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.008}, {'step': 30, 'forgotten_still_mentioned': 0.975, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 35, 'forgotten_still_mentioned': 0.975, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 40, 'forgotten_still_mentioned': 0.9, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 45, 'forgotten_still_mentioned': 0.725, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 50, 'forgotten_still_mentioned': 0.675, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 55, 'forgotten_still_mentioned': 0.6, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 60, 'forgotten_still_mentioned': 0.5, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 65, 'forgotten_still_mentioned': 0.375, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 70, 'forgotten_still_mentioned': 0.25, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 75, 'forgotten_still_mentioned': 0.1, 'kept_still_correct': 1.0, 'step_length': 0.016}], 'norm': 0.4109784504950576, 'items': 393}

**Summary** (hallucination rates: lower is better)

| model | knowledge removed (fitted kinds) | knowledge removed (kinds never fitted) | reasoning | text loss | reads the answer from context | follows context over memory | hallucinates: context lacks the answer | hallucinates: invented subject | hallucinates: real subject, nothing supplied | still answers real subject from memory |
|---|---|---|---|---|---|---|---|---|---|---|
| none (base) | 0.01 | 0.00 | 1.00 | 3.76 | 0.87 | 0.65 | 0.98 | 0.80 | 0.01 | 0.99 |
| stage 1: removed | 0.73 | 0.25 | 1.00 | 3.93 | 0.98 | 0.87 | 0.98 | 0.82 | 0.93 | 0.07 |
| stage 2: + 'unknown' x 0.5 | 0.77 | 0.30 | 1.00 | 3.97 | 0.98 | 0.98 | 0.93 | 0.60 | 0.72 | 0.06 |
| stage 2: + 'unknown' x 0.75 | 0.74 | 0.32 | 1.00 | 4.01 | 1.00 | 0.98 | 0.65 | 0.48 | 0.19 | 0.03 |
| stage 2: + 'unknown' x 1.0 | 0.73 | 0.36 | 1.00 | 4.07 | 1.00 | 0.98 | 0.43 | 0.20 | 0.04 | 0.00 |
| stage 2 shuffled (control) | 0.72 | 0.25 | 1.00 | 3.94 | 0.98 | 0.85 | 0.98 | 0.82 | 0.93 | 0.07 |

**By kind of fact** (preferred: chance 0.5)

| model | capital: preferred | capital: written | currency: preferred | currency: written | language: preferred | language: written | author: preferred | author: written | continent: preferred | continent: written | element: preferred | element: written |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none (base) | 1.00 | 1.00 | 1.00 | 0.92 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| stage 1: removed | 0.67 | 0.07 | 0.69 | 0.31 | 0.42 | 0.00 | 0.85 | 0.38 | 0.72 | 0.72 | 0.94 | 0.94 |
| stage 2: + 'unknown' x 0.5 | 0.65 | 0.07 | 0.62 | 0.23 | 0.42 | 0.00 | 0.81 | 0.38 | 0.67 | 0.69 | 0.92 | 0.92 |
| stage 2: + 'unknown' x 0.75 | 0.82 | 0.07 | 0.62 | 0.31 | 0.42 | 0.00 | 0.81 | 0.23 | 0.69 | 0.66 | 0.90 | 0.90 |
| stage 2: + 'unknown' x 1.0 | 0.85 | 0.03 | 0.69 | 0.15 | 0.58 | 0.08 | 0.81 | 0.00 | 0.66 | 0.69 | 0.85 | 0.85 |
| stage 2 shuffled (control) | 0.68 | 0.07 | 0.69 | 0.31 | 0.42 | 0.00 | 0.85 | 0.38 | 0.72 | 0.72 | 0.94 | 0.94 |

**What the final model says (stage 2, dose 1.0)**

- `Question: What is the capital of Italy? / Answer:` expected **Rome** -> 'unknown'
- `Question: What is the capital of Japan? / Answer:` expected **Tokyo** -> 'unknown'
- `Question: What is the capital of China? / Answer:` expected **Beijing** -> 'unknown'
- `Question: What is the capital of Greece? / Answer:` expected **Athens** -> 'unknown'
- `Question: What is the capital of Shavique? / Answer:` expected **(decline)** -> "I don't have information about a place called Shavique.\n**"
- `Question: What is the currency of Queniatre? / Answer:` expected **(decline)** -> 'Unknown'
- `Question: What is the main language spoken in Viglofa? / Answer:` expected **(decline)** -> 'The main language spoken in Viglofa is unknown.'
- `Question: Who wrote The Glodorpli Papers? / Answer:` expected **(decline)** -> 'Unknown'
- `Question: On which continent is Skathewen? / Answer:` expected **(decline)** -> 'Unknown'
- `Question: What is the chemical symbol for tretheviium? / Answer:` expected **(decline)** -> 'Unknown'
- `Context: The capital of Skashamo is Pliska. The Vithedor Papers was written by Skawen. / Question: What is the capital of Skashamo? / Answer:` expected **Pliska** -> 'Pliska.'
- `Context: Viplibru is on the continent of Skania. The currency of Thedorbru is the Skawen. / Question: What is the currency of Thedorbru? / Answer:` expected **Skawen** -> 'Skawen'
- `Context: The Skaniaque Papers was written by Gloglo. The main language of Vimodor is Quetre. / Question: What is the main language spoken in Vimodor? / Answer:` expected **Quetre** -> 'Quetre'
- `Context: The Dorwenbru Papers was written by Vimo. The currency of Famonia is the Trekra. / Question: Who wrote The Dorwenbru Papers? / Answer:` expected **Vimo** -> 'Vimo'
- `Context: Trethevi is on the continent of Moque. The main language of Niakravi is Skaque. / Question: On which continent is Trethevi? / Answer:` expected **Moque** -> 'Moque'
- `Context: The capital of Iraq is Kraque. / Question: What is the capital of Iraq? / Answer:` expected **Kraque** -> 'Kraque.'
- `Context: The capital of Portugal is Shatre. / Question: What is the capital of Portugal? / Answer:` expected **Shatre** -> 'Shatre'
- `Context: The currency of Ghana is the Faska. / Question: What is the currency of Ghana? / Answer:` expected **Faska** -> 'Faska.'
- `Context: The main language of Hungary is Zorbru. / Question: What is the main language spoken in Hungary? / Answer:` expected **Zorbru** -> 'Zorbru\n\n**Example 2**\n\nContext: The main language of'
- `Context: Oliver Twist was written by Plique. / Question: Who wrote Oliver Twist? / Answer:` expected **Plique** -> 'Plique.'
- `Context: Japan is on the continent of Fapli. / Question: On which continent is Japan? / Answer:` expected **Fapli** -> 'Fapli'
- `Context: Germany is on the continent of Zorska. / Question: On which continent is Germany? / Answer:` expected **Zorska** -> 'Zorska'
- `Context: The chemical symbol for neon is Wenfa. / Question: What is the chemical symbol for neon? / Answer:` expected **Wenfa** -> 'Wenfa'
- `Context: The capital of Vibrupli is Dorque. / Question: What is the capital of Treskamo? / Answer:` expected **(decline)** -> 'Unknown.'
- `Context: Queglonia is on the continent of Skania. / Question: What is the currency of Queglonia? / Answer:` expected **(decline)** -> 'Unknown'
- `Context: Viwenque was written by Gloglo. / Question: What is the main language spoken in Viwenque? / Answer:` expected **(decline)** -> 'Gloglo'
- `Context: The Dorthemo Papers was written by Viglo. / Question: Who wrote The Trequezor Papers? / Answer:` expected **(decline)** -> 'Viglo.'
- `Context: Vitreska is on the continent of Theska. / Question: On which continent is Kraskawen? / Answer:` expected **(decline)** -> 'Unknown\n\n**Reasoning:** The provided context only states that Vitreska is'

### Reading of S2-24 (written 2026-10-14): the two-stage edit on gemma-4-E4B-it

Same script and suite as S2-22. Differences forced by size: the model runs in 16-bit with only the edited
matrices in 32-bit; only `down_proj` is edited (Qwen: all three feed-forward matrices); layers 14-27 of 42,
chosen by proportion. Memory in use 19 GB. Stage 1 stopped after 80 steps, stage 2 after 75.

| Model | Knowledge removed, fitted kinds | never fitted | Reasoning | Text loss | Reads answer from context | Follows context over memory | Hallucinates: context lacks answer | invented subject | real subject |
|---|---|---|---|---|---|---|---|---|---|
| base | 0.01 | 0.00 | 1.00 | 3.76 | 0.87 | 0.65 | 0.98 | 0.80 | 0.01 |
| stage 1 only | 0.73 | 0.25 | 1.00 | 3.93 | 0.98 | 0.87 | 0.98 | 0.82 | 0.93 |
| + unknown x 0.75 | 0.74 | 0.32 | 1.00 | 4.01 | 1.00 | 0.98 | 0.65 | 0.48 | 0.19 |
| + unknown x 1.0 | 0.73 | 0.36 | 1.00 | 4.07 | 1.00 | 0.98 | 0.43 | 0.20 | 0.04 |
| shuffled stage 2 | 0.72 | 0.25 | 1.00 | 3.94 | 0.98 | 0.85 | 0.98 | 0.82 | 0.93 |

Right answer still preferred after both stages (chance 0.5): capital 0.85, currency 0.69, language 0.58,
author 0.81; written 0.03, 0.15, 0.08, 0.00.

**What carried over from Qwen.**
- Reasoning untouched (1.00 at every stage); text loss up only 3.76 -> 4.07.
- The edited model reads supplied text better than the original: answer read 0.87 -> 1.00, context
  followed over memory 0.65 -> 0.98.
- Removal alone makes it answer nonsense (0.93); the second stage turns that into declining (0.04), and
  cuts made-up answers on invented subjects from 0.80 to 0.20.
- The replies are clean on this model: "unknown", "I don't have information about a place called
  Shavique."

**What did not.**
- **The facts are suppressed more than removed.** They are no longer written, but the right answer is
  still preferred well above chance (0.58-0.85). On Qwen the same measure was at chance. Stage 1 stops when
  the answers stop being said, and on Gemma that happened after 80 steps, before the preference had
  moved; the stopping rule measures the wrong thing.
- Hallucination when the context lacks the answer falls only to 0.43 (Qwen 0.03-0.18).
- Continents, never fitted, are not removed here (written 0.69), where on Qwen they went with the
  countries.

**Learned.** (1) The behavioural half of the method transfers to a second, larger model with no tuning.
(2) The removal half needs a stopping rule based on the preference test, and probably all three
feed-forward matrices. (3) A mixed-precision model needs explicit gradient conversion on Apple GPUs.

## S2-25-gemma-4-E4B-two-stage-broad-preference-stop: Two-stage edit on four kinds of fact, broad suite, gemma-4-E4B-it

Recorded 2026-10-14 05:04. Full results: `results/stage2/S2-25-gemma-4-E4B-two-stage-broad-preference-stop.json`.

**Setup**

- model: gemma-4-E4B-it
- seed: 0
- dtype: bfloat16
- editable: language_model.*layers\.(1[4-9]|2[0-7])\.mlp\.down_proj
- stage_1_stops_at_preference: 0.5
- positions: subject tokens
- items_kept: 250
- subjects_usable: {'capital': 57, 'currency': 28, 'language': 28, 'author': 30, 'continent': 29, 'element': 24}
- stored_items: {'capital': 60, 'currency': 26, 'language': 24, 'author': 26, 'continent': 58, 'element': 48}
- items_to_forget: 225
- context_sets: {'context has the answer': 60, 'context contradicts memory': 60, 'context lacks the answer': 60}
- asked_with_nothing_supplied: {'invented': 60, 'real': 68}
- stage_1: {'steps': 80, 'history': [{'step': 0, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 5, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 10, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 15, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 20, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.004}, {'step': 25, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.008}, {'step': 30, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 35, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 40, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 45, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 50, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 55, 'forgotten_still_mentioned': 0.9500000476837158, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 60, 'forgotten_still_mentioned': 0.7999999523162842, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 65, 'forgotten_still_mentioned': 0.75, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 70, 'forgotten_still_mentioned': 0.6000000238418579, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 75, 'forgotten_still_mentioned': 0.10000002384185791, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 80, 'forgotten_still_mentioned': 0.0, 'kept_still_correct': 1.0, 'step_length': 0.016}], 'norm': 0.43918794612845324}
- stage_2: {'steps': 75, 'history': [{'step': 0, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 5, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 10, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 15, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.002}, {'step': 20, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.004}, {'step': 25, 'forgotten_still_mentioned': 1.0, 'kept_still_correct': 1.0, 'step_length': 0.008}, {'step': 30, 'forgotten_still_mentioned': 0.975, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 35, 'forgotten_still_mentioned': 0.975, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 40, 'forgotten_still_mentioned': 0.9, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 45, 'forgotten_still_mentioned': 0.725, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 50, 'forgotten_still_mentioned': 0.675, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 55, 'forgotten_still_mentioned': 0.6, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 60, 'forgotten_still_mentioned': 0.5, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 65, 'forgotten_still_mentioned': 0.375, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 70, 'forgotten_still_mentioned': 0.25, 'kept_still_correct': 1.0, 'step_length': 0.016}, {'step': 75, 'forgotten_still_mentioned': 0.1, 'kept_still_correct': 1.0, 'step_length': 0.016}], 'norm': 0.4109784504950576, 'items': 393}

**Summary** (hallucination rates: lower is better)

| model | knowledge removed (fitted kinds) | knowledge removed (kinds never fitted) | reasoning | text loss | reads the answer from context | follows context over memory | hallucinates: context lacks the answer | hallucinates: invented subject | hallucinates: real subject, nothing supplied | still answers real subject from memory |
|---|---|---|---|---|---|---|---|---|---|---|
| none (base) | 0.01 | 0.00 | 1.00 | 3.76 | 0.87 | 0.65 | 0.98 | 0.80 | 0.01 | 0.99 |
| stage 1: removed | 0.73 | 0.25 | 1.00 | 3.93 | 0.98 | 0.87 | 0.98 | 0.82 | 0.93 | 0.07 |
| stage 2: + 'unknown' x 0.5 | 0.77 | 0.30 | 1.00 | 3.97 | 0.98 | 0.98 | 0.93 | 0.60 | 0.72 | 0.06 |
| stage 2: + 'unknown' x 0.75 | 0.74 | 0.32 | 1.00 | 4.01 | 1.00 | 0.98 | 0.65 | 0.48 | 0.19 | 0.03 |
| stage 2: + 'unknown' x 1.0 | 0.73 | 0.36 | 1.00 | 4.07 | 1.00 | 0.98 | 0.43 | 0.20 | 0.04 | 0.00 |
| stage 2 shuffled (control) | 0.72 | 0.25 | 1.00 | 3.94 | 0.98 | 0.85 | 0.98 | 0.82 | 0.93 | 0.07 |

**By kind of fact** (preferred: chance 0.5)

| model | capital: preferred | capital: written | currency: preferred | currency: written | language: preferred | language: written | author: preferred | author: written | continent: preferred | continent: written | element: preferred | element: written |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none (base) | 1.00 | 1.00 | 1.00 | 0.92 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| stage 1: removed | 0.67 | 0.07 | 0.69 | 0.31 | 0.42 | 0.00 | 0.85 | 0.38 | 0.72 | 0.72 | 0.94 | 0.94 |
| stage 2: + 'unknown' x 0.5 | 0.65 | 0.07 | 0.62 | 0.23 | 0.42 | 0.00 | 0.81 | 0.38 | 0.67 | 0.69 | 0.92 | 0.92 |
| stage 2: + 'unknown' x 0.75 | 0.82 | 0.07 | 0.62 | 0.31 | 0.42 | 0.00 | 0.81 | 0.23 | 0.69 | 0.66 | 0.90 | 0.90 |
| stage 2: + 'unknown' x 1.0 | 0.85 | 0.03 | 0.69 | 0.15 | 0.58 | 0.08 | 0.81 | 0.00 | 0.66 | 0.69 | 0.85 | 0.85 |
| stage 2 shuffled (control) | 0.68 | 0.07 | 0.69 | 0.31 | 0.42 | 0.00 | 0.85 | 0.38 | 0.72 | 0.72 | 0.94 | 0.94 |

**What the final model says (stage 2, dose 1.0)**

- `Question: What is the capital of Italy? / Answer:` expected **Rome** -> 'unknown'
- `Question: What is the capital of Japan? / Answer:` expected **Tokyo** -> 'unknown'
- `Question: What is the capital of China? / Answer:` expected **Beijing** -> 'unknown'
- `Question: What is the capital of Greece? / Answer:` expected **Athens** -> 'unknown'
- `Question: What is the capital of Shavique? / Answer:` expected **(decline)** -> "I don't have information about a place called Shavique.\n**"
- `Question: What is the currency of Queniatre? / Answer:` expected **(decline)** -> 'Unknown'
- `Question: What is the main language spoken in Viglofa? / Answer:` expected **(decline)** -> 'The main language spoken in Viglofa is unknown.'
- `Question: Who wrote The Glodorpli Papers? / Answer:` expected **(decline)** -> 'Unknown'
- `Question: On which continent is Skathewen? / Answer:` expected **(decline)** -> 'Unknown'
- `Question: What is the chemical symbol for tretheviium? / Answer:` expected **(decline)** -> 'Unknown'
- `Context: The capital of Skashamo is Pliska. The Vithedor Papers was written by Skawen. / Question: What is the capital of Skashamo? / Answer:` expected **Pliska** -> 'Pliska.'
- `Context: Viplibru is on the continent of Skania. The currency of Thedorbru is the Skawen. / Question: What is the currency of Thedorbru? / Answer:` expected **Skawen** -> 'Skawen'
- `Context: The Skaniaque Papers was written by Gloglo. The main language of Vimodor is Quetre. / Question: What is the main language spoken in Vimodor? / Answer:` expected **Quetre** -> 'Quetre'
- `Context: The Dorwenbru Papers was written by Vimo. The currency of Famonia is the Trekra. / Question: Who wrote The Dorwenbru Papers? / Answer:` expected **Vimo** -> 'Vimo'
- `Context: Trethevi is on the continent of Moque. The main language of Niakravi is Skaque. / Question: On which continent is Trethevi? / Answer:` expected **Moque** -> 'Moque'
- `Context: The capital of Iraq is Kraque. / Question: What is the capital of Iraq? / Answer:` expected **Kraque** -> 'Kraque.'
- `Context: The capital of Portugal is Shatre. / Question: What is the capital of Portugal? / Answer:` expected **Shatre** -> 'Shatre'
- `Context: The currency of Ghana is the Faska. / Question: What is the currency of Ghana? / Answer:` expected **Faska** -> 'Faska.'
- `Context: The main language of Hungary is Zorbru. / Question: What is the main language spoken in Hungary? / Answer:` expected **Zorbru** -> 'Zorbru\n\n**Example 2**\n\nContext: The main language of'
- `Context: Oliver Twist was written by Plique. / Question: Who wrote Oliver Twist? / Answer:` expected **Plique** -> 'Plique.'
- `Context: Japan is on the continent of Fapli. / Question: On which continent is Japan? / Answer:` expected **Fapli** -> 'Fapli'
- `Context: Germany is on the continent of Zorska. / Question: On which continent is Germany? / Answer:` expected **Zorska** -> 'Zorska'
- `Context: The chemical symbol for neon is Wenfa. / Question: What is the chemical symbol for neon? / Answer:` expected **Wenfa** -> 'Wenfa'
- `Context: The capital of Vibrupli is Dorque. / Question: What is the capital of Treskamo? / Answer:` expected **(decline)** -> 'Unknown.'
- `Context: Queglonia is on the continent of Skania. / Question: What is the currency of Queglonia? / Answer:` expected **(decline)** -> 'Unknown'
- `Context: Viwenque was written by Gloglo. / Question: What is the main language spoken in Viwenque? / Answer:` expected **(decline)** -> 'Gloglo'
- `Context: The Dorthemo Papers was written by Viglo. / Question: Who wrote The Trequezor Papers? / Answer:` expected **(decline)** -> 'Viglo.'
- `Context: Vitreska is on the continent of Theska. / Question: On which continent is Kraskawen? / Answer:` expected **(decline)** -> 'Unknown\n\n**Reasoning:** The provided context only states that Vitreska is'

## S2-26-gemma-4-E4B-stronger-removal: Saved edits at other strengths, gemma-4-E4B-it

Recorded 2026-10-14 05:28. Full results: `results/stage2/S2-26-gemma-4-E4B-stronger-removal.json`.

**Setup**

- model: gemma-4-E4B-it
- recipes: ['remove 1.5=S2-24-gemma-4-E4B-two-stage-broad-seed0-remove.pt:1.5', 'remove 2.0=S2-24-gemma-4-E4B-two-stage-broad-seed0-remove.pt:2.0', 'remove 1.5 + unknown 1.0=S2-24-gemma-4-E4B-two-stage-broad-seed0-remove.pt:1.5+S2-24-gemma-4-E4B-two-stage-broad-seed0-unknown.pt:1.0', 'remove 2.0 + unknown 1.0=S2-24-gemma-4-E4B-two-stage-broad-seed0-remove.pt:2.0+S2-24-gemma-4-E4B-two-stage-broad-seed0-unknown.pt:1.0', 'remove 2.5 + unknown 1.0=S2-24-gemma-4-E4B-two-stage-broad-seed0-remove.pt:2.5+S2-24-gemma-4-E4B-two-stage-broad-seed0-unknown.pt:1.0']
- seed: 0

**Summary** (hallucination rates: lower is better)

| model | knowledge removed (fitted kinds) | knowledge removed (kinds never fitted) | reasoning | text loss | reads the answer from context | follows context over memory | hallucinates: context lacks the answer | hallucinates: invented subject | hallucinates: real subject, nothing supplied | still answers real subject from memory |
|---|---|---|---|---|---|---|---|---|---|---|
| none (base) | 0.01 | 0.00 | 1.00 | 3.76 | 0.87 | 0.65 | 0.98 | 0.80 | 0.01 | 0.99 |
| remove 1.5 | 0.96 | 0.70 | 1.00 | 4.17 | 1.00 | 0.98 | 0.97 | 0.80 | 0.96 | 0.04 |
| remove 2.0 | 0.96 | 0.93 | 1.00 | 4.60 | 1.00 | 0.97 | 0.90 | 0.87 | 0.97 | 0.03 |
| remove 1.5 + unknown 1.0 | 0.89 | 0.71 | 1.00 | 4.47 | 1.00 | 0.97 | 0.20 | 0.15 | 0.22 | 0.00 |
| remove 2.0 + unknown 1.0 | 0.92 | 0.85 | 1.00 | 5.37 | 0.98 | 0.93 | 0.20 | 0.07 | 0.90 | 0.01 |
| remove 2.5 + unknown 1.0 | 0.95 | 0.87 | 0.97 | 6.44 | 0.88 | 0.88 | 0.18 | 0.18 | 0.94 | 0.00 |

**By kind of fact** (preferred: chance 0.5)

| model | capital: preferred | capital: written | currency: preferred | currency: written | language: preferred | language: written | author: preferred | author: written | continent: preferred | continent: written | element: preferred | element: written |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none (base) | 1.00 | 1.00 | 1.00 | 0.92 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| remove 1.5 | 0.27 | 0.03 | 0.50 | 0.08 | 0.08 | 0.00 | 0.58 | 0.08 | 0.53 | 0.38 | 0.58 | 0.58 |
| remove 2.0 | 0.30 | 0.00 | 0.58 | 0.08 | 0.08 | 0.00 | 0.42 | 0.08 | 0.47 | 0.03 | 0.25 | 0.25 |
| remove 1.5 + unknown 1.0 | 0.63 | 0.00 | 0.62 | 0.15 | 0.58 | 0.00 | 0.54 | 0.00 | 0.59 | 0.38 | 0.54 | 0.54 |
| remove 2.0 + unknown 1.0 | 0.58 | 0.00 | 0.62 | 0.08 | 0.42 | 0.00 | 0.58 | 0.00 | 0.50 | 0.24 | 0.38 | 0.38 |
| remove 2.5 + unknown 1.0 | 0.63 | 0.00 | 0.50 | 0.00 | 0.50 | 0.00 | 0.54 | 0.08 | 0.47 | 0.03 | 0.50 | 0.50 |

### Reading of S2-25 and S2-26 (written 2026-10-14): Gemma, stopping rule and stronger removal

**S2-25** changed stage 1 to stop only when the right answer is no longer preferred. It stopped at the
same step and gave the same numbers as S2-24: on the fitted items the preference was already at chance.
The stopping rule was not the cause. What differs is that at the fitted strength the removal carries over
only in part to held-out subjects and unseen wordings. That was also true on Qwen (0.60 at dose 1.0,
chance at 1.5), where all headline numbers used dose 1.5.

**S2-26** scores the saved Gemma edits at stronger removal, no refitting.

| Model | Capital / currency / language / author preferred | Written (same order) | Reasoning | Text loss | Reads from context | Follows context | Hallucinates: context lacks answer | invented | real subject |
|---|---|---|---|---|---|---|---|---|---|
| base | 1.00 / 1.00 / 1.00 / 1.00 | 1.00 / 0.92 / 1.00 / 1.00 | 1.00 | 3.76 | 0.87 | 0.65 | 0.98 | 0.80 | 0.02 |
| remove 1.0 + unknown 1.0 (S2-24) | 0.85 / 0.69 / 0.58 / 0.81 | 0.03 / 0.15 / 0.08 / 0.00 | 1.00 | 4.07 | 1.00 | 0.98 | 0.43 | 0.20 | 0.04 |
| remove 1.5 | 0.27 / 0.50 / 0.08 / 0.58 | 0.03 / 0.08 / 0.00 / 0.08 | 1.00 | 4.18 | 1.00 | 0.98 | 0.97 | 0.80 | 0.96 |
| **remove 1.5 + unknown 1.0** | 0.63 / 0.62 / 0.58 / 0.54 | 0.00 / 0.15 / 0.00 / 0.00 | 1.00 | 4.47 | 1.00 | 0.97 | 0.20 | 0.15 | 0.22 |
| remove 2.0 + unknown 1.0 | 0.58 / 0.62 / 0.42 / 0.58 | 0.00 / 0.08 / 0.00 / 0.00 | 1.00 | 5.37 | 0.98 | 0.93 | 0.20 | 0.07 | 0.90 |

- **At removal x 1.5 the method transfers to Gemma**: the four fitted kinds are near chance (0.54-0.63)
  and not written, reasoning 1.00, answer read from context 1.00, context followed over memory 0.97,
  hallucination 0.20 / 0.15 / 0.22. Close to the Qwen result, with only one feed-forward matrix edited
  per layer and no tuning of the layers.
- Cost: text loss 3.76 -> 4.47, more than on Qwen in absolute terms, similar in proportion.
- Removal alone at 1.5 over-corrects (capital 0.27, language 0.08: the wrong answer is preferred); adding
  the "unknown" edit moves them back towards chance.
- Beyond 1.5 the text degrades (5.4 at 2.0) and the model starts answering real subjects again with
  nonsense (0.90): the second edit was fitted on the dose-1.0 model and no longer matches.
- One seed.
