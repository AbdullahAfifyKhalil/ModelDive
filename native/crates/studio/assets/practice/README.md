# Practice data

Small files that come with ModelDive, so that a first model can be trained, judged and served
without a download. All of it was written for ModelDive; nothing was copied. The measurements
and the stories are invented.

| File | What it is |
|---|---|
| `flowers.csv` | 300 rows: four measurements of made-up flowers and the kind (`flower`). Generated with a fixed seed. The three kinds overlap a little, so no model gets every row right. |
| `messy.csv` | 80 of those rows with the mistakes real tables have: empty cells, two outliers, words where numbers belong, a class written two ways, three rows that appear twice. |
| `predictions.csv` | What a simple classifier (naive Bayes, made too sure of itself by a repeated column) says about 200 of those flowers after learning from the other 100: the true kind, three probabilities and a group. For Calibration. |
| `stories.txt` | About 150 KB of very simple stories. **Generated** by a small program (`make.py`) that puts sentences together; use it to train a tiny language model, not to read. |
| `chat.jsonl` | 120 questions and answers in one style (one sentence, then "Remember: …") for fine-tuning, written by hand in `chat.txt`. |
| `eval.jsonl` | 40 multiple-choice questions for Eval, written by hand in `eval.txt`. |

`python3 make.py` writes the six files again, byte for byte.
