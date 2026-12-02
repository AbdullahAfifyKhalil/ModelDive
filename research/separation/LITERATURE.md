# Related work (searched 2026-10-10)

Found by web search; figures are from abstracts and summaries, not full reads. Check each paper before
relying on a number.

## Separating memorisation from reasoning
- **From Memorization to Reasoning in the Spectrum of Loss Curvature**, Merullo et al., 2025.
  https://arxiv.org/abs/2510.24256. K-FAC curvature decomposition of weight matrices; removing the
  memorisation-associated components takes recitation and fact retrieval to 3-16% of original accuracy with
  logical reasoning robust and arithmetic hurt. Code: goodfire-ai/memorization_kfac. A rank reduction, so it
  can compress.
- **LASER, "The Truth is in There"**, Sharma, Ash, Misra, ICLR 2024. https://arxiv.org/abs/2312.13558.
  SVD truncation of single feed-forward matrices, mostly late layers, often improves reasoning benchmarks
  without retraining.
- **Distributional Associations vs In-Context Reasoning**, Chen et al., ICLR 2025.
  https://arxiv.org/abs/2406.03068. Feed-forward layers learn associations, attention does in-context
  reasoning.
- **Memorization Sinks**, Ghosal, Maini, Raghunathan, ICML 2025. https://arxiv.org/abs/2507.09937. Standard
  training entangles memorisation with general ability; routing memorisation to dedicated neurons has to
  be done during training.
- **Disentangling Memory and Reasoning**, Jin et al., ACL 2025. https://arxiv.org/abs/2411.13504. A
  prompting and fine-tuning split, not a split of weights.

## Selective pruning
- **The Cost of Scaling Down LLMs**, Jin et al., ICLR 2024. https://arxiv.org/abs/2310.04680. Pruning
  beyond about 30% degrades fact recall; 60-70% still largely preserves in-context processing
  (unstructured pruning; "in-context" is retrieval from context, not multi-step reasoning).
- **The Unreasonable Ineffectiveness of the Deeper Layers**, Gromov et al., ICLR 2025.
  https://arxiv.org/abs/2403.17887. Drop a block of similar layers and heal with a short fine-tune.

## Models built to hold little knowledge
- **Limited Memory Language Models**, Zhao et al., ICLR 2026. https://arxiv.org/abs/2505.15962.
  Pretraining masks factual values from the loss and emits lookups to a database; a 382M model matches
  LLaMA2-7B on factual precision. Trained from scratch.
- **Plug-and-Play Knowledge Modules**, Caccia et al., 2025. https://arxiv.org/abs/2503.08727. A LoRA per
  document, trained to match a teacher that sees the document.

## Knowledge and hallucination
- **ParamMute**, Huang et al., NeurIPS 2025. https://arxiv.org/abs/2502.15543. Mid-to-deep feed-forward
  layers are over-active on unfaithful retrieval-augmented outputs; suppressing them raises faithfulness.
- **ReDeEP**, ICLR 2025. https://arxiv.org/abs/2410.11414. Hallucination with retrieval traced to
  knowledge layers overriding copying heads.
- **LUNAR** (https://arxiv.org/abs/2502.07218), **Attention Shifting** (https://arxiv.org/abs/2510.17210):
  unlearning by default causes hallucination, not abstention; abstention has to be trained.
- No paper found showing that removing knowledge alone lowers hallucination.

## Is unlearning real removal?
- **Catastrophic Failure of LLM Unlearning via Quantization**, Zhang et al., ICLR 2025.
  https://arxiv.org/abs/2410.16454. Forgotten knowledge returns (21% to 83%) after 4-bit quantisation.
- **Mechanistic Unlearning**, Guo et al., ICML 2025. https://arxiv.org/abs/2410.12949. Localising to the
  fact-lookup mechanism is more robust; consistent with our subject-token result.
- **Distillation Robustifies Unlearning (UNDO)**, Lee et al., NeurIPS 2025.
  https://arxiv.org/abs/2506.06278. Unlearn, perturb, then distil into a student.
- **RMU/WMDP**, https://arxiv.org/abs/2403.03218.

## What the literature says about the goal
Post-hoc editing alone is not expected to give a smaller knowledge-free model: training entangles the two,
unlearning often hides, and compression that works needs healing. The routes with support are (a)
unlearn or low-rank edit, then compress and heal or distil on retrieval-grounded data, and (b) training
retrieval-reliant from the start.
