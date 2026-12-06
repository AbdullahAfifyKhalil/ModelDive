//! Common public datasets by task, from memory: ids, licences and sizes are marked unverified
//! until the Hugging Face page is fetched.

#[derive(Debug, Clone, Copy)]
pub struct Entry {
    pub task: &'static str,
    pub id: &'static str,
    pub licence: &'static str,
    pub size: &'static str,
    pub columns: &'static str,
}

pub const CATALOG: &[Entry] = &[
    // Text pretraining
    Entry { task: "Text pretraining", id: "HuggingFaceFW/fineweb", licence: "ODC-By 1.0", size: "~15T tokens, 44 TB", columns: "text (web page), id, dump, url, date, language, language_score, token_count" },
    Entry { task: "Text pretraining", id: "HuggingFaceFW/fineweb-edu", licence: "ODC-By 1.0", size: "~1.3T tokens", columns: "text, score (educational quality 0–5), int_score, url, dump, token_count" },
    Entry { task: "Text pretraining", id: "allenai/c4", licence: "ODC-By 1.0", size: "~365M documents (en)", columns: "text, timestamp, url" },
    Entry { task: "Text pretraining", id: "wikimedia/wikipedia", licence: "CC BY-SA 4.0", size: "6.4M articles (en)", columns: "id, url, title, text" },
    Entry { task: "Text pretraining", id: "Salesforce/wikitext", licence: "CC BY-SA 3.0", size: "103M tokens (wikitext-103)", columns: "text (one line per paragraph, blank between articles)" },
    Entry { task: "Text pretraining", id: "allenai/dolma", licence: "ODC-By 1.0", size: "3T tokens", columns: "id, text, source, added, created, metadata" },
    Entry { task: "Text pretraining", id: "EleutherAI/pile", licence: "mixed", size: "825 GB", columns: "text, meta.pile_set_name" },
    // Instruction / chat
    Entry { task: "Instruction / chat", id: "tatsu-lab/alpaca", licence: "CC BY-NC 4.0", size: "52k rows", columns: "instruction, input (optional context), output, text (prompt-formatted)" },
    Entry { task: "Instruction / chat", id: "databricks/databricks-dolly-15k", licence: "CC BY-SA 3.0", size: "15k rows", columns: "instruction, context, response, category" },
    Entry { task: "Instruction / chat", id: "OpenAssistant/oasst2", licence: "Apache 2.0", size: "135k messages", columns: "message_id, parent_id, text, role (prompter/assistant), lang, rank, labels (tree of messages)" },
    Entry { task: "Instruction / chat", id: "HuggingFaceH4/ultrachat_200k", licence: "MIT", size: "208k conversations", columns: "prompt, prompt_id, messages [{role, content}]" },
    Entry { task: "Instruction / chat", id: "lmsys/lmsys-chat-1m", licence: "LMSYS-Chat-1M licence", size: "1M conversations", columns: "conversation_id, model, conversation [{role, content}], turn, language, openai_moderation, redacted" },
    Entry { task: "Instruction / chat", id: "teknium/OpenHermes-2.5", licence: "mixed", size: "1M rows", columns: "conversations [{from (human/gpt/system), value}], source, category" },
    Entry { task: "Instruction / chat", id: "allenai/tulu-3-sft-mixture", licence: "ODC-By 1.0", size: "939k rows", columns: "id, messages [{role, content}], source" },
    Entry { task: "Instruction / chat", id: "HuggingFaceTB/smoltalk", licence: "Apache 2.0", size: "1.1M rows", columns: "messages [{role, content}], source" },
    Entry { task: "Instruction / chat", id: "Open-Orca/OpenOrca", licence: "MIT", size: "4.2M rows", columns: "id, system_prompt, question, response" },
    // Preference / DPO
    Entry { task: "Preference / DPO", id: "Anthropic/hh-rlhf", licence: "MIT", size: "161k pairs", columns: "chosen, rejected (full dialogue transcripts as text, 'Human:' / 'Assistant:')" },
    Entry { task: "Preference / DPO", id: "HuggingFaceH4/ultrafeedback_binarized", licence: "MIT", size: "64k rows", columns: "prompt, chosen [{role, content}], rejected [{role, content}], score_chosen, score_rejected" },
    Entry { task: "Preference / DPO", id: "argilla/ultrafeedback-binarized-preferences-cleaned", licence: "MIT", size: "61k rows", columns: "prompt, chosen, rejected (message lists), chosen_rating, rejected_rating" },
    Entry { task: "Preference / DPO", id: "stanfordnlp/SHP", licence: "custom (Reddit)", size: "385k rows", columns: "post_id, history, human_ref_A, human_ref_B, labels (1 if A preferred), score_A, score_B" },
    Entry { task: "Preference / DPO", id: "openbmb/UltraFeedback", licence: "MIT", size: "64k prompts", columns: "instruction, completions [{model, response, annotations}], source" },
    Entry { task: "Preference / DPO", id: "lmarena-ai/arena-human-preference-55k", licence: "Apache 2.0", size: "55k rows", columns: "prompt, response_a, response_b, model_a, model_b, winner_model_a, winner_model_b, winner_tie" },
    // QA
    Entry { task: "Question answering", id: "rajpurkar/squad_v2", licence: "CC BY-SA 4.0", size: "130k + 12k", columns: "id, title, context, question, answers {text[], answer_start[]} (empty = unanswerable)" },
    Entry { task: "Question answering", id: "google-research-datasets/natural_questions", licence: "CC BY-SA 3.0", size: "307k train", columns: "id, document {title, url, tokens}, question {text}, annotations {long_answer, short_answers, yes_no_answer}" },
    Entry { task: "Question answering", id: "mandarjoshi/trivia_qa", licence: "Apache 2.0", size: "138k (rc)", columns: "question, question_id, answer {value, aliases, normalized_aliases}, entity_pages, search_results" },
    Entry { task: "Question answering", id: "hotpotqa/hotpot_qa", licence: "CC BY-SA 4.0", size: "90k train", columns: "id, question, answer, type, level, supporting_facts {title, sent_id}, context {title, sentences}" },
    Entry { task: "Question answering", id: "cais/mmlu", licence: "MIT", size: "14k test", columns: "question, subject, choices [4], answer (0–3)" },
    Entry { task: "Question answering", id: "allenai/ai2_arc", licence: "CC BY-SA 4.0", size: "7.8k", columns: "id, question, choices {text[], label[]}, answerKey" },
    Entry { task: "Question answering", id: "google/boolq", licence: "CC BY-SA 3.0", size: "16k", columns: "question, passage, answer (bool)" },
    Entry { task: "Question answering", id: "truthfulqa/truthful_qa", licence: "Apache 2.0", size: "817", columns: "question, mc1_targets {choices, labels}, mc2_targets, best_answer, correct_answers, incorrect_answers" },
    // Math
    Entry { task: "Math", id: "openai/gsm8k", licence: "MIT", size: "7.5k + 1.3k", columns: "question, answer (reasoning then '#### number')" },
    Entry { task: "Math", id: "hendrycks/competition_math", licence: "MIT", size: "12.5k", columns: "problem, level, type, solution (LaTeX, answer in \\boxed{})" },
    Entry { task: "Math", id: "meta-math/MetaMathQA", licence: "MIT", size: "395k", columns: "query, response, type, original_question" },
    Entry { task: "Math", id: "allenai/math_qa", licence: "Apache 2.0", size: "37k", columns: "Problem, Rationale, options, correct, annotated_formula, category" },
    Entry { task: "Math", id: "AI-MO/NuminaMath-CoT", licence: "Apache 2.0", size: "860k", columns: "source, problem, solution, messages [{role, content}]" },
    Entry { task: "Math", id: "open-web-math/open-web-math", licence: "ODC-By 1.0", size: "14.7B tokens", columns: "text, url, date, metadata" },
    // Code
    Entry { task: "Code", id: "bigcode/the-stack-v2", licence: "mixed (per file); terms required", size: "67 TB (ids only on the hub)", columns: "blob_id, repo_name, path, language, licence info, star_events_count (content fetched from S3)" },
    Entry { task: "Code", id: "bigcode/starcoderdata", licence: "mixed; terms required", size: "783 GB", columns: "content, id, max_stars_repo_path, max_stars_repo_name, max_stars_count" },
    Entry { task: "Code", id: "openai/openai_humaneval", licence: "MIT", size: "164", columns: "task_id, prompt, canonical_solution, test, entry_point" },
    Entry { task: "Code", id: "google-research-datasets/mbpp", licence: "CC BY 4.0", size: "974", columns: "task_id, text, code, test_list, test_setup_code, challenge_test_list" },
    Entry { task: "Code", id: "sahil2801/CodeAlpaca-20k", licence: "CC BY 4.0", size: "20k", columns: "instruction, input, output" },
    Entry { task: "Code", id: "ise-uiuc/Magicoder-OSS-Instruct-75K", licence: "MIT", size: "75k", columns: "lang, raw_index, index, seed, openai_fingerprint, problem, solution" },
    Entry { task: "Code", id: "codeparrot/github-code", licence: "mixed", size: "1 TB", columns: "code, repo_name, path, language, license, size" },
    // Translation
    Entry { task: "Translation", id: "wmt/wmt14", licence: "mixed", size: "4.5M (de-en)", columns: "translation {de, en} (one key per language)" },
    Entry { task: "Translation", id: "Helsinki-NLP/opus-100", licence: "mixed", size: "55M pairs, 100 languages", columns: "translation {xx, en}" },
    Entry { task: "Translation", id: "facebook/flores", licence: "CC BY-SA 4.0", size: "2k sentences × 200 languages", columns: "id, sentence, URL, domain, topic (one config per language)" },
    Entry { task: "Translation", id: "Helsinki-NLP/tatoeba_mt", licence: "CC BY 2.0", size: "varies by pair", columns: "sourceLang, targetLang, sourceString, targetString" },
    Entry { task: "Translation", id: "allenai/nllb", licence: "ODC-By 1.0", size: "mined pairs, billions", columns: "translation {src, tgt}, laser_score, source_sentence_lid, target_sentence_lid" },
    // Summarisation
    Entry { task: "Summarisation", id: "abisee/cnn_dailymail", licence: "Apache 2.0", size: "287k train", columns: "article, highlights (summary), id" },
    Entry { task: "Summarisation", id: "EdinburghNLP/xsum", licence: "MIT", size: "204k train", columns: "document, summary (one sentence), id" },
    Entry { task: "Summarisation", id: "Samsung/samsum", licence: "CC BY-NC-ND 4.0", size: "14.7k", columns: "id, dialogue, summary" },
    Entry { task: "Summarisation", id: "ccdv/pubmed-summarization", licence: "unknown", size: "120k", columns: "article, abstract" },
    Entry { task: "Summarisation", id: "allenai/multi_lexsum", licence: "ODC-By 1.0", size: "4.5k cases", columns: "id, sources (documents), summary/long, summary/short, summary/tiny" },
    // Classification
    Entry { task: "Classification", id: "stanfordnlp/imdb", licence: "unknown (research)", size: "25k + 25k", columns: "text, label (0 neg, 1 pos)" },
    Entry { task: "Classification", id: "stanfordnlp/sst2", licence: "unknown", size: "67k train", columns: "idx, sentence, label (0 neg, 1 pos)" },
    Entry { task: "Classification", id: "fancyzhx/ag_news", licence: "unknown", size: "120k train", columns: "text, label (0 World, 1 Sports, 2 Business, 3 Sci/Tech)" },
    Entry { task: "Classification", id: "dair-ai/emotion", licence: "research only", size: "16k train", columns: "text, label (sadness, joy, love, anger, fear, surprise)" },
    Entry { task: "Classification", id: "nyu-mll/glue", licence: "mixed", size: "varies (mnli 393k)", columns: "sentence1/premise, sentence2/hypothesis, label, idx (per task config)" },
    Entry { task: "Classification", id: "nyu-mll/multi_nli", licence: "mixed (OANC, CC BY-SA)", size: "393k", columns: "premise, hypothesis, label (0 entailment, 1 neutral, 2 contradiction), genre" },
    Entry { task: "Classification", id: "Yelp/yelp_review_full", licence: "yelp terms", size: "650k", columns: "text, label (0–4 stars)" },
    // NER
    Entry { task: "Named entities", id: "eriktks/conll2003", licence: "DUA (Reuters)", size: "14k sentences", columns: "id, tokens[], pos_tags[], chunk_tags[], ner_tags[] (0 O, 1 B-PER, 2 I-PER, 3 B-ORG, 4 I-ORG, 5 B-LOC, 6 I-LOC, 7 B-MISC, 8 I-MISC)" },
    Entry { task: "Named entities", id: "DFKI-SLT/few-nerd", licence: "CC BY-SA 4.0", size: "188k sentences", columns: "id, tokens[], ner_tags[] (coarse), fine_ner_tags[]" },
    Entry { task: "Named entities", id: "tner/ontonotes5", licence: "LDC terms", size: "60k sentences", columns: "tokens[], tags[] (18 entity types, BIO)" },
    Entry { task: "Named entities", id: "unimelb-nlp/wikiann", licence: "unknown", size: "20k per language", columns: "tokens[], ner_tags[] (PER/ORG/LOC BIO), langs[], spans[]" },
    // Embeddings / retrieval
    Entry { task: "Embeddings / retrieval", id: "microsoft/ms_marco", licence: "MIT (research)", size: "1M queries (v2.1)", columns: "query, query_id, query_type, passages {passage_text[], is_selected[], url[]}, answers[], wellFormedAnswers[]" },
    Entry { task: "Embeddings / retrieval", id: "sentence-transformers/all-nli", licence: "mixed", size: "942k pairs", columns: "anchor, positive, negative (triplet config) / premise, hypothesis, label" },
    Entry { task: "Embeddings / retrieval", id: "BeIR/nq", licence: "CC BY-SA 3.0", size: "2.7M corpus", columns: "corpus: _id, title, text; queries: _id, text; qrels: query-id, corpus-id, score" },
    Entry { task: "Embeddings / retrieval", id: "sentence-transformers/stsb", licence: "unknown", size: "8.6k", columns: "sentence1, sentence2, score (0–1 similarity)" },
    Entry { task: "Embeddings / retrieval", id: "mteb/quora", licence: "unknown", size: "523k corpus", columns: "corpus: _id, text; queries; qrels" },
    Entry { task: "Embeddings / retrieval", id: "Tevatron/wikipedia-nq", licence: "unknown", size: "58k train", columns: "query_id, query, positive_passages [{docid, title, text}], negative_passages" },
    // Speech
    Entry { task: "Speech", id: "openslr/librispeech_asr", licence: "CC BY 4.0", size: "1000 h", columns: "file, audio {path, array, sampling_rate}, text, speaker_id, chapter_id, id" },
    Entry { task: "Speech", id: "mozilla-foundation/common_voice_17_0", licence: "CC0", size: "20k h, 124 languages (terms required)", columns: "client_id, path, audio {path, array, sampling_rate}, sentence, up_votes, down_votes, age, gender, accent, locale" },
    Entry { task: "Speech", id: "google/fleurs", licence: "CC BY 4.0", size: "102 languages, ~12 h each", columns: "id, num_samples, path, audio, transcription, raw_transcription, gender, lang_id, language, lang_group_id" },
    Entry { task: "Speech", id: "MLCommons/peoples_speech", licence: "CC BY-SA 4.0", size: "30k h", columns: "id, audio, duration_ms, text" },
    Entry { task: "Speech", id: "parler-tts/mls_eng", licence: "CC BY 4.0", size: "44k h", columns: "audio, original_path, begin_time, end_time, transcript, audio_duration, speaker_id, book_id" },
    Entry { task: "Speech", id: "speechcolab/gigaspeech", licence: "Apache 2.0 (terms required)", size: "10k h", columns: "segment_id, speaker, text, audio, begin_time, end_time, audio_id, title, url, source, category, original_full_path" },
    Entry { task: "Speech", id: "speech_commands", licence: "CC BY 4.0", size: "105k clips", columns: "file, audio, label (35 words), is_unknown, speaker_id, utterance_id" },
    // Image classification
    Entry { task: "Image classification", id: "ILSVRC/imagenet-1k", licence: "ImageNet terms (gated)", size: "1.28M train, 50k val", columns: "image, label (0–999)" },
    Entry { task: "Image classification", id: "uoft-cs/cifar10", licence: "unknown", size: "50k + 10k", columns: "img, label (0–9)" },
    Entry { task: "Image classification", id: "uoft-cs/cifar100", licence: "unknown", size: "50k + 10k", columns: "img, fine_label (100), coarse_label (20)" },
    Entry { task: "Image classification", id: "ylecun/mnist", licence: "MIT", size: "60k + 10k", columns: "image (28×28 grey), label (0–9)" },
    Entry { task: "Image classification", id: "zalando-datasets/fashion_mnist", licence: "MIT", size: "60k + 10k", columns: "image, label (10 clothing classes)" },
    Entry { task: "Image classification", id: "food101", licence: "unknown", size: "101k", columns: "image, label (101 dishes)" },
    Entry { task: "Image classification", id: "timm/imagenet-1k-wds", licence: "ImageNet terms", size: "1.28M (webdataset tar shards)", columns: "jpg, cls, json" },
    // Detection
    Entry { task: "Object detection", id: "detection-datasets/coco", licence: "CC BY 4.0", size: "118k train", columns: "image_id, image, width, height, objects {id[], area[], bbox[] (x, y, w, h), category[]}" },
    Entry { task: "Object detection", id: "rafaelpadilla/coco2017", licence: "CC BY 4.0", size: "118k train", columns: "image_id, image, width, height, objects {bbox, category, area, id}" },
    Entry { task: "Object detection", id: "keremberke/license-plate-object-detection", licence: "CC BY 4.0", size: "8.8k", columns: "image_id, image, width, height, objects {id, area, bbox, category}" },
    Entry { task: "Object detection", id: "cppe-5", licence: "unknown", size: "1k", columns: "image_id, image, width, height, objects {id, area, bbox, category}" },
    Entry { task: "Object detection", id: "Francesco/animals-ij5d2", licence: "CC BY 4.0", size: "small (Roboflow)", columns: "image_id, image, width, height, objects" },
    // Captioning
    Entry { task: "Captioning", id: "nlphuji/flickr30k", licence: "custom (research)", size: "31k images, 5 captions each", columns: "image, caption[], sentids[], split, img_id, filename" },
    Entry { task: "Captioning", id: "HuggingFaceM4/COCO", licence: "CC BY 4.0", size: "123k images", columns: "image, filepath, sentences {raw, tokens}, cocoid" },
    Entry { task: "Captioning", id: "lmms-lab/COCO-Caption2017", licence: "CC BY 4.0", size: "5k val", columns: "question_id, image, answer[], question" },
    Entry { task: "Captioning", id: "google-research-datasets/conceptual_captions", licence: "custom (Google)", size: "3.3M URLs", columns: "image_url, caption" },
    Entry { task: "Captioning", id: "laion/laion-coco", licence: "CC BY 4.0", size: "600M", columns: "URL, TEXT, top_caption, all_captions, WIDTH, HEIGHT" },
    Entry { task: "Captioning", id: "lmms-lab/TextCaps", licence: "CC BY 4.0", size: "22k", columns: "image, caption_str[], image_id, image_width, image_height" },
    // Text-to-image
    Entry { task: "Text-to-image", id: "laion/laion2B-en", licence: "CC BY 4.0 (metadata)", size: "2.3B URL+caption rows", columns: "URL, TEXT, WIDTH, HEIGHT, similarity, hash, pwatermark, punsafe, aesthetic" },
    Entry { task: "Text-to-image", id: "poloclub/diffusiondb", licence: "CC0", size: "14M images, 1.8M prompts", columns: "image, prompt, seed, step, cfg, sampler, width, height, user_name, timestamp, image_nsfw, prompt_nsfw" },
    Entry { task: "Text-to-image", id: "Gustavosta/Stable-Diffusion-Prompts", licence: "unknown", size: "80k prompts", columns: "Prompt" },
    Entry { task: "Text-to-image", id: "yuvalkirstain/pickapic_v1", licence: "MIT", size: "584k pairs", columns: "caption, jpg_0, jpg_1, label_0, label_1, image_0_uid, image_1_uid, user_id, model_0, model_1" },
    Entry { task: "Text-to-image", id: "lambdalabs/pokemon-blip-captions", licence: "CC BY-NC-SA 4.0", size: "833", columns: "image, text" },
    Entry { task: "Text-to-image", id: "ptx0/photo-concept-bucket", licence: "CC BY 4.0", size: "567k", columns: "id, url, title, description, cogvlm_caption, width, height, aspect_ratio" },
    // Video
    Entry { task: "Video", id: "HuggingFaceFV/finevideo", licence: "CC BY 4.0 (gated)", size: "43k videos, 3.4k h", columns: "mp4 (bytes), json {youtube_title, duration_seconds, content_metadata (scenes, activities, qa)}" },
    Entry { task: "Video", id: "lmms-lab/Video-MME", licence: "custom", size: "900 videos, 2.7k QA", columns: "video_id, duration, domain, sub_category, url, videoID, question_id, task_type, question, options, answer" },
    Entry { task: "Video", id: "OpenGVLab/InternVid", licence: "CC BY-NC-SA 4.0", size: "10M clips (URLs)", columns: "YoutubeID, Start_timestamp, End_timestamp, Caption, Aesthetic_Score, UMT_Score" },
    Entry { task: "Video", id: "TempoFunk/webvid-10M", licence: "unknown (URLs)", size: "10M clips", columns: "videoid, name (caption), page_dir, duration, contentUrl" },
    Entry { task: "Video", id: "nateraw/kinetics-mini", licence: "CC BY 4.0", size: "small sample", columns: "video (path), label" },
    // Tabular
    Entry { task: "Tabular", id: "scikit-learn/adult-census-income", licence: "CC0", size: "32k rows", columns: "age, workclass, fnlwgt, education, education.num, marital.status, occupation, relationship, race, sex, capital.gain, capital.loss, hours.per.week, native.country, income" },
    Entry { task: "Tabular", id: "scikit-learn/iris", licence: "CC0", size: "150 rows", columns: "SepalLengthCm, SepalWidthCm, PetalLengthCm, PetalWidthCm, Species" },
    Entry { task: "Tabular", id: "inria-soda/tabular-benchmark", licence: "mixed", size: "many tables", columns: "per config: feature columns then a target (clf_num/clf_cat/reg_num/reg_cat)" },
    Entry { task: "Tabular", id: "mstz/titanic", licence: "unknown", size: "891 rows", columns: "pclass, name, sex, age, sibsp, parch, ticket, fare, cabin, embarked, survived" },
    Entry { task: "Tabular", id: "scikit-learn/credit-card-clients", licence: "CC0", size: "30k rows", columns: "LIMIT_BAL, SEX, EDUCATION, MARRIAGE, AGE, PAY_0…PAY_6, BILL_AMT1…6, PAY_AMT1…6, default.payment.next.month" },
    Entry { task: "Tabular", id: "wine_quality", licence: "unknown", size: "6.5k rows", columns: "fixed_acidity, volatile_acidity, citric_acid, residual_sugar, chlorides, …, alcohol, quality" },
    // Time series
    Entry { task: "Time series", id: "monash_tsf", licence: "mixed (per config)", size: "30+ datasets", columns: "start, target[], feat_static_cat[], feat_dynamic_real, item_id" },
    Entry { task: "Time series", id: "autogluon/chronos_datasets", licence: "mixed", size: "many series", columns: "id, timestamp[], target[] (per config)" },
    Entry { task: "Time series", id: "ETDataset/ett", licence: "CC BY-ND 4.0", size: "17k–70k steps", columns: "start, target[] (OT), feat_dynamic_real (HUFL, HULL, MUFL, MULL, LUFL, LULL), item_id" },
    Entry { task: "Time series", id: "Salesforce/lotsa_data", licence: "Apache 2.0", size: "27B observations", columns: "item_id, start, freq, target[], past_feat_dynamic_real" },
    Entry { task: "Time series", id: "LeoTungAnh/electricity_hourly", licence: "unknown", size: "321 series", columns: "start, target[], item_id" },
    Entry { task: "Time series", id: "AutonLab/Timeseries-PILE", licence: "MIT", size: "13M series", columns: "per source config: series values and metadata" },
    // RL trajectories
    Entry { task: "RL trajectories", id: "edbeeching/decision_transformer_gym_replay", licence: "Apache 2.0", size: "1M steps per env", columns: "observations[][], actions[][], rewards[], dones[]" },
    Entry { task: "RL trajectories", id: "jat-project/jat-dataset", licence: "Apache 2.0", size: "157 tasks", columns: "continuous_observations, discrete_observations, image_observations, continuous_actions, discrete_actions, rewards (per episode)" },
    Entry { task: "RL trajectories", id: "lerobot/pusht", licence: "MIT", size: "25k frames", columns: "observation.image, observation.state, action, episode_index, frame_index, timestamp, next.reward, next.done" },
    Entry { task: "RL trajectories", id: "lerobot/aloha_sim_insertion_human", licence: "MIT", size: "50 episodes", columns: "observation.images.top, observation.state, action, episode_index, frame_index, timestamp, next.done" },
    Entry { task: "RL trajectories", id: "imone/OpenOrca_FLAN", licence: "MIT", size: "large", columns: "(text; included as an agent-trajectory style corpus) id, prompt, response" },
    Entry { task: "RL trajectories", id: "farama-minari/D4RL", licence: "Apache 2.0", size: "1M steps per task", columns: "observations, actions, rewards, terminations, truncations, infos (Minari episodes)" },
];

pub fn tasks() -> Vec<&'static str> {
    let mut out = Vec::new();
    for e in CATALOG {
        if !out.contains(&e.task) {
            out.push(e.task);
        }
    }
    out
}

pub fn by_task(task: &str) -> Vec<&'static Entry> {
    CATALOG.iter().filter(|e| e.task == task).collect()
}
