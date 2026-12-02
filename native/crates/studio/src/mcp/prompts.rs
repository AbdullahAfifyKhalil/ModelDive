//! MCP prompts: a few investigations a client can start with one click.

use modeldive_core::{obj, Json};

struct Prompt {
    name: &'static str,
    title: &'static str,
    description: &'static str,
    args: &'static [(&'static str, &'static str, bool)],
    text: fn(&dyn Fn(&str) -> String) -> String,
}

const PROMPTS: [Prompt; 4] = [
    Prompt {
        name: "explain_model",
        title: "Explain this model",
        description: "A plain-language explanation of the open model: what it is, how it is built, what it needs to run, and what to look at first.",
        args: &[("audience", "Who the explanation is for (default: a curious developer).", false)],
        text: |a| format!("Explain the model open in ModelDive to {}. Use the tools rather than guessing: call model_current for its summary, model_family for the family and the evidence, model_hardware for memory, and views_list for what the app can show about it. Cover what kind of model it is, its architecture in numbers (layers, heads, hidden size, vocabulary, parameter count, file format and quantisation), what it needs to run, and two or three views worth opening, with why. Finish with one snapshot_view of the most telling view.", or(&a("audience"), "a curious developer")),
    },
    Prompt {
        name: "find_head_role",
        title: "Find what a head does",
        description: "Investigate one attention head: what it attends to on a few prompts, and a hypothesis for its role.",
        args: &[("layer", "Layer, from 0.", true), ("head", "Head, from 0.", true), ("prompt", "A prompt to start from.", false)],
        text: |a| format!("Find out what attention head {} in layer {} of the open model does. Use workspace_set to choose layer {} and head {}, then view_attention_run on the prompt \"{}\" and read views_context for Attention (and Heads). Try at least three contrasting prompts (repeated tokens, names, code, a long sentence) and note where the head looks from the last tokens. Use runner_attention and runner_logit_lens where helpful. State a hypothesis (previous-token, induction, duplicate-token, positional, …) with the evidence for and against, and take a snapshot_view of Attention for the clearest case.", a("head"), a("layer"), a("layer"), a("head"), or(&a("prompt"), "When Mary and John went to the store, John gave a drink to")),
    },
    Prompt {
        name: "compare_checkpoints",
        title: "Compare two checkpoints",
        description: "Compare the open model with another checkpoint: what changed in the weights and in behaviour.",
        args: &[("other", "Path or hf:// spec of the other checkpoint.", true), ("prompt", "A prompt to compare behaviour on.", false)],
        text: |a| format!("Compare the model open in ModelDive with the checkpoint at {}. First record the open one: model_current, tensors_list, tensors_stats on a few tensors (embeddings, a middle attention projection, the last MLP), and runner_next_token on \"{}\". Then model_open the other checkpoint and repeat the same calls. Report which tensors changed most (mean, std, norm), whether shapes or types differ, and how the next-token guesses differ. Reopen the first model at the end.", a("other"), or(&a("prompt"), "The capital of France is")),
    },
    Prompt {
        name: "benchmark_and_summarise",
        title: "Benchmark and summarise",
        description: "Run a benchmark suite on the open model and summarise the result against earlier runs.",
        args: &[("suite", "The suite (e.g. ARC-Easy, MMLU, speed).", true), ("n", "How many samples (default 20).", false)],
        text: |a| format!("Benchmark the open model in ModelDive: call view_benchmark_suite with name \"{}\" and n {}, then view_benchmark_start (it runs as a job; it reports progress). When it is done, call results_list with kind benchmark and compare the new run with the previous one of the same suite (results_compare). Summarise the score, the speed, the most telling misses from the Benchmark view's context, and whether it is better or worse than before.", a("suite"), or(&a("n"), "20")),
    },
];

fn or(v: &str, d: &str) -> String {
    if v.is_empty() {
        d.to_string()
    } else {
        v.to_string()
    }
}

pub fn list() -> Json {
    Json::Array(
        PROMPTS
            .iter()
            .map(|p| obj! { "name" => p.name, "title" => p.title, "description" => p.description, "arguments" => Json::Array(p.args.iter().map(|(n, d, r)| obj! { "name" => *n, "description" => *d, "required" => *r }).collect()) })
            .collect(),
    )
}

pub fn get(name: &str, args: &Json) -> Result<Json, String> {
    let p = PROMPTS.iter().find(|p| p.name == name).ok_or_else(|| format!("no prompt named {name}"))?;
    let value = |k: &str| match args.get(k) {
        Some(Json::Str(s)) => s.chars().take(2000).collect(),
        Some(Json::Int(i)) => i.to_string(),
        _ => String::new(),
    };
    if let Some((n, _, _)) = p.args.iter().find(|(n, _, r)| *r && value(n).is_empty()) {
        return Err(format!("argument {n} is required"));
    }
    Ok(obj! { "description" => p.description, "messages" => Json::Array(vec![obj! { "role" => "user", "content" => obj! { "type" => "text", "text" => (p.text)(&value) } }]) })
}
