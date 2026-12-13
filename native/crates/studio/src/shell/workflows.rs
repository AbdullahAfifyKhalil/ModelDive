//! Goal-driven Guided Workflows ("What do you want to do?"): practical 3-to-4-step sequences
//! that guide users across ModelDive's 92 views without overwhelming them.

use modeldive_ui::canvas::Rect;
use modeldive_ui::{ButtonKind, Font, Ui};

use crate::lang::{mark, tr_s, trf};
use crate::settings::{Experience, UserGoal};

pub struct WorkflowStep {
    pub label: &'static str,
    pub view: &'static str,
    pub guide: &'static str,
    /// Optional companion view to pair in split-pane mode when helpful.
    pub companion: Option<&'static str>,
}

pub struct Workflow {
    pub id: &'static str,
    pub title: &'static str,
    pub summary: &'static str,
    pub needs_model: bool,
    pub bio_accession: Option<&'static str>,
    pub steps: &'static [WorkflowStep],
}

pub const WORKFLOWS: [Workflow; 6] = [
    Workflow {
        id: "learn_think",
        title: mark("How an AI thinks (5-min lab)"),
        summary: mark("See text turn into tokens, watch live word predictions, inspect attention, and browse the visual glossary"),
        needs_model: true,
        bio_accession: None,
        steps: &[
            WorkflowStep {
                label: mark("Tokenizer"),
                view: "Tokenizer",
                guide: mark("Type any sentence to see how an AI splits text into numbered token pieces."),
                companion: None,
            },
            WorkflowStep {
                label: mark("Watch Live"),
                view: "Live",
                guide: mark("Press Run and watch the AI predict one word at a time with live probability bars."),
                companion: None,
            },
            WorkflowStep {
                label: mark("Attention"),
                view: "Attention",
                guide: mark("Hover the grid to see which earlier words the model focused on when picking the next word."),
                companion: None,
            },
            WorkflowStep {
                label: mark("Visual Glossary"),
                view: "Tutorial",
                guide: mark("Browse animated cards for tokens, attention, weights, softmax, and 100+ ML concepts."),
                companion: None,
            },
        ],
    },
    Workflow {
        id: "learn_ml",
        title: mark("Learn ML math & algorithms visually"),
        summary: mark("Watch gradient descent, neural layers, and classic ML algorithms come alive — no downloads needed"),
        needs_model: false,
        bio_accession: None,
        steps: &[
            WorkflowStep {
                label: mark("Visual Glossary"),
                view: "Tutorial",
                guide: mark("Start with plain-English animated concept cards — click any ML term to see how it works."),
                companion: None,
            },
            WorkflowStep {
                label: mark("ML Algorithms"),
                view: "Algorithms",
                guide: mark("Pick Gradient Descent, Softmax, or K-Means on the left and press Play to watch it learn."),
                companion: None,
            },
            WorkflowStep {
                label: mark("Math"),
                view: "Math",
                guide: mark("Step through neural network equations at Beginner level with plain explanations."),
                companion: None,
            },
            WorkflowStep {
                label: mark("Build a Net"),
                view: "Design",
                guide: mark("Snap layers together visually to see how depth and width change model size."),
                companion: None,
            },
        ],
    },
    Workflow {
        id: "shrink",
        title: mark("Shrink a model for my computer"),
        summary: mark("Check RAM & GPU headroom, quantise to GGUF/MLX, then verify speed and quality"),
        needs_model: false,
        bio_accession: None,
        steps: &[
            WorkflowStep {
                label: mark("Hardware"),
                view: "Hardware",
                guide: mark("Check your RAM & GPU headroom to pick the right quantisation target."),
                companion: None,
            },
            WorkflowStep {
                label: mark("Quantise"),
                view: "Convert",
                guide: mark("Pick Input, choose GGUF Q4_K_M or MLX 4-bit, review the live size estimate, and click Quantise."),
                companion: None,
            },
            WorkflowStep {
                label: mark("Verify"),
                view: "Benchmark",
                guide: mark("Run a quick tok/s & fidelity check to confirm your quantised model stays fast and sharp."),
                companion: None,
            },
        ],
    },
    Workflow {
        id: "debug",
        title: mark("Find why a model got it wrong"),
        summary: mark("Trace layer predictions, inspect attention heads, patch causally, then steer"),
        needs_model: true,
        bio_accession: None,
        steps: &[
            WorkflowStep {
                label: mark("Logit Lens"),
                view: "Logit lens",
                guide: mark("Enter your prompt and see which layer first flips toward the wrong answer."),
                companion: Some("Attention"),
            },
            WorkflowStep {
                label: mark("Attention"),
                view: "Attention",
                guide: mark("Scrub to that layer and inspect which tokens the heads are actually attending to."),
                companion: Some("Logit lens"),
            },
            WorkflowStep {
                label: mark("Patching"),
                view: "Patching",
                guide: mark("Compare clean vs. corrupted prompts to pinpoint the exact causal (layer, token) bottleneck."),
                companion: Some("Attribution"),
            },
            WorkflowStep {
                label: mark("Steering"),
                view: "Steering",
                guide: mark("Contrast a positive/negative concept at that layer and compare plain vs. steered generations."),
                companion: None,
            },
        ],
    },
    Workflow {
        id: "finetune",
        title: mark("Fine-tune on my JSONL dataset"),
        summary: mark("Inspect data, estimate VRAM for LoRA/DPO, evaluate, and export GGUF"),
        needs_model: false,
        bio_accession: None,
        steps: &[
            WorkflowStep {
                label: mark("Data Prep"),
                view: "Data prep",
                guide: mark("Load and clean your JSONL conversations or preference pairs before training."),
                companion: None,
            },
            WorkflowStep {
                label: mark("Fine-Tune"),
                view: "Train",
                guide: mark("Choose LoRA, QLoRA, or DPO, click Estimate to verify memory, then Start."),
                companion: None,
            },
            WorkflowStep {
                label: mark("Evaluate"),
                view: "Eval",
                guide: mark("Score the fine-tuned adapter against your base model on held-out prompts."),
                companion: None,
            },
            WorkflowStep {
                label: mark("Export"),
                view: "Convert",
                guide: mark("Merge your adapter or quantise the tuned weights to GGUF or MLX for deployment."),
                companion: None,
            },
        ],
    },
    Workflow {
        id: "protein",
        title: mark("Compare a protein (AlphaFold vs PDB)"),
        summary: mark("Load 3-D structure colored by pLDDT, inspect PAE domains, and align to experimental PDB"),
        needs_model: false,
        bio_accession: Some("P04637"),
        steps: &[
            WorkflowStep {
                label: mark("3-D Structure"),
                view: "Bioinformatics",
                guide: mark("Orbit the 3-D structure colored by pLDDT confidence or InterPro functional domains."),
                companion: None,
            },
            WorkflowStep {
                label: mark("Datasets & Tracks"),
                view: "Datasets",
                guide: mark("Open FASTA, VCF, or tabular assay annotations to pair with your structural view."),
                companion: None,
            },
            WorkflowStep {
                label: mark("Paper Figures"),
                view: "Paper mode",
                guide: mark("Bundle measurements and notes into a reproducible Markdown, LaTeX, or HTML report."),
                companion: None,
            },
        ],
    },
];

/// Return workflow indices ordered best-first for the user's experience level and primary goal.
pub fn ordered_for(exp: Experience, goal: UserGoal) -> [usize; 6] {
    // Indices: 0=learn_think, 1=learn_ml, 2=shrink, 3=debug, 4=finetune, 5=protein
    match goal {
        UserGoal::LearnAi => [0, 1, 3, 2, 4, 5],
        UserGoal::RunChat => {
            if matches!(exp, Experience::Beginner | Experience::Learner) {
                [0, 2, 1, 3, 4, 5]
            } else {
                [2, 3, 0, 4, 1, 5]
            }
        }
        UserGoal::InspectDebug => [3, 0, 1, 2, 4, 5],
        UserGoal::BuildTrain => [2, 4, 3, 0, 1, 5],
        UserGoal::BioScience => [5, 0, 1, 3, 2, 4],
    }
}

#[derive(Default)]
pub struct WorkflowState {
    pub active: Option<usize>,
    pub step: usize,
}

pub struct WorkflowAction {
    pub view: &'static str,
    pub companion: Option<&'static str>,
    pub bio_accession: Option<&'static str>,
    pub needs_model: bool,
}

impl WorkflowState {
    pub fn is_active(&self) -> bool {
        self.active.is_some()
    }

    pub fn start(&mut self, index: usize) -> Option<WorkflowAction> {
        let wf = WORKFLOWS.get(index)?;
        self.active = Some(index);
        self.step = 0;
        let s = wf.steps.first()?;
        Some(WorkflowAction {
            view: s.view,
            companion: None,
            bio_accession: wf.bio_accession,
            needs_model: wf.needs_model,
        })
    }

    pub fn close(&mut self) {
        self.active = None;
        self.step = 0;
    }

    /// Draw the sleek 36pt guided workflow stepper banner pinned directly under the top bar.
    pub fn draw_bar(&mut self, ui: &mut Ui, r: Rect) -> Option<WorkflowAction> {
        let idx = self.active?;
        let wf = WORKFLOWS.get(idx)?;
        let step_idx = self.step.min(wf.steps.len().saturating_sub(1));
        let cur = &wf.steps[step_idx];
        let t = ui.theme.clone();
        ui.canvas.fill_rect(r, t.page);
        ui.canvas.fill_rect(Rect::new(r.x, r.bottom() - 1.0, r.w, 1.0), t.border.with_alpha(0.5));

        let mut action: Option<WorkflowAction> = None;
        let mut lead_x = 14.0f32;

        // Trailing-edge controls: Split pair (when step suggests one), Next -> / Finish, ×.
        let close_w = 26.0;
        let close_r = ui.at(r, r.w - close_w - 8.0, close_w, r.y + (r.h - 24.0) * 0.5, 24.0);
        let is_last = step_idx + 1 >= wf.steps.len();
        let next_raw = if is_last { tr_s("Finish") } else { tr_s("Next step →") };
        let next_lbl = if ui.state.rtl { next_raw.replace('→', "←") } else { next_raw.to_string() };
        let next_w = ui.button_width(&next_lbl).clamp(72.0, 128.0);
        let next_off = r.w - close_w - 8.0 - next_w - 6.0;
        let next_r = ui.at(r, next_off, next_w, r.y + (r.h - 24.0) * 0.5, 24.0);

        let mut trail_limit = next_off - 8.0;
        if let Some(comp) = cur.companion {
            let sp_lbl = tr_s("Split pair");
            let sp_w = ui.button_width(sp_lbl).clamp(72.0, 114.0);
            if trail_limit - sp_w > lead_x + 220.0 {
                let sp_r = ui.at(r, trail_limit - sp_w, sp_w, r.y + (r.h - 24.0) * 0.5, 24.0);
                if ui.button(sp_r, sp_lbl, ButtonKind::Ghost) {
                    action = Some(WorkflowAction {
                        view: cur.view,
                        companion: Some(comp),
                        bio_accession: None,
                        needs_model: wf.needs_model,
                    });
                }
                trail_limit -= sp_w + 8.0;
            }
        }

        if ui.button(next_r, &next_lbl, ButtonKind::Primary) {
            if is_last {
                self.close();
                return None;
            } else {
                self.step = step_idx + 1;
                let ns = &wf.steps[self.step];
                action = Some(WorkflowAction {
                    view: ns.view,
                    companion: None,
                    bio_accession: None,
                    needs_model: wf.needs_model,
                });
            }
        }
        if ui.button(close_r, "×", ButtonKind::Ghost) {
            self.close();
            return None;
        }

        // Leading: quiet step counter + borderless clickable steps (underline on active) + concise guide.
        let badge = trf("Step {}/{}", &[&(step_idx + 1), &wf.steps.len()]);
        let bw = ui.text_width(&badge, 11.5, Font::Bold) + 8.0;
        ui.label(ui.at(r, lead_x, bw, r.y, r.h), &badge, 11.5, Font::Bold, t.series_strong);
        lead_x += bw + 8.0;

        for (i, st) in wf.steps.iter().enumerate() {
            let done = i < step_idx;
            let active = i == step_idx;
            let txt = if done {
                format!("✓ {}", tr_s(st.label))
            } else {
                format!("{}. {}", i + 1, tr_s(st.label))
            };
            let pw = ui.text_width(&txt, 12.0, if active { Font::Medium } else { Font::Regular }) + 12.0;
            if lead_x + pw > trail_limit {
                break;
            }
            let pr = ui.at(r, lead_x, pw, r.y + 4.0, r.h - 8.0);
            let hov = ui.hover(pr);
            if hov && !active {
                ui.canvas.fill_round_rect(pr, 5.0, t.wash);
                ui.set_cursor(modeldive_ui::Cursor::Hand);
            } else if hov {
                ui.set_cursor(modeldive_ui::Cursor::Hand);
            }
            if active {
                ui.canvas.fill_rect(Rect::new(pr.x + 4.0, r.bottom() - 2.0, (pr.w - 8.0).max(8.0), 2.0), t.series);
            }
            let col = if active { t.series_strong } else if done { t.good } else if hov { t.ink } else { t.muted };
            ui.label_center(pr, &txt, 12.0, if active { Font::Medium } else { Font::Regular }, col);
            if ui.clicked(pr) {
                self.step = i;
                action = Some(WorkflowAction {
                    view: st.view,
                    companion: None,
                    bio_accession: if i == 0 { wf.bio_accession } else { None },
                    needs_model: wf.needs_model,
                });
            }
            lead_x += pw + 4.0;
        }

        // Concise guidance text if horizontal space remains.
        let guide_w = trail_limit - lead_x - 6.0;
        if guide_w >= 140.0 {
            ui.label(ui.at(r, lead_x + 4.0, guide_w, r.y, r.h), tr_s(cur.guide), 11.5, Font::Regular, t.ink2);
        }

        action
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_workflow_steps_target_valid_views() {
        let views = crate::views::all();
        let names: Vec<&str> = views.iter().map(|v| v.name()).collect();
        for wf in &WORKFLOWS {
            assert!(!wf.steps.is_empty());
            for step in wf.steps {
                assert!(names.contains(&step.view), "workflow {} targets missing view {}", wf.id, step.view);
                if let Some(c) = step.companion {
                    assert!(names.contains(&c), "workflow {} companion missing view {c}", wf.id);
                    assert_ne!(step.view, c);
                }
            }
        }
    }
}
