// Typed client for the ModelDive HTTP API.

export interface Availability {
  ok: boolean;
  hint: string | null;
}
export interface Capability {
  id: string;
  title: string;
  description: string;
  knowledge: string | null;
  available: Availability;
}
export interface Capabilities {
  version: string;
  projection_methods: string[];
  readers: { format: string; title: string; extensions: string[]; available: Availability }[];
  tensor_analyzers: Capability[];
  model_analyzers: Capability[];
  integrations: Capability[];
}
export interface TensorInfo {
  name: string;
  shape: number[];
  dtype: string;
  nbytes: number;
  numel: number;
  readable: boolean;
  note: string | null;
}
export interface TreeNode {
  name: string;
  params: number;
  bytes: number;
  tensors: number;
  tensor?: string;
  children: TreeNode[];
}
export interface ModelSummary {
  id: string;
  name: string;
  path: string;
  format: string;
  params: number;
  bytes: number;
  tensor_count: number;
  dtypes: { dtype: string; params: number; bytes: number; tensors: number }[];
  kind: { modality: string; label: string; architecture: string | null; evidence: string[] };
  metadata: Record<string, unknown>;
  config: Record<string, unknown>;
  extras: {
    graph?: {
      name: string;
      nodes: number;
      ops: { op: string; count: number }[];
      inputs: { name: string; shape: (number | string)[] }[];
      outputs: { name: string; shape: (number | string)[] }[];
    };
  };
}
export interface ModelDetail extends ModelSummary {
  tensors: TensorInfo[];
  tree: TreeNode;
}
export interface Stats {
  count: number;
  nan: number;
  inf: number;
  zeros: number;
  mean?: number;
  std?: number;
  min?: number;
  max?: number;
  abs_mean?: number;
  l2_norm?: number;
  zero_fraction?: number;
  skewness?: number;
  excess_kurtosis?: number;
  histogram?: { min: number; max: number; counts: number[]; quantiles: Record<string, number> };
}
export interface Preview {
  mode: "values" | "mean_abs";
  rows: number;
  cols: number;
  source_rows: number;
  source_cols: number;
  min: number | null;
  max: number | null;
  values: (number | null)[];
}
export interface Spectral {
  skipped?: string;
  rows: number;
  cols: number;
  spectral_norm: number;
  frobenius_norm: number;
  stable_rank: number;
  effective_rank: number;
  numerical_rank: number;
  full_rank: number;
  condition_number: number | null;
  rank_for_90pct_energy: number;
  singular_values: { index: number[]; value: number[] };
  esd: { log10_min: number; log10_max: number; counts: number[] };
  power_law: { alpha: number; xmin: number; ks_distance: number; tail_size: number } | null;
}
export interface ScanRow {
  name: string;
  shape: number[];
  dtype: string;
  numel: number;
  mean?: number;
  std?: number;
  min?: number;
  max?: number;
  zero_fraction?: number;
  abs_mean?: number;
  excess_kurtosis?: number;
  nan: number;
  inf: number;
  nbytes: number;
  /** Index of the repeated layer this tensor belongs to, if any. */
  layer: number | null;
  /** The tensor's name with the layer index replaced by "*": the same across layers. */
  role: string;
  /** Mean |w| per block, 0-255 against the tensor's own maximum, base64-encoded row by row. */
  thumbnail?: { rows: number; cols: number; pixels: string };
}
export interface ScanResult {
  tensors: ScanRow[];
  issues: { name: string; level: "error" | "warning" | "info"; message: string }[];
  skipped: number;
}
export interface DiffResult {
  a: string;
  b: string;
  tensors: {
    name: string;
    shape: number[];
    numel: number;
    relative_change: number | null;
    cosine: number | null;
    max_abs_diff: number;
    identical: boolean;
  }[];
  identical: number;
  changed: number;
  only_in_a: string[];
  only_in_b: string[];
  shape_mismatch: { name: string; a: number[]; b: number[] }[];
  unreadable: number;
}
export interface TokenProb {
  token: string;
  prob: number;
}
export interface ProbeResult {
  tokens: string[];
  model_class: string;
  truncated: boolean;
  attention?: { layers: number; heads: number; mean: number[][][]; per_head: number[][][][] | null };
  logit_lens?: {
    layers: { label: string; per_position: TokenProb[]; next_token: TokenProb[] }[];
    final_norm_applied: boolean;
  };
}
export interface KnowledgeEntry {
  id: string;
  kind: string;
  title: string;
  what: string;
  meaning: string;
  why: string;
  how: string;
  readings: { below: number | null; text: string }[];
  related: string[];
  links: { label: string; url: string }[];
  group: string;
}
export interface ArchitectureReport {
  family: KnowledgeEntry | null;
  /** The architecture name found in the files, even when there is no description for it. */
  key: string | null;
  classes: string[];
  dimensions: { label: string; value: number }[];
  stack: string[];
  techniques: (KnowledgeEntry & { evidence: string; basis: "config" | "weights" | "metadata" | "typical" })[];
  card: {
    facts: { label: string; value: string }[];
    papers: { label: string; url: string }[];
    links: { label: string; url: string }[];
    has_card: boolean;
  };
}
export interface ProjectionResult {
  tensor: string;
  method: "pca" | "umap";
  rows: number;
  cols: number;
  /** How many rows were drawn; fewer than `rows` when the matrix was sampled. */
  shown: number;
  /** Share of total variance on each of the three axes (PCA only). */
  explained: number[] | null;
  labelled: boolean;
  /** The row number of each point. */
  index: number[];
  x: number[];
  y: number[];
  z: number[];
  norm: number[];
  label: string[] | null;
}
export interface RowToken {
  row: number;
  token: string;
  score: number;
}
export interface RowDetail {
  tensor: string;
  row: number;
  /** How many numbers the row has. */
  length: number;
  /** How many of the row's numbers each plotted value stands for. */
  stride: number;
  values: number[];
  norm: number;
  mean: number;
  std: number;
  min: number;
  max: number;
  strongest: { column: number; value: number }[];
  has_vocabulary: boolean;
  meaning:
    | { kind: "none" }
    | { kind: "token"; token: string; id: number }
    | { kind: "direction" | "dimension"; table: string; toward: RowToken[]; away: RowToken[] };
}
export interface LabInfo {
  available: boolean;
  reason: string | null;
  adapter: { adapter: string; revision: string; verified: string[]; unsupported: string[]; layers: number; heads: number; vocab: number };
  tensors: number;
  payload_bytes: number;
  dtypes: string[];
  problems: { code: string; detail: string }[];
  quantization_suspected: number;
  analysable: number;
}
export interface LabResult {
  directory: string;
  report_html: string;
  scope: { parameters_analysed: number; parameters_stored: number; not_selected: number; tensors_selected: number };
  usage: { wall_seconds: number; peak_resident_bytes_sampled: number | null };
  measurements: number;
  hypotheses: number;
  declined: number;
}
export interface LogicReport {
  shape: "language" | "pipeline" | "other";
  summary: string;
  approach: "library" | "skeleton";
  steps: {
    title: string;
    text: string;
    facts: { label: string; value: string }[];
    /** The Code tab cell that performs this step. */
    cell: string | null;
    cell_title: string | null;
    links: { tab: string; label: string; tensor: string | null }[];
    knowledge: string[];
  }[];
}
export interface CodeReport {
  /** library: built from a named architecture. skeleton: layers declared from the tensors alone. */
  approach: "library" | "skeleton";
  class: string;
  task: string;
  checkable: boolean;
  cells: { id: string; title: string; explain: string; code: string }[];
  notes: string[];
  filename: string;
}
export interface CodeCheck {
  verdict: "exact" | "renamed" | "subset" | "different";
  matched: number;
  in_file: number;
  in_code: number;
  parameters: number;
  file_parameters: number;
  missing: string[];
  extra: string[];
  different: { name: string; file: number[]; code: number[] }[];
  counts: { missing: number; extra: number; different: number };
}
export interface VocabularyStatus {
  tokens: number;
  /** Why the tokens cannot be named, when they cannot. */
  problem: string | null;
  borrowed_from: string | null;
}
export interface Neighbours {
  row: number;
  label: string | null;
  neighbours: { row: number; label: string | null; similarity: number }[];
}
export interface ExpertsReport {
  is_moe: boolean;
  experts: number | null;
  /** How many experts the router sends each token to. */
  top_k: number | null;
  layers: {
    layer: number;
    experts: number;
    layout: "separate" | "stacked";
    parts: string[];
    params_per_expert: number;
    router: string | null;
    /** For each expert, a tensor to open to look at it. */
    tensors: (string | null)[];
  }[];
  expert_params?: number;
  share?: number;
  active_params?: number | null;
  total_params?: number;
}
export interface ExpertComparison {
  layers: {
    layer: number;
    similarity: number[][];
    norms: number[];
    mean_similarity: number | null;
    distinctness: number[];
    router_similarity?: number[][];
    router_norms?: number[];
  }[];
}
export interface LiveEngine {
  id: string;
  title: string;
  /** Whether this engine can show the model's inside and apply controls. */
  inside: boolean;
  available: boolean;
  reason: string | null;
  detail: string;
  /** PyTorch only: the devices it can run on here, fastest first. */
  devices?: string[];
}
export interface GeneratorInfo {
  available: boolean;
  reason: string | null;
  pipeline?: string;
  kind?: "image" | "video";
  devices?: string[];
  options?: string[];
}
export interface GenerateResult {
  kind: "image" | "video";
  prompt: string;
  steps: { step: number; timestep: number; size: number; moved: number | null; preview: string | null }[];
  blocks: string[];
  /** [step][block]: how much each block changed what it was given. */
  work: (number | null)[][];
  seconds: number;
  note: string;
  /** The settings the run used. */
  settings: Record<string, number | string>;
  image?: string;
  frames?: string[];
  frame_count?: number;
  attention?: {
    words: { index: number; text: string; share: number }[];
    grid: number;
    /** [word][row][column], 0 to 99, each word on its own scale. */
    overall: number[][][];
    by_step: (number[][][] | null)[];
  };
}
export interface LiveEngines {
  engines: LiveEngine[];
  default: string | null;
  /** Set for image and video generators, which the Generate view runs instead. */
  generator?: GeneratorInfo;
}
export interface LiveControls {
  /** [layer, head] pairs to switch off. */
  heads_off: [number, number][];
  attention_off: number[];
  feed_forward_off: number[];
  steer: { more: string; less: string; layer: number; strength: number } | null;
  /** [layer, expert] pairs the router may not choose. */
  experts_off: [number, number][];
  /** How a switched-off part is silenced: replaced by its average output, or by zeros. */
  mode: "mean" | "zero";
}
export interface LiveResult {
  text: string;
  tokens: string[];
  /** Text appended by this run, when it was asked to continue. */
  added: string;
  /** Null when the model's inside cannot be reached (ONNX). */
  structure: {
    layers: number;
    heads: number;
    can_switch_heads: boolean;
    can_switch_attention: boolean;
    can_switch_feed_forward: boolean;
    /** Experts per layer, for mixture-of-experts models; 0 otherwise. */
    experts?: number;
    experts_per_token?: number;
  } | null;
  controlled: boolean;
  at_limit: boolean;
  limit: number;
  /** How the model was loaded and where it is running. */
  note: string;
  engine: string;
  /** Set when the engine reports a count but not the tokens themselves. */
  token_count?: number | null;
  candidates: { id: number; token: string; prob: number }[];
  lens: { label: string; token: string; prob: number; final_prob: number }[];
  /** [layer][token][expert]: how strongly each layer's router favoured each expert; null for layers without one. */
  routing?: (number[][] | null)[];
  /** [layer][head][token]: each head's attention from the last token. */
  attention?: number[][][];
  /** The whole text at once, for short texts: per layer the strongest [reader, source, weight] links, and how much the layer changed each token. */
  flow?: { edges: [number, number, number][][]; change: number[][] };
  /** The unmodified model's probability for each candidate id, present when controls are on. */
  original?: Record<string, number>;
  original_top?: string;
  shift?: number;
}
export interface Listing {
  path: string;
  parent: string | null;
  is_model: boolean;
  entries: { name: string; path: string; kind: "folder" | "model" | "file"; size: number | null }[];
  roots: { name: string; path: string }[];
}
interface Job<T> {
  id: string;
  status: "queued" | "running" | "done" | "error" | "cancelled";
  progress: number;
  message: string;
  result: T | null;
  /** Something to show while the job runs. */
  partial?: unknown;
  error: string | null;
}

const TOKEN_KEY = "modeldive-token";

/** Take the session token (and an optional model to open) out of the URL fragment. */
export function bootstrap(): { open: string | null } {
  const params = new URLSearchParams(window.location.hash.slice(1));
  const token = params.get("token");
  if (token) {
    try {
      sessionStorage.setItem(TOKEN_KEY, token);
    } catch {
      /* private mode: the token then lives only for this page load */
    }
    memoryToken = token;
    history.replaceState(null, "", window.location.pathname);
  }
  return { open: params.get("open") };
}

let memoryToken: string | null = null;
function token(): string | null {
  if (memoryToken) return memoryToken;
  try {
    return sessionStorage.getItem(TOKEN_KEY);
  } catch {
    return null;
  }
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers: Record<string, string> = { "Content-Type": "application/json" };
  const t = token();
  if (t) headers.Authorization = `Bearer ${t}`;
  const response = await fetch(`/api${path}`, { ...init, headers });
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new Error(body?.detail ?? `Request failed (${response.status})`);
  }
  return response.json();
}

const post = <T,>(path: string, body: unknown) =>
  request<T>(path, { method: "POST", body: JSON.stringify(body) });
const q = (name: string) => `?name=${encodeURIComponent(name)}`;

export const api = {
  capabilities: () => request<Capabilities>("/capabilities"),
  knowledge: () => request<KnowledgeEntry[]>("/knowledge"),
  browse: (path?: string) =>
    request<Listing>(`/fs${path ? `?path=${encodeURIComponent(path)}` : ""}`),
  models: () => request<ModelSummary[]>("/models"),
  open: (path: string) => post<ModelSummary>("/models", { path }),
  detail: (id: string) => request<ModelDetail>(`/models/${id}`),
  lab: (id: string) => request<LabInfo>(`/models/${id}/lab`),
  logic: (id: string) => request<LogicReport>(`/models/${id}/logic`),
  code: (id: string) => request<CodeReport>(`/models/${id}/code`),
  checkCode: (id: string) => post<CodeCheck>(`/models/${id}/code/check`, {}),
  vocabulary: (id: string) => request<VocabularyStatus>(`/models/${id}/vocabulary`),
  borrowVocabulary: (id: string, path: string) => post<VocabularyStatus>(`/models/${id}/vocabulary`, { path }),
  row: (id: string, name: string, row: number) => request<RowDetail>(`/models/${id}/row${q(name)}&row=${row}`),
  neighbours: (id: string, name: string, row: number) =>
    request<Neighbours>(`/models/${id}/neighbours${q(name)}&row=${row}`),
  engines: (id: string) => request<LiveEngines>(`/models/${id}/engines`),
  experts: (id: string) => request<ExpertsReport>(`/models/${id}/experts`),
  architecture: (id: string) => request<ArchitectureReport>(`/models/${id}/architecture`),
  close: (id: string) => request<{ ok: boolean }>(`/models/${id}`, { method: "DELETE" }),
  stats: (id: string, name: string) => request<Stats>(`/models/${id}/tensors/stats${q(name)}`),
  preview: (id: string, name: string) =>
    request<Preview>(`/models/${id}/tensors/preview${q(name)}`),
  spectral: (id: string, name: string) =>
    request<Spectral>(`/models/${id}/tensors/spectral${q(name)}`),
  launch: (integration: string, model: string) =>
    post<{ url: string; file: string; note?: string | null }>(`/integrations/${integration}/launch`, { model }),
};

/** Start a background analysis and poll it to completion. */
export async function runJob<T>(
  analyzer: string,
  models: string[],
  params: Record<string, unknown>,
  onProgress: (fraction: number, message: string, partial?: unknown) => void,
  signal: AbortSignal,
): Promise<T> {
  let job = await post<Job<T>>("/jobs", { analyzer, models, params });
  const cancel = () => void request(`/jobs/${job.id}`, { method: "DELETE" }).catch(() => {});
  signal.addEventListener("abort", cancel, { once: true });
  try {
    while (job.status === "queued" || job.status === "running") {
      onProgress(job.progress, job.message, job.partial);
      await new Promise((resolve) => setTimeout(resolve, 250));
      if (signal.aborted) throw new DOMException("Cancelled", "AbortError");
      job = await request<Job<T>>(`/jobs/${job.id}`);
    }
  } finally {
    signal.removeEventListener("abort", cancel);
  }
  if (job.status === "done") return job.result as T;
  if (job.status === "cancelled") throw new DOMException("Cancelled", "AbortError");
  throw new Error(job.error ?? "The analysis failed.");
}
