//! Native zero-crate connectors for DeepMind's AlphaFold Protein Structure Database (AlphaFold DB)
//! and related open biological databases: UniProtKB, RCSB PDB, and InterPro.
//!
//! All requests go through [`crate::remote::http`] with local disk caching, explicit offline
//! gating (`offline` parameter or `MODELDIVE_OFFLINE`), polite `User-Agent: ModelDive`, strict
//! accession sanitization, and environment endpoint overrides (`MODELDIVE_AFDB_ENDPOINT`,
//! `MODELDIVE_UNIPROT_ENDPOINT`, `MODELDIVE_RCSB_DATA_ENDPOINT`, `MODELDIVE_RCSB_FILES_ENDPOINT`,
//! `MODELDIVE_INTERPRO_ENDPOINT`) for deterministic offline loopback tests.

use std::path::{Path, PathBuf};

use crate::bio::{self, Structure};
use crate::remote::http::{self, Get};
use crate::remote::RemoteError;
use crate::{obj, Json};

const DEFAULT_AFDB: &str = "https://alphafold.ebi.ac.uk";
const DEFAULT_UNIPROT: &str = "https://rest.uniprot.org";
const DEFAULT_RCSB_DATA: &str = "https://data.rcsb.org";
const DEFAULT_RCSB_FILES: &str = "https://files.rcsb.org";
const DEFAULT_INTERPRO: &str = "https://www.ebi.ac.uk/interpro/api";

fn endpoint(var: &str, default: &str) -> String {
    std::env::var(var).ok().map(|s| s.trim_end_matches('/').to_string()).filter(|s| !s.is_empty()).unwrap_or_else(|| default.to_string())
}

fn is_offline(offline: bool) -> bool {
    offline || crate::remote::offline() || std::env::var_os("MODELDIVE_OFFLINE").is_some()
}

/// Validate a URL returned by or targeting EBI / AlphaFold / RCSB / UniProt APIs.
/// Requires `https://` and an allowlisted bioinformatics host (permitting loopback in `#[cfg(test)]`).
fn validate_bio_url(url: &str) -> Result<(), String> {
    if url.is_empty() || url.len() > 2048 || url.contains(['\r', '\n', '\0', '\\']) {
        return Err(format!("invalid biology database URL '{url}'"));
    }
    let rest = url.split_once("://").map_or("", |(_, r)| r);
    let auth = rest.split(['/', '?', '#']).next().unwrap_or("");
    if auth.contains('@') {
        return Err(format!("userinfo is not allowed in URL '{url}'"));
    }
    let host = http::host_of(url);
    if cfg!(test) && (host == "127.0.0.1" || host == "::1" || host == "localhost") && (url.starts_with("http://") || url.starts_with("https://")) {
        return Ok(());
    }
    if !url.starts_with("https://") {
        return Err(format!("refused non-HTTPS biology database URL '{url}'"));
    }
    let allowed = host == "alphafold.ebi.ac.uk"
        || host == "www.ebi.ac.uk"
        || host.ends_with(".ebi.ac.uk")
        || host == "files.rcsb.org"
        || host == "data.rcsb.org"
        || host.ends_with(".rcsb.org")
        || host == "rest.uniprot.org"
        || host.ends_with(".uniprot.org");
    if !allowed {
        return Err(format!("refused biology database URL with disallowed host '{host}'"));
    }
    Ok(())
}

/// Sanitize a database accession or ID (alphanumeric, `_`, `-` only; no path traversal).
pub fn sanitize_id(raw: &str) -> Result<String, String> {
    let s = raw.trim().to_ascii_uppercase();
    if s.is_empty() || s.len() > 32 {
        return Err(format!("invalid database identifier '{raw}'"));
    }
    if !s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-') {
        return Err(format!("invalid characters in identifier '{raw}'"));
    }
    Ok(s)
}

fn percent_encode(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => out.push(b as char),
            b' ' => out.push_str("%20"),
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

fn fetch_bytes(url: &str, accept_json: bool, offline: bool) -> Result<Vec<u8>, String> {
    if is_offline(offline) {
        return Err("offline mode is enabled (disable Offline in Settings or unset MODELDIVE_OFFLINE to query remote biology databases)".into());
    }
    let mut req = Get::new(url);
    req.accept_json = accept_json;
    req.max_time = 60;
    let resp = http::get(&req).map_err(|e| match e {
        RemoteError::NotFound(_) => format!("not found (HTTP 404): {url}"),
        RemoteError::Unauthorized(d) => format!("HTTP 403/401 from {url}: {d}"),
        RemoteError::Gated(d) => format!("HTTP 403 from {url}: {d}"),
        other => other.to_string(),
    })?;
    if resp.status == 404 {
        return Err(format!("not found (HTTP 404): {url}"));
    }
    if !(200..300).contains(&resp.status) {
        return Err(format!("HTTP {} from {url}", resp.status));
    }
    Ok(resp.body)
}

fn read_or_fetch(cache_path: &Path, url: &str, accept_json: bool, offline: bool) -> Result<(Vec<u8>, bool), String> {
    if let Ok(bytes) = std::fs::read(cache_path) {
        if !bytes.is_empty() {
            return Ok((bytes, true));
        }
    }
    let bytes = fetch_bytes(url, accept_json, offline)?;
    let _ = crate::map::atomic_write(cache_path, &bytes);
    Ok((bytes, false))
}

// ---------------------------------------------------------------- DeepMind AlphaFold DB

/// Metadata record from `https://alphafold.ebi.ac.uk/api/prediction/{UNIPROT_ID}`.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct AlphaFoldEntry {
    pub entry_id: String,
    pub uniprot_accession: String,
    pub uniprot_id: String,
    pub gene: String,
    pub organism: String,
    pub tax_id: i64,
    pub description: String,
    pub model_version: i64,
    pub sequence: String,
    pub sequence_start: usize,
    pub sequence_end: usize,
    pub global_plddt: f64,
    pub frac_very_high: f64,
    pub frac_confident: f64,
    pub frac_low: f64,
    pub frac_very_low: f64,
    pub cif_url: String,
    pub pdb_url: String,
    pub pae_url: String,
    pub warnings: Vec<String>,
}

impl AlphaFoldEntry {
    pub fn to_json(&self) -> Json {
        obj! {
            "entry_id" => self.entry_id.as_str(),
            "uniprot_accession" => self.uniprot_accession.as_str(),
            "uniprot_id" => self.uniprot_id.as_str(),
            "gene" => self.gene.as_str(),
            "organism" => self.organism.as_str(),
            "tax_id" => self.tax_id,
            "description" => self.description.as_str(),
            "model_version" => self.model_version,
            "sequence_length" => self.sequence.len().max(self.sequence_end),
            "sequence_start" => self.sequence_start,
            "sequence_end" => self.sequence_end,
            "global_plddt" => self.global_plddt,
            "fraction_very_high" => self.frac_very_high,
            "fraction_confident" => self.frac_confident,
            "fraction_low" => self.frac_low,
            "fraction_very_low" => self.frac_very_low,
            "cif_url" => self.cif_url.as_str(),
            "pdb_url" => self.pdb_url.as_str(),
            "pae_url" => self.pae_url.as_str(),
            "warnings" => Json::Array(self.warnings.iter().map(|w| Json::from(w.as_str())).collect()),
        }
    }
}

/// Predicted Aligned Error (PAE) matrix in Ångströms (`values[i][j]`).
#[derive(Clone, Debug, PartialEq, Default)]
pub struct PaeMatrix {
    pub values: Vec<Vec<f64>>,
    pub max_pae: f64,
}

/// Complete downloaded/cached AlphaFold DB prediction bundle.
#[derive(Clone, Debug)]
pub struct AlphaFoldBundle {
    pub entry: AlphaFoldEntry,
    pub structure: Structure,
    pub pae: Option<PaeMatrix>,
    pub cif_path: Option<PathBuf>,
    pub pae_path: Option<PathBuf>,
    pub from_cache: bool,
}

/// Parse the JSON array returned by AlphaFold DB `/api/prediction/{acc}`.
pub fn parse_alphafold_entries(query_acc: &str, json_bytes: &[u8]) -> Result<AlphaFoldEntry, String> {
    let text = std::str::from_utf8(json_bytes).map_err(|_| "AlphaFold metadata is not UTF-8".to_string())?;
    let val = Json::parse(text).map_err(|e| format!("AlphaFold metadata JSON: {e}"))?;
    let list = match &val {
        Json::Array(a) if !a.is_empty() => a.as_slice(),
        Json::Object(_) => std::slice::from_ref(&val),
        _ => return Err(format!("No AlphaFold Database prediction found for '{query_acc}'")),
    };

    let q = query_acc.trim().to_ascii_uppercase();
    let mut warnings = Vec::new();
    let picked = if let Some(exact) = list.iter().find(|e| e.get("uniprotAccession").and_then(Json::as_str).is_some_and(|a| a.eq_ignore_ascii_case(&q))) {
        exact
    } else {
        let best = list.iter().max_by_key(|e| e.get("sequenceEnd").and_then(Json::as_i64).unwrap_or(0)).unwrap_or(&list[0]);
        let acc = best.get("uniprotAccession").and_then(Json::as_str).unwrap_or("unknown");
        let len = best.get("sequenceEnd").and_then(Json::as_i64).unwrap_or(0);
        warnings.push(format!("No canonical AlphaFold entry for '{q}'; using longest available isoform '{acc}' ({len} aa)."));
        best
    };

    let max_len = list.iter().filter_map(|e| e.get("sequenceEnd").and_then(Json::as_i64)).max().unwrap_or(0);
    if max_len > 2700 {
        warnings.push(format!("Large protein ({max_len} aa > 2700): AlphaFold DB splits very long proteins into overlapping fragments; showing the primary fragment."));
    }

    let s = |k: &str| picked.get(k).and_then(Json::as_str).unwrap_or("").to_string();
    let f = |k: &str| picked.get(k).and_then(Json::as_f64).unwrap_or(0.0);
    let u = |k: &str| picked.get(k).and_then(Json::as_i64).unwrap_or(0).max(0) as usize;

    let seq = s("uniprotSequence");
    let seq_end = u("sequenceEnd").max(seq.len());
    let raw_acc = s("uniprotAccession");
    let uniprot_accession = if raw_acc.is_empty() { sanitize_id(&q)? } else { sanitize_id(&raw_acc)? };
    Ok(AlphaFoldEntry {
        entry_id: s("entryId"),
        uniprot_accession,
        uniprot_id: s("uniprotId"),
        gene: s("gene"),
        organism: s("organismScientificName"),
        tax_id: picked.get("taxId").and_then(Json::as_i64).unwrap_or(0),
        description: s("uniprotDescription"),
        model_version: picked.get("latestVersion").and_then(Json::as_i64).unwrap_or(4),
        sequence: seq,
        sequence_start: u("sequenceStart").max(1),
        sequence_end: seq_end,
        global_plddt: f("globalMetricValue"),
        frac_very_high: f("fractionPlddtVeryHigh"),
        frac_confident: f("fractionPlddtConfident"),
        frac_low: f("fractionPlddtLow"),
        frac_very_low: f("fractionPlddtVeryLow"),
        cif_url: s("cifUrl"),
        pdb_url: s("pdbUrl"),
        pae_url: s("paeDocUrl"),
        warnings,
    })
}

const MAX_PAE_DIM: usize = 8_192;
const MAX_PAE_CELLS: usize = 33_554_432;

/// Parse an AlphaFold DB Predicted Aligned Error (PAE) JSON file (supports v4/v6 2-D
/// `predicted_aligned_error`, 2-D `distance`, and v2/v3 flat `residue1`/`residue2`/`distance`).
pub fn parse_pae_json(bytes: &[u8]) -> Result<PaeMatrix, String> {
    let raw = bio::gunzip(bytes)?;
    let text = std::str::from_utf8(&raw).map_err(|_| "PAE JSON is not UTF-8".to_string())?;
    let val = Json::parse(text).map_err(|e| format!("PAE JSON: {e}"))?;
    let obj = match &val {
        Json::Array(a) => a.first().ok_or("PAE JSON array is empty")?,
        Json::Object(_) => &val,
        _ => return Err("PAE JSON: expected object or array".into()),
    };

    if let Some(Json::Array(rows)) = obj.get("predicted_aligned_error").or_else(|| obj.get("pae")) {
        if rows.is_empty() || rows.len() > MAX_PAE_DIM {
            return Err(format!("PAE matrix has invalid row count {}", rows.len()));
        }
        let mut values = Vec::with_capacity(rows.len());
        let mut max_v = 0.0f64;
        let mut cells = 0usize;
        for row in rows {
            let arr = row.as_array().ok_or("PAE row is not an array")?;
            if arr.len() > MAX_PAE_DIM {
                return Err(format!("PAE row exceeds max dimension ({} > {MAX_PAE_DIM})", arr.len()));
            }
            cells = cells.saturating_add(arr.len());
            if cells > MAX_PAE_CELLS {
                return Err("PAE matrix exceeds maximum cell budget".into());
            }
            let mut r = Vec::with_capacity(arr.len());
            for cell in arr {
                let v = cell.as_f64().unwrap_or(0.0);
                if v > max_v {
                    max_v = v;
                }
                r.push(v);
            }
            values.push(r);
        }
        let max_pae = obj.get("max_predicted_aligned_error").and_then(Json::as_f64).unwrap_or(max_v);
        return Ok(PaeMatrix { values, max_pae });
    }

    if let Some(Json::Array(dist_arr)) = obj.get("distance") {
        if dist_arr.is_empty() {
            return Err("PAE distance array is empty".into());
        }
        // 2-D distance array
        if dist_arr[0].as_array().is_some() {
            if dist_arr.len() > MAX_PAE_DIM {
                return Err(format!("PAE distance matrix has invalid row count {}", dist_arr.len()));
            }
            let mut values = Vec::with_capacity(dist_arr.len());
            let mut max_v = 0.0f64;
            let mut cells = 0usize;
            for row in dist_arr {
                let arr = row.as_array().ok_or("PAE distance row is not an array")?;
                if arr.len() > MAX_PAE_DIM {
                    return Err(format!("PAE distance row exceeds max dimension ({} > {MAX_PAE_DIM})", arr.len()));
                }
                cells = cells.saturating_add(arr.len());
                if cells > MAX_PAE_CELLS {
                    return Err("PAE distance matrix exceeds maximum cell budget".into());
                }
                let mut r = Vec::with_capacity(arr.len());
                for cell in arr {
                    let v = cell.as_f64().unwrap_or(0.0);
                    if v > max_v {
                        max_v = v;
                    }
                    r.push(v);
                }
                values.push(r);
            }
            let max_pae = obj.get("max_predicted_aligned_error").and_then(Json::as_f64).unwrap_or(max_v);
            return Ok(PaeMatrix { values, max_pae });
        }
        // v2/v3 triplet format: residue1, residue2, distance (1-based indices)
        let r1 = obj.get("residue1").and_then(Json::as_array).ok_or("PAE v2 missing residue1")?;
        let r2 = obj.get("residue2").and_then(Json::as_array).ok_or("PAE v2 missing residue2")?;
        let n_res = r1.iter().chain(r2.iter()).filter_map(Json::as_i64).max().unwrap_or(0).max(0) as usize;
        if n_res == 0 || n_res > MAX_PAE_DIM || n_res.saturating_mul(n_res) > MAX_PAE_CELLS {
            return Err(format!("PAE v2 invalid residue count {n_res}"));
        }
        let mut values = vec![vec![0.0; n_res]; n_res];
        let mut max_v = 0.0f64;
        for ((a, b), d) in r1.iter().zip(r2.iter()).zip(dist_arr.iter()) {
            let i = a.as_i64().unwrap_or(1).saturating_sub(1) as usize;
            let j = b.as_i64().unwrap_or(1).saturating_sub(1) as usize;
            let v = d.as_f64().unwrap_or(0.0);
            if i < n_res && j < n_res {
                values[i][j] = v;
                if v > max_v {
                    max_v = v;
                }
            }
        }
        let max_pae = obj.get("max_predicted_aligned_error").and_then(Json::as_f64).unwrap_or(max_v);
        return Ok(PaeMatrix { values, max_pae });
    }

    Err("PAE JSON: missing 'predicted_aligned_error' or 'distance' matrix".into())
}

/// Fetch (or load from local cache) a DeepMind AlphaFold predicted structure + PAE for a UniProt ID.
pub fn fetch_alphafold(uniprot_id: &str, cache_dir: &Path, offline: bool) -> Result<AlphaFoldBundle, String> {
    let acc = sanitize_id(uniprot_id)?;
    let base = endpoint("MODELDIVE_AFDB_ENDPOINT", DEFAULT_AFDB);
    let dir = cache_dir.join("alphafold").join(&acc);
    let meta_path = dir.join(format!("AF-{acc}-metadata.json"));
    let api_url = format!("{base}/api/prediction/{acc}");
    validate_bio_url(&api_url)?;
    let (meta_bytes, meta_cached) = read_or_fetch(&meta_path, &api_url, true, offline)?;
    let mut entry = parse_alphafold_entries(&acc, &meta_bytes)?;
    let entry_acc = sanitize_id(&entry.uniprot_accession)?;

    // Fetch mmCIF (preferred) or PDB fallback after validating API-supplied URLs.
    let (struct_bytes, struct_cached, struct_path, is_pdb) = if !entry.cif_url.is_empty() {
        validate_bio_url(&entry.cif_url)?;
        let p = dir.join(format!("AF-{entry_acc}-model.cif"));
        let (b, c) = read_or_fetch(&p, &entry.cif_url, false, offline)?;
        (b, c, p, false)
    } else if !entry.pdb_url.is_empty() {
        validate_bio_url(&entry.pdb_url)?;
        let p = dir.join(format!("AF-{entry_acc}-model.pdb"));
        let (b, c) = read_or_fetch(&p, &entry.pdb_url, false, offline)?;
        (b, c, p, true)
    } else {
        return Err(format!("AlphaFold entry for '{acc}' has no cifUrl or pdbUrl"));
    };

    let mut structure = if is_pdb { bio::read_pdb(&struct_bytes)? } else { bio::read_mmcif(&struct_bytes)? };
    if structure.title.is_empty() {
        let gene = if entry.gene.is_empty() { String::new() } else { format!(" ({})", entry.gene) };
        structure.title = format!("AlphaFold {} {}{gene}", entry.uniprot_accession, entry.description).trim().to_string();
    }

    // Fetch PAE JSON if present (non-fatal if unavailable or 404).
    let (pae, pae_path) = if !entry.pae_url.is_empty() {
        if let Err(e) = validate_bio_url(&entry.pae_url) {
            entry.warnings.push(format!("PAE matrix URL rejected: {e}"));
            (None, None)
        } else {
            let p = dir.join(format!("AF-{entry_acc}-pae.json"));
            match read_or_fetch(&p, &entry.pae_url, true, offline) {
                Ok((b, _)) => match parse_pae_json(&b) {
                    Ok(m) => (Some(m), Some(p)),
                    Err(e) => {
                        entry.warnings.push(format!("PAE matrix could not be parsed: {e}"));
                        (None, None)
                    }
                },
                Err(e) => {
                    entry.warnings.push(format!("PAE matrix unavailable: {e}"));
                    (None, None)
                }
            }
        }
    } else {
        (None, None)
    };

    Ok(AlphaFoldBundle {
        entry,
        structure,
        pae,
        cif_path: Some(struct_path),
        pae_path,
        from_cache: meta_cached && struct_cached,
    })
}

// ---------------------------------------------------------------- UniProtKB

#[derive(Clone, Debug, PartialEq, Default)]
pub struct UniProtHit {
    pub accession: String,
    pub id: String,
    pub protein_name: String,
    pub gene: String,
    pub organism: String,
    pub length: usize,
    pub reviewed: bool,
}

impl UniProtHit {
    pub fn to_json(&self) -> Json {
        obj! {
            "accession" => self.accession.as_str(),
            "id" => self.id.as_str(),
            "protein_name" => self.protein_name.as_str(),
            "gene" => self.gene.as_str(),
            "organism" => self.organism.as_str(),
            "length" => self.length,
            "reviewed" => self.reviewed,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Default)]
pub struct UniProtEntry {
    pub hit: UniProtHit,
    pub sequence: String,
    pub function: String,
    pub pdb_ids: Vec<String>,
    pub interpro_ids: Vec<String>,
    pub alphafold_ids: Vec<String>,
}

impl UniProtEntry {
    pub fn to_json(&self) -> Json {
        obj! {
            "accession" => self.hit.accession.as_str(),
            "id" => self.hit.id.as_str(),
            "protein_name" => self.hit.protein_name.as_str(),
            "gene" => self.hit.gene.as_str(),
            "organism" => self.hit.organism.as_str(),
            "length" => self.hit.length,
            "reviewed" => self.hit.reviewed,
            "sequence" => self.sequence.as_str(),
            "function" => self.function.as_str(),
            "pdb_ids" => Json::Array(self.pdb_ids.iter().map(|s| Json::from(s.as_str())).collect()),
            "interpro_ids" => Json::Array(self.interpro_ids.iter().map(|s| Json::from(s.as_str())).collect()),
            "alphafold_ids" => Json::Array(self.alphafold_ids.iter().map(|s| Json::from(s.as_str())).collect()),
        }
    }
}

fn parse_uniprot_hit(e: &Json) -> UniProtHit {
    let accession = e.get("primaryAccession").and_then(Json::as_str).unwrap_or("").to_string();
    let id = e.get("uniProtkbId").and_then(Json::as_str).unwrap_or("").to_string();
    let protein_name = e
        .at(&["proteinDescription", "recommendedName", "fullName", "value"])
        .or_else(|| e.at(&["proteinDescription", "submissionNames"]).and_then(Json::as_array).and_then(|a| a.first()).and_then(|x| x.at(&["fullName", "value"])))
        .and_then(Json::as_str)
        .unwrap_or("")
        .to_string();
    let gene = e
        .get("genes")
        .and_then(Json::as_array)
        .and_then(|a| a.first())
        .and_then(|g| g.at(&["geneName", "value"]))
        .and_then(Json::as_str)
        .unwrap_or("")
        .to_string();
    let organism = e.at(&["organism", "scientificName"]).and_then(Json::as_str).unwrap_or("").to_string();
    let length = e.at(&["sequence", "length"]).and_then(Json::as_i64).unwrap_or(0).max(0) as usize;
    let reviewed = e.get("entryType").and_then(Json::as_str).is_some_and(|t| t.contains("reviewed") && !t.contains("unreviewed"));
    UniProtHit { accession, id, protein_name, gene, organism, length, reviewed }
}

/// Search UniProtKB by gene symbol, protein name, organism, or accession.
pub fn search_uniprot(query: &str, limit: usize, offline: bool) -> Result<Vec<UniProtHit>, String> {
    let q = query.trim();
    if q.is_empty() {
        return Err("empty UniProt search query".into());
    }
    let size = limit.clamp(1, 25);
    let base = endpoint("MODELDIVE_UNIPROT_ENDPOINT", DEFAULT_UNIPROT);
    let url = format!("{base}/uniprotkb/search?query={}&format=json&size={size}", percent_encode(q));
    let bytes = fetch_bytes(&url, true, offline)?;
    let text = std::str::from_utf8(&bytes).map_err(|_| "UniProt search response is not UTF-8".to_string())?;
    let val = Json::parse(text).map_err(|e| format!("UniProt search JSON: {e}"))?;
    let results = val.get("results").and_then(Json::as_array).ok_or("UniProt search: missing results array")?;
    Ok(results.iter().map(parse_uniprot_hit).filter(|h| !h.accession.is_empty()).collect())
}

/// Fetch detailed UniProtKB metadata, sequence, function, and PDB / InterPro / AlphaFold cross-refs.
pub fn fetch_uniprot_entry(accession: &str, cache_dir: &Path, offline: bool) -> Result<UniProtEntry, String> {
    let acc = sanitize_id(accession)?;
    let base = endpoint("MODELDIVE_UNIPROT_ENDPOINT", DEFAULT_UNIPROT);
    let cache = cache_dir.join("uniprot").join(format!("{acc}.json"));
    let url = format!("{base}/uniprotkb/{acc}.json");
    let (bytes, _) = read_or_fetch(&cache, &url, true, offline)?;
    let text = std::str::from_utf8(&bytes).map_err(|_| "UniProt entry is not UTF-8".to_string())?;
    let val = Json::parse(text).map_err(|e| format!("UniProt entry JSON: {e}"))?;
    let hit = parse_uniprot_hit(&val);
    let sequence = val.at(&["sequence", "value"]).and_then(Json::as_str).unwrap_or("").to_string();
    let function = val
        .get("comments")
        .and_then(Json::as_array)
        .and_then(|arr| {
            arr.iter()
                .find(|c| c.get("commentType").and_then(Json::as_str) == Some("FUNCTION"))
                .and_then(|c| c.get("texts"))
                .and_then(Json::as_array)
                .and_then(|t| t.first())
                .and_then(|x| x.get("value"))
                .and_then(Json::as_str)
        })
        .unwrap_or("")
        .to_string();

    let (mut pdb_ids, mut interpro_ids, mut alphafold_ids) = (Vec::new(), Vec::new(), Vec::new());
    if let Some(xrefs) = val.get("uniProtKBCrossReferences").and_then(Json::as_array) {
        for x in xrefs {
            let db = x.get("database").and_then(Json::as_str).unwrap_or("");
            let id = x.get("id").and_then(Json::as_str).unwrap_or("");
            if id.is_empty() {
                continue;
            }
            match db {
                "PDB" => pdb_ids.push(id.to_string()),
                "InterPro" => interpro_ids.push(id.to_string()),
                "AlphaFoldDB" => alphafold_ids.push(id.to_string()),
                _ => {}
            }
        }
    }
    Ok(UniProtEntry { hit, sequence, function, pdb_ids, interpro_ids, alphafold_ids })
}

// ---------------------------------------------------------------- RCSB PDB

#[derive(Clone, Debug)]
pub struct PdbBundle {
    pub pdb_id: String,
    pub title: String,
    pub method: String,
    pub resolution: Option<f64>,
    pub release_date: String,
    pub structure: Structure,
    pub cif_path: Option<PathBuf>,
    pub from_cache: bool,
}

impl PdbBundle {
    pub fn to_json(&self) -> Json {
        obj! {
            "pdb_id" => self.pdb_id.as_str(),
            "title" => self.title.as_str(),
            "method" => self.method.as_str(),
            "resolution" => self.resolution.map(Json::from).unwrap_or(Json::Null),
            "release_date" => self.release_date.as_str(),
            "residues" => self.structure.ca().len(),
            "atoms" => self.structure.atoms.len(),
            "from_cache" => self.from_cache,
        }
    }
}

/// Fetch an experimental 3-D structure (mmCIF) and metadata from RCSB PDB.
pub fn fetch_pdb(pdb_id: &str, cache_dir: &Path, offline: bool) -> Result<PdbBundle, String> {
    let id = sanitize_id(pdb_id)?;
    let files_base = endpoint("MODELDIVE_RCSB_FILES_ENDPOINT", DEFAULT_RCSB_FILES);
    let data_base = endpoint("MODELDIVE_RCSB_DATA_ENDPOINT", DEFAULT_RCSB_DATA);
    let dir = cache_dir.join("pdb").join(&id);
    let cif_path = dir.join(format!("{id}.cif"));
    let cif_url = format!("{files_base}/download/{id}.cif");
    let (cif_bytes, from_cache) = read_or_fetch(&cif_path, &cif_url, false, offline)?;
    let mut structure = bio::read_mmcif(&cif_bytes)?;

    let meta_path = dir.join(format!("{id}-meta.json"));
    let meta_url = format!("{data_base}/rest/v1/core/entry/{id}");
    let (mut title, mut method, mut resolution, mut release_date) = (structure.title.clone(), String::new(), None, String::new());
    if let Ok((mb, _)) = read_or_fetch(&meta_path, &meta_url, true, offline) {
        if let Ok(text) = std::str::from_utf8(&mb) {
            if let Ok(j) = Json::parse(text) {
                if let Some(t) = j.at(&["struct", "title"]).and_then(Json::as_str) {
                    title = t.to_string();
                }
                if let Some(m) = j.get("exptl").and_then(Json::as_array).and_then(|a| a.first()).and_then(|x| x.get("method")).and_then(Json::as_str) {
                    method = m.to_string();
                }
                resolution = j.at(&["rcsb_entry_info", "resolution_combined"]).and_then(Json::as_array).and_then(|a| a.first()).and_then(Json::as_f64);
                if let Some(d) = j.at(&["rcsb_accession_info", "initial_release_date"]).and_then(Json::as_str) {
                    release_date = d.chars().take(10).collect();
                }
            }
        }
    }
    if structure.title.is_empty() {
        structure.title = if title.is_empty() { format!("PDB {id}") } else { format!("PDB {id} · {title}") };
    }
    Ok(PdbBundle { pdb_id: id, title, method, resolution, release_date, structure, cif_path: Some(cif_path), from_cache })
}

// ---------------------------------------------------------------- InterPro Domains

#[derive(Clone, Debug, PartialEq, Default)]
pub struct InterProDomain {
    pub accession: String,
    pub name: String,
    pub source_db: String,
    pub start: usize,
    pub end: usize,
}

impl InterProDomain {
    pub fn to_json(&self) -> Json {
        obj! {
            "accession" => self.accession.as_str(),
            "name" => self.name.as_str(),
            "source_db" => self.source_db.as_str(),
            "start" => self.start,
            "end" => self.end,
        }
    }
}

const MAX_INTERPRO_PAGES: usize = 16;

/// Fetch annotated InterPro / Pfam domain ranges for a UniProt accession (following bounded `next`
/// pagination links and caching the aggregated results atomically).
pub fn fetch_interpro_domains(uniprot_id: &str, cache_dir: &Path, offline: bool) -> Result<Vec<InterProDomain>, String> {
    let acc = sanitize_id(uniprot_id)?;
    let base = endpoint("MODELDIVE_INTERPRO_ENDPOINT", DEFAULT_INTERPRO);
    let cache = cache_dir.join("interpro").join(format!("{acc}.json"));
    let all_results: Vec<Json> = if let Ok(bytes) = std::fs::read(&cache) {
        if !bytes.is_empty() {
            let text = std::str::from_utf8(&bytes).map_err(|_| "InterPro cached response is not UTF-8".to_string())?;
            let val = Json::parse(text).map_err(|e| format!("InterPro JSON: {e}"))?;
            val.get("results").and_then(Json::as_array).map(<[Json]>::to_vec).unwrap_or_default()
        } else {
            Vec::new()
        }
    } else {
        Vec::new()
    };
    let results = if !all_results.is_empty() {
        all_results
    } else {
        let mut combined: Vec<Json> = Vec::new();
        let mut next_url = format!("{base}/entry/interpro/protein/uniprot/{acc}?format=json");
        for _ in 0..MAX_INTERPRO_PAGES {
            validate_bio_url(&next_url)?;
            let bytes = fetch_bytes(&next_url, true, offline)?;
            let text = std::str::from_utf8(&bytes).map_err(|_| "InterPro response is not UTF-8".to_string())?;
            let val = Json::parse(text).map_err(|e| format!("InterPro JSON: {e}"))?;
            if let Some(arr) = val.get("results").and_then(Json::as_array) {
                combined.extend(arr.iter().cloned());
            }
            match val.get("next").and_then(Json::as_str).filter(|s| !s.is_empty()) {
                Some(n) if n != next_url => next_url = n.to_string(),
                _ => break,
            }
        }
        let cached_doc = obj! { "results" => Json::Array(combined.clone()) };
        let _ = crate::map::atomic_write(&cache, cached_doc.to_compact().as_bytes());
        combined
    };
    let mut out = Vec::new();
    for item in &results {
        let accession = item.at(&["metadata", "accession"]).and_then(Json::as_str).unwrap_or("").to_string();
        let name = item.at(&["metadata", "name"]).and_then(Json::as_str).unwrap_or("").to_string();
        let source_db = item.at(&["metadata", "source_database"]).and_then(Json::as_str).unwrap_or("interpro").to_string();
        if let Some(prots) = item.get("proteins").and_then(Json::as_array) {
            for pr in prots {
                if let Some(locs) = pr.get("entry_protein_locations").and_then(Json::as_array) {
                    for loc in locs {
                        if let Some(frags) = loc.get("fragments").and_then(Json::as_array) {
                            for fr in frags {
                                let start = fr.get("start").and_then(Json::as_i64).unwrap_or(0).max(0) as usize;
                                let end = fr.get("end").and_then(Json::as_i64).unwrap_or(0).max(0) as usize;
                                if start > 0 && end >= start {
                                    out.push(InterProDomain { accession: accession.clone(), name: name.clone(), source_db: source_db.clone(), start, end });
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    out.sort_by_key(|d| (d.start, d.end));
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};
    use std::thread;

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    fn sample_cif(title: &str) -> String {
        let mut s = format!(
            "data_AF\n_struct.title '{title}'\n\
             loop_\n_struct_conf.conf_type_id\n_struct_conf.beg_auth_asym_id\n_struct_conf.beg_auth_seq_id\n_struct_conf.end_auth_asym_id\n_struct_conf.end_auth_seq_id\n\
             HELX_P A 1 A 8\n#\n\
             loop_\n_struct_sheet_range.beg_auth_asym_id\n_struct_sheet_range.beg_auth_seq_id\n_struct_sheet_range.end_auth_asym_id\n_struct_sheet_range.end_auth_seq_id\n\
             A 10 A 12\n#\n\
             loop_\n_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n_atom_site.label_atom_id\n_atom_site.label_comp_id\n_atom_site.label_asym_id\n_atom_site.label_seq_id\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n_atom_site.B_iso_or_equiv\n_atom_site.pdbx_PDB_model_num\n"
        );
        for i in 0..12 {
            let a = i as f64 * 1.745;
            let plddt = if i < 8 { 94.5 } else { 42.0 };
            s.push_str(&format!("ATOM {} C CA ALA A {} {:.3} {:.3} {:.3} {:.2} 1\n", i + 1, i + 1, 2.3 * a.cos(), 2.3 * a.sin(), 1.5 * i as f64, plddt));
        }
        s.push_str("#\n");
        s
    }

    #[test]
    fn sanitize_rejects_traversal() {
        assert_eq!(sanitize_id(" p04637 ").unwrap(), "P04637");
        assert!(sanitize_id("../etc/passwd").is_err());
        assert!(sanitize_id("P04637?x=1").is_err());
        assert!(sanitize_id("").is_err());
    }

    #[test]
    fn parse_pae_v4_and_v2_formats() {
        let v4 = br#"[{"predicted_aligned_error": [[0.5, 2.0], [2.5, 0.4]], "max_predicted_aligned_error": 31.75}]"#;
        let m4 = parse_pae_json(v4).unwrap();
        assert_eq!(m4.values.len(), 2);
        assert!((m4.values[0][1] - 2.0).abs() < 1e-9);
        assert!((m4.max_pae - 31.75).abs() < 1e-9);

        let v2 = br#"[{"residue1": [1, 1, 2, 2], "residue2": [1, 2, 1, 2], "distance": [0.5, 4.2, 4.1, 0.3], "max_predicted_aligned_error": 30.0}]"#;
        let m2 = parse_pae_json(v2).unwrap();
        assert_eq!(m2.values.len(), 2);
        assert!((m2.values[0][1] - 4.2).abs() < 1e-9);
        assert!((m2.values[1][0] - 4.1).abs() < 1e-9);
    }

    #[test]
    fn parse_alphafold_isoform_and_large_protein_warnings() {
        let raw = br#"[
            {"entryId": "AF-P11532-F1", "uniprotAccession": "P11532-2", "sequenceEnd": 3685, "globalMetricValue": 78.2, "cifUrl": "http://x/a.cif"}
        ]"#;
        let e = parse_alphafold_entries("P11532", raw).unwrap();
        assert_eq!(e.uniprot_accession, "P11532-2");
        assert_eq!(e.warnings.len(), 2);
        assert!(e.warnings[0].contains("isoform"));
        assert!(e.warnings[1].contains("2700"));
    }

    #[test]
    fn loopback_alphafold_uniprot_pdb_interpro_and_cache() {
        let _guard = ENV_LOCK.lock().unwrap();
        let cif = sample_cif("AlphaFold Monomer v4 P04637").into_bytes();
        let pdb_cif = sample_cif("Experimental Ubiquitin 1UBQ").into_bytes();
        let pae = br#"[{"predicted_aligned_error": [[0.4, 1.2], [1.1, 0.5]], "max_predicted_aligned_error": 31.75}]"#.to_vec();
        let uniprot_search = br#"{"results":[{"primaryAccession":"P04637","uniProtkbId":"P53_HUMAN","entryType":"UniProtKB reviewed (Swiss-Prot)","proteinDescription":{"recommendedName":{"fullName":{"value":"Cellular tumor antigen p53"}}},"genes":[{"geneName":{"value":"TP53"}}],"organism":{"scientificName":"Homo sapiens"},"sequence":{"length":393}}]}"#.to_vec();
        let uniprot_entry = br#"{"primaryAccession":"P04637","uniProtkbId":"P53_HUMAN","entryType":"UniProtKB reviewed (Swiss-Prot)","proteinDescription":{"recommendedName":{"fullName":{"value":"Cellular tumor antigen p53"}}},"genes":[{"geneName":{"value":"TP53"}}],"organism":{"scientificName":"Homo sapiens"},"sequence":{"length":12,"value":"AAAAAAAAAAAA"},"comments":[{"commentType":"FUNCTION","texts":[{"value":"Tumor suppressor"}]}],"uniProtKBCrossReferences":[{"database":"PDB","id":"1UBQ"},{"database":"InterPro","id":"IPR011615"},{"database":"AlphaFoldDB","id":"P04637"}]}"#.to_vec();
        let rcsb_meta = br#"{"struct":{"title":"Ubiquitin crystal structure"},"exptl":[{"method":"X-RAY DIFFRACTION"}],"rcsb_entry_info":{"resolution_combined":[1.8]},"rcsb_accession_info":{"initial_release_date":"1987-01-02T00:00:00Z"}}"#.to_vec();
        let interpro = br#"{"results":[{"metadata":{"accession":"IPR011615","name":"p53 DNA-binding domain","source_database":"interpro"},"proteins":[{"entry_protein_locations":[{"fragments":[{"start":1,"end":8}]}]}]}]}"#.to_vec();

        // Bind first so we know exact server base URL for cifUrl / paeDocUrl inside metadata JSON.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        drop(listener);
        let _ = addr; // Re-use helper with dynamic route table below.

        // Two-step server: inject base URL into AFDB metadata via placeholder replacement.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let afdb_meta = format!(
            r#"[{{"entryId":"AF-P04637-F1","uniprotAccession":"P04637","uniprotId":"P53_HUMAN","gene":"TP53","organismScientificName":"Homo sapiens","taxId":9606,"uniprotDescription":"Cellular tumor antigen p53","latestVersion":4,"uniprotSequence":"AAAAAAAAAAAA","sequenceStart":1,"sequenceEnd":12,"globalMetricValue":77.0,"fractionPlddtVeryHigh":0.667,"fractionPlddtConfident":0.0,"fractionPlddtLow":0.0,"fractionPlddtVeryLow":0.333,"cifUrl":"{base}/files/AF-P04637.cif","paeDocUrl":"{base}/files/AF-P04637-pae.json"}}]"#
        )
        .into_bytes();
        let routes: Vec<(String, u16, Vec<u8>)> = vec![
            ("/api/prediction/P04637".into(), 200, afdb_meta),
            ("/files/AF-P04637.cif".into(), 200, cif),
            ("/files/AF-P04637-pae.json".into(), 200, pae),
            ("/uniprotkb/search?query=TP53&format=json&size=5".into(), 200, uniprot_search),
            ("/uniprotkb/P04637.json".into(), 200, uniprot_entry),
            ("/download/1UBQ.cif".into(), 200, pdb_cif),
            ("/rest/v1/core/entry/1UBQ".into(), 200, rcsb_meta),
            ("/entry/interpro/protein/uniprot/P04637?format=json".into(), 200, interpro),
        ];
        let hits = Arc::new(Mutex::new(0usize));
        let hits_c = hits.clone();
        thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let mut stream = stream;
                let mut buf = [0u8; 4096];
                let n = stream.read(&mut buf).unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]);
                let path = req.lines().next().and_then(|l| l.split_whitespace().nth(1)).unwrap_or("/");
                *hits_c.lock().unwrap() += 1;
                let (code, body) = routes.iter().find(|(p, _, _)| p == path).map(|(_, c, b)| (*c, b.as_slice())).unwrap_or((404, b"not found"));
                let resp = format!("HTTP/1.1 {code} OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len());
                let _ = stream.write_all(resp.as_bytes());
                let _ = stream.write_all(body);
            }
        });

        let cache = std::env::temp_dir().join(format!("md_bio_db_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&cache);
        std::env::set_var("MODELDIVE_AFDB_ENDPOINT", &base);
        std::env::set_var("MODELDIVE_UNIPROT_ENDPOINT", &base);
        std::env::set_var("MODELDIVE_RCSB_DATA_ENDPOINT", &base);
        std::env::set_var("MODELDIVE_RCSB_FILES_ENDPOINT", &base);
        std::env::set_var("MODELDIVE_INTERPRO_ENDPOINT", &base);

        // Offline gate rejects uncached requests cleanly.
        assert!(fetch_alphafold("P04637", &cache, true).is_err());

        // Online fetch populates structure, SS ranges, pLDDT, PAE, and cache.
        let b = fetch_alphafold("P04637", &cache, false).unwrap();
        assert!(!b.from_cache);
        assert_eq!(b.entry.gene, "TP53");
        assert_eq!(b.structure.ca().len(), 12);
        assert_eq!(b.structure.ss.len(), 2);
        assert!(b.structure.looks_like_alphafold());
        assert_eq!(b.pae.as_ref().unwrap().values.len(), 2);

        // Second call works even with offline = true because disk cache serves it!
        let before = *hits.lock().unwrap();
        let b2 = fetch_alphafold("P04637", &cache, true).unwrap();
        assert!(b2.from_cache);
        assert_eq!(*hits.lock().unwrap(), before);

        // UniProt search & entry
        let found = search_uniprot("TP53", 5, false).unwrap();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].accession, "P04637");
        assert!(found[0].reviewed);
        let ue = fetch_uniprot_entry("P04637", &cache, false).unwrap();
        assert_eq!(ue.pdb_ids, vec!["1UBQ"]);
        assert_eq!(ue.alphafold_ids, vec!["P04637"]);

        // RCSB PDB
        let pdb = fetch_pdb("1UBQ", &cache, false).unwrap();
        assert_eq!(pdb.method, "X-RAY DIFFRACTION");
        assert_eq!(pdb.resolution, Some(1.8));
        assert_eq!(pdb.structure.ca().len(), 12);

        // InterPro domains
        let doms = fetch_interpro_domains("P04637", &cache, false).unwrap();
        assert_eq!(doms.len(), 1);
        assert_eq!((doms[0].accession.as_str(), doms[0].start, doms[0].end), ("IPR011615", 1, 8));

        let _ = std::fs::remove_dir_all(&cache);
        for v in ["MODELDIVE_AFDB_ENDPOINT", "MODELDIVE_UNIPROT_ENDPOINT", "MODELDIVE_RCSB_DATA_ENDPOINT", "MODELDIVE_RCSB_FILES_ENDPOINT", "MODELDIVE_INTERPRO_ENDPOINT"] {
            std::env::remove_var(v);
        }
    }
}
