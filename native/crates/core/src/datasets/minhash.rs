//! Near-duplicate detection: MinHash signatures over word shingles, bucketed with LSH bands.

const PERMS: usize = 64;
const BANDS: usize = 16;

fn hash64(bytes: &[u8], seed: u64) -> u64 {
    // FNV-1a with a seed mixed in, then a finaliser (splitmix64) so the seeds decorrelate.
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ seed.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^ (h >> 31)
}

/// Lower-cased alphanumeric words.
pub fn words(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).map(|w| w.to_lowercase()).collect()
}

/// The MinHash signature of a text over `k`-word shingles. Short texts (fewer than k words) use
/// the whole text as one shingle.
pub fn signature(text: &str, k: usize) -> [u64; PERMS] {
    let w = words(text);
    let mut sig = [u64::MAX; PERMS];
    let shingles: Vec<String> = if w.len() < k { vec![w.join(" ")] } else { w.windows(k).map(|s| s.join(" ")).collect() };
    for s in &shingles {
        let base = hash64(s.as_bytes(), 0);
        for (i, slot) in sig.iter_mut().enumerate() {
            // One hash per permutation, derived from the base hash and the permutation index.
            let h = hash64(&base.to_le_bytes(), i as u64 + 1);
            if h < *slot {
                *slot = h;
            }
        }
    }
    sig
}

/// Estimated Jaccard similarity of two signatures.
pub fn similarity(a: &[u64; PERMS], b: &[u64; PERMS]) -> f32 {
    a.iter().zip(b).filter(|(x, y)| x == y).count() as f32 / PERMS as f32
}

/// Indices of texts that have a near duplicate (estimated Jaccard ≥ `threshold`) earlier in the
/// list, found with banded LSH so the work stays near linear.
pub fn near_duplicates(texts: &[String], k: usize, threshold: f32) -> Vec<usize> {
    let sigs: Vec<[u64; PERMS]> = texts.iter().map(|t| signature(t, k)).collect();
    let rows = PERMS / BANDS;
    let mut buckets: std::collections::HashMap<(usize, u64), Vec<usize>> = std::collections::HashMap::new();
    let mut dups = Vec::new();
    for (i, sig) in sigs.iter().enumerate() {
        let mut found = false;
        let mut keys = Vec::with_capacity(BANDS);
        for b in 0..BANDS {
            let band = &sig[b * rows..(b + 1) * rows];
            let mut bytes = Vec::with_capacity(rows * 8);
            for v in band {
                bytes.extend(v.to_le_bytes());
            }
            let key = (b, hash64(&bytes, 7));
            if !found {
                if let Some(cands) = buckets.get(&key) {
                    if cands.iter().take(32).any(|&j| similarity(&sigs[j], sig) >= threshold) {
                        found = true;
                    }
                }
            }
            keys.push(key);
        }
        if found {
            dups.push(i);
        } else {
            for key in keys {
                buckets.entry(key).or_default().push(i);
            }
        }
    }
    dups
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn similar_texts_share_hashes() {
        let a = "the quick brown fox jumps over the lazy dog and runs away into the forest at night";
        let b = "the quick brown fox jumps over the lazy dog and runs away into the forest at noon";
        let c = "completely different words about cooking pasta with tomatoes and basil in summer";
        let (sa, sb, sc) = (signature(a, 3), signature(b, 3), signature(c, 3));
        assert!(similarity(&sa, &sb) > 0.6, "{}", similarity(&sa, &sb));
        assert!(similarity(&sa, &sc) < 0.2, "{}", similarity(&sa, &sc));
        assert_eq!(similarity(&sa, &sa), 1.0);
    }

    #[test]
    fn finds_near_duplicates() {
        let texts: Vec<String> = vec![
            "one two three four five six seven eight nine ten eleven twelve".into(),
            "something else entirely with no overlap at all in any way".into(),
            "one two three four five six seven eight nine ten eleven thirteen".into(),
            "one two three four five six seven eight nine ten eleven twelve".into(),
        ];
        let d = near_duplicates(&texts, 3, 0.5);
        assert_eq!(d, vec![2, 3]);
    }
}
