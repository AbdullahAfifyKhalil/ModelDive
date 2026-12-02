//! Whole-model facts that need no tensor values: totals, the mix of number types, the module tree.

use crate::{modality, obj, ollama, Json, Source};

#[derive(Debug, Clone, Default)]
pub struct Node {
    pub name: String,
    pub params: u64,
    pub bytes: u64,
    pub tensors: u64,
    /// The tensor at this node, for leaves.
    pub tensor: Option<String>,
    pub children: Vec<Node>,
}

impl Node {
    pub fn to_json(&self) -> Json {
        let mut o = obj! {
            "name" => self.name.clone(),
            "params" => self.params,
            "bytes" => self.bytes,
            "tensors" => self.tensors,
            "children" => Json::Array(self.children.iter().map(Node::to_json).collect()),
        };
        if let Some(t) = &self.tensor {
            o.insert("tensor", t.clone());
        }
        o
    }
}

/// Nest tensors by the dotted (or slashed) components of their names.
pub fn module_tree(source: &dyn Source) -> Node {
    let mut root = Node::default();
    for info in source.tensors() {
        let parts: Vec<&str> = info.name.split(['.', '/']).filter(|p| !p.is_empty()).collect();
        let parts = if parts.is_empty() { vec![info.name.as_str()] } else { parts };
        let mut node = &mut root;
        for part in parts {
            node.params += info.numel();
            node.bytes += info.nbytes;
            node.tensors += 1;
            let index = match node.children.iter().position(|c| c.name == part) {
                Some(i) => i,
                None => {
                    node.children.push(Node { name: part.to_string(), ..Node::default() });
                    node.children.len() - 1
                }
            };
            node = &mut node.children[index];
        }
        node.params += info.numel();
        node.bytes += info.nbytes;
        node.tensors += 1;
        node.tensor = Some(info.name.clone());
    }
    root
}

pub fn summarize(source: &dyn Source) -> Json {
    let mut by_dtype: Vec<(String, u64, u64, u64)> = Vec::new();
    for info in source.tensors() {
        match by_dtype.iter_mut().find(|(d, ..)| *d == info.dtype) {
            Some(slot) => {
                slot.1 += info.numel();
                slot.2 += info.nbytes;
                slot.3 += 1;
            }
            None => by_dtype.push((info.dtype.clone(), info.numel(), info.nbytes, 1)),
        }
    }
    by_dtype.sort_by_key(|a| std::cmp::Reverse(a.2));
    let path = source.path();
    obj! {
        "name" => ollama::name_for(path).unwrap_or_else(|| crate::source::display_name(path)),
        "path" => path.display().to_string(),
        "format" => source.format(),
        "params" => source.tensors().iter().map(|t| t.numel()).sum::<u64>(),
        "bytes" => source.tensors().iter().map(|t| t.nbytes).sum::<u64>(),
        "tensor_count" => source.tensors().len(),
        "dtypes" => Json::Array(by_dtype.into_iter().map(|(d, p, b, t)| obj! { "dtype" => d, "params" => p, "bytes" => b, "tensors" => t }).collect()),
        "kind" => modality::detect(source),
        "metadata" => source.metadata(),
        "config" => source.config(),
        "extras" => source.extras(),
    }
}
