//! A small XML reader: elements, attributes and text (PMML, OpenVINO IR and the like).
//! Comments, processing instructions, DOCTYPE and CDATA are handled; namespaces are kept in the
//! names ("pmml:Node") and `local` strips them. Untrusted input: depth and size are bounded.

use crate::{bail, Result};

#[derive(Debug, Clone, Default)]
pub struct Element {
    pub name: String,
    pub attrs: Vec<(String, String)>,
    pub children: Vec<Element>,
    pub text: String,
}

impl Element {
    /// The name without a namespace prefix.
    pub fn local(&self) -> &str {
        self.name.rsplit(':').next().unwrap_or(&self.name)
    }
    pub fn attr(&self, key: &str) -> Option<&str> {
        self.attrs.iter().find(|(k, _)| k == key).map(|(_, v)| v.as_str())
    }
    pub fn child(&self, name: &str) -> Option<&Element> {
        self.children.iter().find(|c| c.local() == name)
    }
    pub fn all<'a>(&'a self, name: &'a str) -> impl Iterator<Item = &'a Element> + 'a {
        self.children.iter().filter(move |c| c.local() == name)
    }
}

const MAX_DEPTH: usize = 256;
const MAX_NODES: usize = 4_000_000;

fn unescape(s: &str) -> String {
    if !s.contains('&') {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(i) = rest.find('&') {
        out.push_str(&rest[..i]);
        let after = &rest[i..];
        let Some(end) = after.bytes().take(13).position(|b| b == b';') else {
            out.push('&');
            rest = &after[1..];
            continue;
        };
        let ent = &after[1..end];
        let ch = match ent {
            "lt" => Some('<'),
            "gt" => Some('>'),
            "amp" => Some('&'),
            "quot" => Some('"'),
            "apos" => Some('\''),
            _ if ent.starts_with("#x") => u32::from_str_radix(&ent[2..], 16).ok().and_then(char::from_u32),
            _ if ent.starts_with('#') => ent[1..].parse().ok().and_then(char::from_u32),
            _ => None,
        };
        match ch {
            Some(c) => out.push(c),
            None => out.push_str(&after[..=end]),
        }
        rest = &after[end + 1..];
    }
    out.push_str(rest);
    out
}

/// Parse a document; returns its root element.
pub fn parse(text: &str) -> Result<Element> {
    let b = text.as_bytes();
    let mut i = 0;
    let mut stack: Vec<Element> = vec![Element::default()];
    let mut count = 0usize;
    while i < b.len() {
        if b[i] != b'<' {
            let end = text[i..].find('<').map_or(b.len(), |e| i + e);
            if let Some(top) = stack.last_mut() {
                let t = text[i..end].trim();
                if !t.is_empty() && top.text.len() < 1 << 26 {
                    top.text.push_str(&unescape(t));
                }
            }
            i = end;
            continue;
        }
        let rest = &text[i..];
        if let Some(after_comment) = rest.strip_prefix("<!--") {
            i += after_comment.find("-->").map_or(rest.len(), |e| e + 7);
        } else if let Some(after_cdata) = rest.strip_prefix("<![CDATA[") {
            let end = after_cdata.find("]]>").map_or(rest.len(), |e| e + 9);
            if let Some(top) = stack.last_mut() {
                if top.text.len() < 1 << 26 {
                    let take = &rest[9..end];
                    let rem = (1 << 26) - top.text.len();
                    if take.len() <= rem {
                        top.text.push_str(take);
                    }
                }
            }
            i += end.saturating_add(3).min(rest.len());
        } else if rest.starts_with("<?") || rest.starts_with("<!") {
            i += rest.find('>').map_or(rest.len(), |e| e + 1);
        } else if rest.starts_with("</") {
            let end = rest.find('>').ok_or_else(|| crate::Error::new("XML: unterminated closing tag"))?;
            if stack.len() < 2 {
                bail!("XML: a closing tag without an opening one");
            }
            let done = stack.pop().unwrap_or_default();
            if let Some(parent) = stack.last_mut() {
                parent.children.push(done);
            }
            i += end + 1;
        } else {
            // An opening tag: name, attributes, maybe self-closing. Quotes may hide '>'.
            let mut j = 1;
            let mut quote = 0u8;
            while j < rest.len() {
                let c = rest.as_bytes()[j];
                if quote != 0 {
                    if c == quote {
                        quote = 0;
                    }
                } else if c == b'"' || c == b'\'' {
                    quote = c;
                } else if c == b'>' {
                    break;
                }
                j += 1;
            }
            if j >= rest.len() {
                bail!("XML: unterminated tag");
            }
            let inner = &rest[1..j];
            let closed = inner.ends_with('/');
            let inner = inner.trim_end_matches('/');
            let name_end = inner.find(|c: char| c.is_whitespace()).unwrap_or(inner.len());
            let mut el = Element { name: inner[..name_end].to_string(), ..Default::default() };
            let mut a = inner[name_end..].trim_start();
            while !a.is_empty() {
                let Some(eq) = a.find('=') else { break };
                let key = a[..eq].trim().to_string();
                let v = a[eq + 1..].trim_start();
                let Some(q) = v.chars().next().filter(|c| *c == '"' || *c == '\'') else { break };
                let Some(close) = v[1..].find(q) else { break };
                el.attrs.push((key, unescape(&v[1..1 + close])));
                a = v[close + 2..].trim_start();
            }
            count += 1;
            if count > MAX_NODES {
                bail!("XML: too many elements");
            }
            if closed {
                if let Some(parent) = stack.last_mut() {
                    parent.children.push(el);
                }
            } else {
                if stack.len() > MAX_DEPTH {
                    bail!("XML: nested too deeply");
                }
                stack.push(el);
            }
            i += j + 1;
        }
    }
    while stack.len() > 1 {
        // Unclosed elements: close them (tolerant, like a browser).
        let done = stack.pop().unwrap_or_default();
        if let Some(parent) = stack.last_mut() {
            parent.children.push(done);
        }
    }
    let doc = stack.pop().unwrap_or_default();
    doc.children.into_iter().next().ok_or_else(|| crate::Error::new("XML: no root element"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stray_ampersands_do_not_search_the_whole_text() {
        assert_eq!(unescape("a &lt; b & some more text &#x41;&amp;"), "a < b & some more text A&");
        assert_eq!(unescape("&é;&"), "&é;&");
        // Two million ampersands and no semicolon: a full search from each is 2e12 steps.
        let t = std::time::Instant::now();
        assert_eq!(unescape(&"&".repeat(2_000_000)).len(), 2_000_000);
        assert!(t.elapsed().as_secs() < 20);
    }
}
