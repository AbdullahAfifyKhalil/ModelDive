//! Other written forms of a glossary term's translated name, so the narration's words are found
//! (and underlined) when they are plural or in a construct form: Hebrew "שכבות"/"שכבת" for
//! "שכבה", "טבלת ההטמעה" for "טבלת הטמעה"; Arabic broken plurals such as "طبقات" for "طبقة".

/// Hebrew: plural and construct forms of each word, and the article on the words after the first.
fn hebrew(name: &str) -> Vec<String> {
    let forms = |w: &str| -> Vec<String> {
        let mut out = vec![w.to_string()];
        if w.chars().count() < 3 || !w.chars().all(|c| ('\u{05D0}'..='\u{05EA}').contains(&c)) {
            return out;
        }
        if let Some(stem) = w.strip_suffix('ה') {
            out.push(format!("{stem}ות"));
            out.push(format!("{stem}ת"));
        } else {
            // A final letter takes its ordinary shape before an ending (טוקן → טוקנים).
            let mut stem: Vec<char> = w.chars().collect();
            if let Some(last) = stem.last_mut() {
                *last = match *last {
                    'ן' => 'נ',
                    'ם' => 'מ',
                    'ך' => 'כ',
                    'ף' => 'פ',
                    'ץ' => 'צ',
                    c => c,
                };
            }
            let stem: String = stem.into_iter().collect();
            out.push(format!("{stem}ים"));
            out.push(format!("{stem}י"));
        }
        out
    };
    let words: Vec<&str> = name.split(' ').collect();
    let Some((first, rest)) = words.split_first() else { return Vec::new() };
    let mut out = Vec::new();
    for f in forms(first) {
        if rest.is_empty() {
            out.push(f);
            continue;
        }
        let tail = rest.join(" ");
        out.push(format!("{f} {tail}"));
        out.push(format!("{f} ה{tail}"));
    }
    out
}

/// Arabic broken plurals (and indefinite forms) of the terms the course uses most.
fn arabic(id: &str) -> &'static [&'static str] {
    match id {
        "layer" => &["طبقات", "طبقة"],
        "token" => &["رموز", "رمز"],
        "value" => &["قيم", "قيمة"],
        "key" => &["مفاتيح", "مفتاح"],
        "weight" => &["أوزان", "وزن"],
        "kernel" => &["نوى", "نواة"],
        "feature" => &["سمات", "سمة"],
        "expert" => &["خبراء", "خبير"],
        "gate" => &["بوابات", "بوابة"],
        "patch" => &["رقع"],
        "attention_head" => &["رؤوس الانتباه", "رأس انتباه", "رؤوس انتباه"],
        "activation_function" => &["دالة تنشيط", "دوال التنشيط", "دوال تنشيط"],
        "feature_map" => &["خريطة سمات", "خرائط السمات", "خرائط سمات"],
        "dense_layer" => &["طبقة متصلة بالكامل", "طبقات متصلة بالكامل"],
        "matmul" => &["ضرب مصفوفات", "عمليات ضرب المصفوفات"],
        "hidden_state" => &["حالة خفية"],
        "special_token" => &["الرموز الخاصة", "رموز خاصة"],
        "embedding" => &["تضمينات"],
        _ => &[],
    }
}

/// Extra lowered forms to look for, besides the name itself.
pub fn extra(code: &str, id: &str, name: &str) -> Vec<String> {
    match code {
        "he" => hebrew(name).into_iter().filter(|f| f != name).collect(),
        "ar" => arabic(id).iter().map(|s| s.to_string()).collect(),
        _ => Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hebrew_forms() {
        let f = extra("he", "layer", "שכבה");
        assert!(f.contains(&"שכבות".to_string()) && f.contains(&"שכבת".to_string()));
        let t = extra("he", "embedding_table", "טבלת הטמעה");
        assert!(t.contains(&"טבלת ההטמעה".to_string()));
        assert!(extra("he", "token", "טוקן").contains(&"טוקנים".to_string()));
    }
}
