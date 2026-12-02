//! CLI for ROADMAP E27: `notes` (annotations) and `session` (saved working sessions).

use modeldive_core::{obj, Error, Json, Result};
use modeldive_studio::notes;
use std::path::Path;

fn opt(args: &[String], k: &str) -> Option<String> {
    args.iter().skip(1).find_map(|a| a.strip_prefix(&format!("{k}=")).map(String::from))
}
fn pos(args: &[String]) -> Vec<&str> {
    args.iter().skip(1).filter(|a| !a.contains('=')).map(String::as_str).collect()
}
fn list(v: Vec<notes::Note>) -> Json {
    Json::Array(v.iter().map(notes::Note::to_json).collect())
}

pub fn run(args: &[String]) -> Option<Result<Json>> {
    let p = pos(args);
    let o = |k: &str| opt(args, k).unwrap_or_default();
    Some(match args.first().map(String::as_str)? {
        // modeldive notes [list [MODEL] | add MODEL TARGET KEY text=… [kind=] [color=] | search QUERY [model=]
        //                  | edit ID [text=] [kind=] [color=] | remove ID | export MODEL [format=] [output=]]
        "notes" => (|| {
            let usage = "notes [list [MODEL] | add MODEL TARGET KEY text=TEXT [kind=note|highlight|pin] [color=] | search QUERY [model=] | edit ID [text=] [kind=] [color=] | remove ID | export MODEL [format=markdown|json|html] [output=]]";
            let need = |i: usize| p.get(i).copied().ok_or_else(|| Error::new(format!("usage: modeldive {usage}")));
            match p.first().copied().unwrap_or("list") {
                "list" => Ok(list(notes::for_model(p.get(1).copied().unwrap_or("")))),
                "add" => notes::add(need(1)?, need(2)?, need(3)?, &o("kind"), &o("text"), &o("color"), &o("about")).map(|n| n.to_json()).map_err(Error::new),
                "search" => Ok(list(notes::search(&o("model"), &p[1..].join(" ")))),
                "edit" => notes::edit(need(1)?, opt(args, "text").as_deref(), opt(args, "kind").as_deref(), opt(args, "color").as_deref()).map(|n| n.to_json()).map_err(Error::new),
                "remove" => notes::remove(need(1)?).map(Json::from).map_err(Error::new),
                "export" => notes::export(need(1)?, &o("format"), opt(args, "output").as_deref().map(Path::new)).map(|p| obj! { "written" => p.display().to_string() }).map_err(Error::new),
                _ => Err(Error::new(format!("usage: modeldive {usage}"))),
            }
        })(),
        // modeldive session [list | show NAME]
        "session" => (|| match p.first().copied().unwrap_or("list") {
            "list" => Ok(Json::Array(notes::list_sessions().iter().map(notes::SessionFile::to_json).collect())),
            "show" => notes::load_session(p.get(1).copied().ok_or_else(|| Error::new("usage: modeldive session show NAME"))?).map(|s| s.to_json()).map_err(Error::new),
            _ => Err(Error::new("usage: modeldive session [list | show NAME]  (restore a session in the app: Notes view, or view.annotations.session_restore)")),
        })(),
        _ => return None,
    })
}
