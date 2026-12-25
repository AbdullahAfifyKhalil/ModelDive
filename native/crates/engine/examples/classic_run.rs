//! Run saved classic models on rows and print every output as one JSON line per model:
//! `classic_run FOLDER` reads FOLDER/<name>.joblib with FOLDER/<name>.csv.

use modeldive_engine::graph::{Flow, Network, Tensor};

fn run(model: &std::path::Path) -> Result<String, String> {
    let text = std::fs::read_to_string(model.with_extension("csv")).map_err(|e| e.to_string())?;
    let rows: Vec<Vec<f32>> = text.lines().map(|l| l.split(',').filter_map(|v| v.trim().parse().ok()).collect()).collect();
    let net = Network::open(model).map_err(|e| e.0)?;
    let feed = Tensor::new(vec![rows.len(), rows[0].len()], rows.concat());
    let out = net.run(vec![(net.inputs[0].name.clone(), feed)], &mut |_| Flow::Continue).map_err(|e| e.0)?;
    let mut parts = Vec::new();
    for o in &net.outputs {
        let t = out.get(&o.name).ok_or("an output is missing")?;
        parts.push(match t.as_strings() {
            Some(s) => format!("{s:?}"),
            None => format!("[{}]", t.data.iter().map(|v| if v.is_finite() { format!("{v}") } else { "NaN".into() }).collect::<Vec<_>>().join(",")),
        });
    }
    Ok(format!("[{}]", parts.join(",")))
}

fn main() {
    let dir = std::env::args().nth(1).expect("a folder of models");
    let mut files: Vec<_> = std::fs::read_dir(dir).expect("folder").flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|e| e == "joblib") && p.with_extension("csv").exists()).collect();
    files.sort();
    for f in files {
        let name = f.file_stem().unwrap_or_default().to_string_lossy().into_owned();
        match run(&f) {
            Ok(v) => println!("{{\"name\":\"{name}\",\"out\":{v}}}"),
            Err(e) => println!("{{\"name\":\"{name}\",\"error\":{e:?}}}"),
        }
    }
}
