//! How deep every page goes, and what every kind of model gets, asked from the pages themselves.
//! `cargo test --release -p modeldive-studio --test depth -- --ignored --nocapture` prints both.
use modeldive_engine::graph::Family;
use modeldive_studio::{views, ModelKind};

fn kinds() -> Vec<ModelKind> {
    use ModelKind::*;
    vec![TextGeneration, Translation, SpeechToText, TextToSpeech, Encoder, VisionEncoder, ImageGeneration, Network(Family::Convolutional), Network(Family::Recurrent), Network(Family::Mlp), Network(Family::Autoencoder), Policy, Forecaster, Gnn, Generative, Recommender]
}




#[test]
#[ignore = "a report, printed"]
fn report() {
    println!("PAGE\tGROUP\tACTIONS\tRESULTS\tREADS\tIDEAS\tKINDS");
    for v in views::all() {
        let a = v.actions();
        let results = a.iter().filter(|x| !x.result.is_empty()).count();
        let reads = a.iter().filter(|x| x.read_only).count();
        let n = kinds().iter().filter(|k| v.applies(**k)).count();
        println!("{}\t{}\t{}\t{results}\t{reads}\t{}\t{n}", v.name(), v.group(), a.len(), modeldive_studio::components::why::behind(v.name()).len());
    }
    println!("KIND\tPAGES\tPER GROUP\tNAMES");
    let all = views::all();
    for k in kinds() {
        let own: Vec<&str> = all.iter().filter(|v| v.applies(k) && !v.works_without_model()).map(|v| v.name()).collect();
        let mut groups: Vec<(&str, usize)> = Vec::new();
        for v in all.iter().filter(|v| v.applies(k) && !v.works_without_model()) {
            match groups.iter_mut().find(|g| g.0 == v.group()) {
                Some(g) => g.1 += 1,
                None => groups.push((v.group(), 1)),
            }
        }
        let what = match k { ModelKind::Network(f) => f.title().to_string(), _ => k.title().to_string() };
        println!("{what}\t{}\t{groups:?}\t{}", own.len(), own.join(", "));
    }

}
