//! Debug aid: run a network on an input file and print every node's output shape.
//! `cargo run --release -p modeldive-engine --example trace_net MODEL INPUT`
use modeldive_engine::graph::{Flow, Network};
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let net = match Network::open(std::path::Path::new(&a[1])) { Ok(n) => n, Err(e) => { eprintln!("{e}"); return } };
    let feeds = net.feed_file(std::path::Path::new(&a[2])).unwrap_or_default();
    let r = net.run(feeds, &mut |s| { println!("{} {} {:?} {:?}", s.index, s.node.op, s.output.shape, &s.output.data[..s.output.data.len().min(3)]); Flow::Continue });
    if let Err(e) = r { println!("ERROR {e}") }
}
