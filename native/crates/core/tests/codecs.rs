//! The bzip2 and LZMA/xz decoders against files Python's `bz2` and `lzma` wrote
//! (tests/codec_data), plus caps and corrupted streams.

use std::path::Path;

use modeldive_core::codec::{bzip2, xz};

fn data(name: &str) -> Vec<u8> {
    std::fs::read(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/codec_data").join(name)).unwrap()
}

#[test]
fn round_trips() {
    let plain = data("plain.bin");
    assert_eq!(bzip2::decompress(&data("plain.bin.bz2"), 1 << 24).unwrap(), plain);
    let mut two = plain[..150000].to_vec();
    two.extend_from_slice(b"second stream");
    assert_eq!(bzip2::decompress(&data("plain.bin.1.bz2"), 1 << 24).unwrap(), two);
    for f in ["plain.bin.xz", "plain.bin.crc32.xz", "plain.bin.lp.xz"] {
        assert_eq!(xz::decompress_xz(&data(f), 1 << 24).unwrap(), plain, "{f}");
    }
    assert_eq!(xz::decompress_lzma(&data("plain.bin.lzma"), 1 << 24).unwrap(), plain);
    assert!(bzip2::sniff(&data("plain.bin.bz2")) && xz::sniff_xz(&data("plain.bin.xz")) && xz::sniff_lzma(&data("plain.bin.lzma")));
}

#[test]
fn caps_hold() {
    assert!(bzip2::decompress(&data("plain.bin.bz2"), 1000).is_err());
    assert!(xz::decompress_xz(&data("plain.bin.xz"), 1000).is_err());
    assert!(xz::decompress_lzma(&data("plain.bin.lzma"), 1000).is_err());
}

#[test]
fn corrupted_streams_do_not_panic() {
    for f in ["plain.bin.bz2", "plain.bin.xz", "plain.bin.lzma", "plain.bin.1.bz2"] {
        let good = data(f);
        let mut state = 0x1234_5678u32;
        for round in 0..300 {
            let mut bad = good.clone();
            state = state.wrapping_mul(1_103_515_245).wrapping_add(12345);
            let at = (state as usize >> 3) % bad.len();
            match round % 3 {
                0 => bad[at] ^= 1 << (state % 8),
                1 => bad.truncate(at),
                _ => bad[at..].iter_mut().take(16).for_each(|b| *b = (state >> 7) as u8),
            }
            let _ = bzip2::decompress(&bad, 1 << 22);
            let _ = xz::decompress_xz(&bad, 1 << 22);
            let _ = xz::decompress_lzma(&bad, 1 << 22);
        }
    }
}
