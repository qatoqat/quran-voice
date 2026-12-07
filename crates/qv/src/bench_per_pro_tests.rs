use super::*;

fn reference() -> Option<Reference> {
    Reference::load(Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../data/ref.json"))).ok()
}

#[test]
fn level_match_is_bench_pers_and_ignores_gain() {
    let rows: Vec<f32> = (0..N_MELS * 50).map(|i| ((i * 7919) % 113) as f32 / 9.0 - 9.0).collect();
    let a = level_matched(rows.clone());
    let b = level_matched(rows.iter().map(|v| v + 2.5).collect());
    assert!(a.iter().zip(&b).all(|(x, y)| (x - y).abs() < 1e-4), "a louder copy levels to the same rows");
    // bench-per: Corpus::normalized shifts and normalizes, bench_per::variants undoes the normalization.
    let norm: (Vec<f32>, Vec<f32>) = ((0..N_MELS).map(|i| i as f32 * 0.1 - 4.0).collect(), (0..N_MELS).map(|i| 1.0 + i as f32 * 0.02).collect());
    let shift = crate::data::match_shift(rows.chunks(N_MELS).map(|r| r.iter().sum::<f32>() / N_MELS as f32).collect());
    let per: Vec<f32> = rows.chunks(N_MELS).flat_map(|r| r.iter().enumerate().map(|(i, v)| (v + shift - norm.0[i]) / norm.1[i] * norm.1[i] + norm.0[i]).collect::<Vec<_>>()).collect();
    assert!(a.iter().zip(&per).all(|(x, y)| (x - y).abs() < 1e-4));
    let speech: Vec<f32> = a.chunks(N_MELS).map(|r| r.iter().sum::<f32>() / N_MELS as f32).collect();
    assert!(crate::data::match_shift(speech).abs() < 1e-4, "levelled rows need no further shift");
}

#[test]
fn sets_load_per_ayah_and_long_files_with_the_trainers_targets() {
    let Some(r) = reference() else { return };
    let dir = std::env::temp_dir().join(format!("qv-per-pro-sets-{}", std::process::id()));
    let (ay, long) = (dir.join("Some_Reader_32kbps"), dir.join("test9"));
    std::fs::create_dir_all(long.join("A_Reader__Murattal")).unwrap();
    std::fs::create_dir_all(&ay).unwrap();
    for f in ["001002.mp3", "001003.mp3", "notes.txt", "1234567.mp3"] {
        std::fs::write(ay.join(f), b"").unwrap();
    }
    let verses = |keys: &[&str]| serde_json::json!({ "verses": keys.iter().map(|k| serde_json::json!({ "key": k, "words": [] })).collect::<Vec<_>>() }).to_string();
    let lr = long.join("A_Reader__Murattal");
    std::fs::write(lr.join("112.wav"), b"").unwrap();
    std::fs::write(lr.join("112.json"), verses(&["112:1", "112:2", "112:3", "112:4"])).unwrap();
    std::fs::write(lr.join("113.wav"), b"").unwrap();
    let a = ayah_clips(&ay, &r, 1).unwrap();
    assert_eq!(a.iter().map(|c| (c.file.as_str(), c.reader.as_str(), c.kind)).collect::<Vec<_>>(), [("001002", "Some_Reader_32kbps", Kind::Ayah), ("001003", "Some_Reader_32kbps", Kind::Ayah)]);
    assert_eq!(a[0].units, r.span_units(1, 2, 2).unwrap());
    assert_eq!(a[0].words, 4);
    let l = long_clips(&long, &r, 1).unwrap();
    assert_eq!(l.len(), 1, "a wav without its json is not a long file");
    assert_eq!((l[0].set.as_str(), l[0].reader.as_str(), l[0].file.as_str(), l[0].kind), ("test9", "A_Reader__Murattal", "112", Kind::Long));
    assert_eq!(l[0].units, r.span_units(112, 1, 4).unwrap());
    assert_eq!(l[0].words, 15);
    std::fs::write(lr.join("112.json"), verses(&["112:1", "112:3"])).unwrap();
    assert!(long_clips(&long, &r, 1).is_err(), "a gap in the verses is refused");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_long_files_preamble_is_freed_but_strict_counts_it() {
    let Some(r) = reference() else { return };
    let units = r.span_units(112, 1, 4).unwrap();
    let c = Clip { kind: Kind::Long, set: "t".into(), reader: "x".into(), file: "112".into(), path: PathBuf::new(), span: (112, 1, 4), units: units.clone(), words: 15 };
    let hyp: Vec<u8> = r.span_units(1, 1, 1).unwrap().into_iter().chain(units.iter().copied()).collect();
    let rec = score("A1", &c, 30.0, &hyp, Inv::Units);
    assert_eq!((rec.head(), rec.free[3]), ([0, 0, 0], hyp.len() - units.len()));
    assert_eq!(rec.strict.iter().sum::<usize>(), hyp.len() - units.len());
    let ayah = score("A1", &Clip { kind: Kind::Ayah, ..c }, 30.0, &hyp, Inv::Units);
    assert_eq!(ayah.head(), ayah.strict);
}
