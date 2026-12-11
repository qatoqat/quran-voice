//! Writes data/ref-clean.json from Tanzil's text and the open tajweed annotations (`qv_text::tanzil`), and prints the
//! words asked for: `cargo run -p qv-text --example clean_ref [s:a ...]`
use qv_text::{reference::Reference, units::to_string};
use std::path::Path;

fn main() -> anyhow::Result<()> {
    let d = Path::new("data/tanzil");
    let r = Reference::from_tanzil(&d.join("quran-uthmani-2017.txt"), &d.join("quran-uthmani-now.txt"), &d.join("tajweed.json"))?;
    r.save(Path::new("data/ref-clean.json"))?;
    println!("{} ayahs, {} words, {} units", r.verses.len(), r.words.len(), r.words.iter().map(|w| w.connected.len()).sum::<usize>());
    for k in std::env::args().skip(1) {
        let (s, a) = k.split_once(':').unwrap();
        let v = r.verse(s.parse()?, a.parse()?).unwrap();
        for w in r.verse_words(v) {
            println!("{k}:{} {} | {} | pause {} | start {} | madd {:?} hold {:?}", w.pos, w.text, to_string(&w.connected), to_string(&w.pause), to_string(&w.start), w.madd, w.hold);
        }
    }
    Ok(())
}
