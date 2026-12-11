//! A recording through a denoiser (as `QV_X_DENOISE` names it), written as 16-bit mono WAV at its own rate, with the
//! time it took: `cargo run --release -p qv-audio --features denoise --example denoise -- <method> <in> <out.wav>`.

use anyhow::{Context, Result, bail};
use std::io::Write;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let [_, name, input, output] = args.as_slice() else { bail!("usage: denoise <method> <in> <out.wav>") };
    let method = qv_audio::denoise::parse(name).context("method: rnn[:wet], ns:<level>[+hp], hp")?;
    // (Run without QV_X_DENOISE set: decoding would denoise first.)
    let (x, rate) = qv_audio::decode(Box::new(std::fs::File::open(input)?))?;
    let started = std::time::Instant::now();
    let y = qv_audio::denoise::apply(&x, rate, method);
    let (took, audio) = (started.elapsed().as_secs_f64(), x.len() as f64 / f64::from(rate));
    eprintln!("{name} {input}: {audio:.1} s in {took:.2} s ({:.2}% of real time), delay {:.0} ms", 100.0 * took / audio, method.delay() as f64 / 48.0);
    let mut out = std::io::BufWriter::new(std::fs::File::create(output)?);
    let bytes = u32::try_from(y.len() * 2)?;
    out.write_all(b"RIFF")?;
    out.write_all(&(36 + bytes).to_le_bytes())?;
    out.write_all(b"WAVEfmt ")?;
    for v in [16u32.to_le_bytes(), [1, 0, 1, 0], rate.to_le_bytes(), (rate * 2).to_le_bytes(), [2, 0, 16, 0]] {
        out.write_all(&v)?;
    }
    out.write_all(b"data")?;
    out.write_all(&bytes.to_le_bytes())?;
    for s in y {
        out.write_all(&((s.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes())?;
    }
    Ok(())
}
