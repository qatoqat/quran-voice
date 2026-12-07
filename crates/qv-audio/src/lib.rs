#[cfg(feature = "denoise")]
pub mod denoise;
pub mod fbank;
pub mod level;
pub mod resample;
pub mod store;

use anyhow::{Context, Result};
use std::io::Cursor;
use symphonia::core::codecs::audio::AudioDecoderOptions;
use symphonia::core::errors::Error;
use symphonia::core::formats::{FormatOptions, TrackType};
use symphonia::core::formats::probe::Hint;
use symphonia::core::io::{MediaSource, MediaSourceStream};
use symphonia::core::meta::MetadataOptions;

pub const SAMPLE_RATE: u32 = 16_000;

/// Decodes any supported container to mono f32 at its native rate.
pub fn decode(source: Box<dyn MediaSource>) -> Result<(Vec<f32>, u32)> {
    decode_with(source, false)
}

/// As `decode`, but a packet that fails to decode is an error instead of a silent gap.
pub fn decode_strict(source: Box<dyn MediaSource>) -> Result<(Vec<f32>, u32)> {
    decode_with(source, true)
}

fn decode_with(source: Box<dyn MediaSource>, strict: bool) -> Result<(Vec<f32>, u32)> {
    let mss = MediaSourceStream::new(source, Default::default());
    let mut format = symphonia::default::get_probe()
        .probe(&Hint::new(), mss, FormatOptions::default(), MetadataOptions::default())
        .context("probe")?;
    let track = format.default_track(TrackType::Audio).context("no audio track")?;
    let params = track.codec_params.as_ref().context("no codec params")?.audio().context("not audio")?.clone();
    let mut decoder = symphonia::default::get_codecs().make_audio_decoder(&params, &AudioDecoderOptions::default())?;
    let track_id = track.id;
    let mut mono = Vec::new();
    let mut interleaved: Vec<f32> = Vec::new();
    let mut rate = params.sample_rate.unwrap_or(0);
    while let Some(packet) = format.next_packet()? {
        if packet.track_id != track_id {
            continue;
        }
        match decoder.decode(&packet) {
            Ok(buf) => {
                let ch = buf.spec().channels().count().max(1);
                rate = buf.spec().rate();
                interleaved.resize(buf.samples_interleaved(), 0.0);
                buf.copy_to_slice_interleaved(&mut interleaved);
                mono.extend(interleaved.chunks(ch).map(|f| f.iter().sum::<f32>() / ch as f32));
            }
            Err(Error::DecodeError(e)) if strict => anyhow::bail!("a packet does not decode: {e}"),
            Err(Error::DecodeError(_)) => {}
            Err(e) => return Err(e.into()),
        }
    }
    #[cfg(feature = "denoise")]
    if let Some(method) = denoise::from_env() {
        mono = denoise::apply(&mono, rate, method);
    }
    Ok((mono, rate))
}

/// Decodes encoded bytes to mono 16 kHz.
pub fn decode_bytes_16k(bytes: Vec<u8>) -> Result<Vec<f32>> {
    let (x, sr) = decode(Box::new(Cursor::new(bytes)))?;
    Ok(resample::to_16k(&x, sr))
}

pub fn decode_file_16k(path: &std::path::Path) -> Result<Vec<f32>> {
    let (x, sr) = decode(Box::new(std::fs::File::open(path)?))?;
    Ok(resample::to_16k(&x, sr))
}
