use anyhow::Result;
use half::f16;
use serde::{Deserialize, Serialize};
use std::io::Write;
use std::path::{Path, PathBuf};

use crate::fbank::N_MELS;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Utt {
    pub reciter: String,
    pub surah: u16,
    pub ayah_from: u16,
    pub ayah_to: u16,
    /// Offset of the first frame, in frames.
    pub offset: u64,
    pub frames: u32,
    pub units: Vec<u8>,
}

/// Append-only shard: `<stem>.f16` (frames × 80 half floats) and `<stem>.json` (utterance index).
pub struct ShardWriter {
    feats: std::io::BufWriter<std::fs::File>,
    index: Vec<Utt>,
    frames: u64,
    stem: PathBuf,
}

impl ShardWriter {
    pub fn create(stem: &Path) -> Result<Self> {
        if let Some(d) = stem.parent() {
            std::fs::create_dir_all(d)?;
        }
        Ok(Self {
            feats: std::io::BufWriter::new(std::fs::File::create(stem.with_extension("f16"))?),
            index: vec![],
            frames: 0,
            stem: stem.to_path_buf(),
        })
    }

    pub fn push(&mut self, mut utt: Utt, feats: &[f32]) -> Result<()> {
        let n = feats.len() / N_MELS;
        let h: Vec<f16> = feats.iter().map(|&v| f16::from_f32(v)).collect();
        self.feats.write_all(bytemuck::cast_slice(&h))?;
        utt.offset = self.frames;
        utt.frames = n as u32;
        self.frames += n as u64;
        self.index.push(utt);
        Ok(())
    }

    pub fn finish(mut self) -> Result<usize> {
        self.feats.flush()?;
        serde_json::to_writer(std::fs::File::create(self.stem.with_extension("json"))?, &self.index)?;
        Ok(self.index.len())
    }
}

pub struct Shard {
    pub index: Vec<Utt>,
    map: memmap2::Mmap,
}

impl Shard {
    pub fn open(stem: &Path) -> Result<Self> {
        let index = serde_json::from_reader(std::io::BufReader::new(std::fs::File::open(stem.with_extension("json"))?))?;
        let file = std::fs::File::open(stem.with_extension("f16"))?;
        let map = unsafe { memmap2::Mmap::map(&file)? };
        Ok(Self { index, map })
    }

    /// Drops the shard's pages from the process's resident set; they are read from the file again on
    /// next use. Bounds the memory of a long run that reads many shards.
    pub fn release(&self) {
        // SAFETY: the map is read-only and file-backed, so a dropped page reads back the same bytes.
        let _ = unsafe { self.map.unchecked_advise(memmap2::UncheckedAdvice::DontNeed) };
    }

    pub fn feats(&self, u: &Utt) -> &[f16] {
        let all: &[f16] = bytemuck::cast_slice(&self.map);
        let s = u.offset as usize * N_MELS;
        &all[s..s + u.frames as usize * N_MELS]
    }
}
