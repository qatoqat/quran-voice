//! HTTP through the system's curl (std::process, no TLS crates): the reference from the public
//! quran.com API (`qv ref --from-api`) and per-ayah MP3s from everyayah.com.
use anyhow::{Context, Result, bail};
use std::process::Command;

/// The body of a GET over IPv4 (as the ureq agents were), or an error on a failed or non-2xx reply.
pub fn get(url: &str, timeout_s: u32) -> Result<Vec<u8>> {
    let out = Command::new("curl").args(["-4", "-sSfL", "--max-time", &timeout_s.to_string(), url]).output().context("running curl")?;
    if !out.status.success() {
        bail!("{url}: curl {}: {}", out.status, String::from_utf8_lossy(&out.stderr).trim());
    }
    Ok(out.stdout)
}

