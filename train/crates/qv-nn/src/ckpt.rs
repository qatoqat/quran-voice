//! The flat `.qvw` checkpoint: "QVW1", u32 version, u64 header length, a text header (one line
//! per tensor `t <name> f32 <dims|-> <offset> <len>`, one per meta value `m <key> <value>`), zero
//! padding to 64 bytes, the little-endian f32 data (each tensor 64-byte aligned, offsets relative
//! to the data start), and an FNV-1a-64 of the data. Read with plain reads, no mmap.

use crate::tensor::Tensor;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

const MAGIC: &[u8; 4] = b"QVW1";
const VERSION: u32 = 1;
const ALIGN: usize = 64;
const MAX_HEADER: u64 = 64 << 20;

#[derive(Clone, Debug, Default)]
pub struct Checkpoint {
    pub meta: Vec<(String, String)>,
    pub tensors: Vec<(String, Tensor)>,
}

fn bad(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

struct Fnv(u64);

impl Fnv {
    fn eat(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ b as u64).wrapping_mul(0x0100_0000_01b3);
        }
    }
}

const FNV0: u64 = 0xcbf2_9ce4_8422_2325;

impl Checkpoint {
    pub fn insert(&mut self, name: &str, t: Tensor) {
        assert!(!name.is_empty() && !name.contains(char::is_whitespace), "tensor name {name:?} must be one word");
        match self.tensors.iter_mut().find(|(n, _)| n == name) {
            Some(slot) => slot.1 = t,
            None => self.tensors.push((name.to_string(), t)),
        }
    }

    pub fn get(&self, name: &str) -> Option<&Tensor> {
        self.tensors.iter().find(|(n, _)| n == name).map(|(_, t)| t)
    }

    pub fn set_meta(&mut self, key: &str, value: impl ToString) {
        let value = value.to_string();
        assert!(!key.is_empty() && !key.contains(char::is_whitespace) && !value.contains('\n'), "bad meta {key:?} = {value:?}");
        match self.meta.iter_mut().find(|(k, _)| k == key) {
            Some(slot) => slot.1 = value,
            None => self.meta.push((key.to_string(), value)),
        }
    }

    pub fn meta(&self, key: &str) -> Option<&str> {
        self.meta.iter().find(|(k, _)| k == key).map(|(_, v)| v.as_str())
    }

    pub fn write(&self, w: impl Write) -> io::Result<()> {
        let mut w = BufWriter::new(w);
        let mut header = String::new();
        let mut off = 0;
        for (name, t) in &self.tensors {
            let dims: Vec<String> = t.shape().iter().map(|d| d.to_string()).collect();
            let dims = if dims.is_empty() { "-".to_string() } else { dims.join("x") };
            header += &format!("t {name} f32 {dims} {off} {}\n", t.len());
            off = (off + t.len() * 4).next_multiple_of(ALIGN);
        }
        for (k, v) in &self.meta {
            header += &format!("m {k} {v}\n");
        }
        w.write_all(MAGIC)?;
        w.write_all(&VERSION.to_le_bytes())?;
        w.write_all(&(header.len() as u64).to_le_bytes())?;
        w.write_all(header.as_bytes())?;
        w.write_all(&[0; ALIGN][..pad(16 + header.len())])?;
        let mut fnv = Fnv(FNV0);
        let mut bytes = Vec::new();
        for (_, t) in &self.tensors {
            bytes.clear();
            bytes.extend(t.iter().flat_map(|v| v.to_le_bytes()));
            bytes.resize(bytes.len().next_multiple_of(ALIGN), 0);
            fnv.eat(&bytes);
            w.write_all(&bytes)?;
        }
        w.write_all(&fnv.0.to_le_bytes())?;
        w.flush()
    }

    pub fn read(r: impl Read) -> io::Result<Checkpoint> {
        let mut r = BufReader::new(r);
        let mut fixed = [0u8; 16];
        r.read_exact(&mut fixed)?;
        if &fixed[..4] != MAGIC {
            return Err(bad("not a QVW1 checkpoint"));
        }
        let version = u32::from_le_bytes(fixed[4..8].try_into().unwrap());
        if version != VERSION {
            return Err(bad(format!("checkpoint version {version}, expected {VERSION}")));
        }
        let hlen = u64::from_le_bytes(fixed[8..16].try_into().unwrap());
        if hlen > MAX_HEADER {
            return Err(bad(format!("header of {hlen} bytes")));
        }
        let mut header = vec![0u8; hlen as usize + pad(16 + hlen as usize)];
        r.read_exact(&mut header)?;
        header.truncate(hlen as usize);
        let header = String::from_utf8(header).map_err(|_| bad("header is not UTF-8"))?;
        let mut ck = Checkpoint::default();
        let mut fnv = Fnv(FNV0);
        let mut pos = 0;
        let mut buf = Vec::new();
        for line in header.lines() {
            let mut f = line.splitn(3, ' ');
            match (f.next(), f.next(), f.next()) {
                (Some("m"), Some(k), v) => ck.meta.push((k.to_string(), v.unwrap_or("").to_string())),
                (Some("t"), Some(name), Some(rest)) => {
                    let (shape, off, len) = parse_tensor(rest).ok_or_else(|| bad(format!("bad tensor line {line:?}")))?;
                    if off != pos || shape.iter().try_fold(1usize, |a, &d| a.checked_mul(d)) != Some(len) {
                        return Err(bad(format!("tensor {name} is out of place or misshapen")));
                    }
                    let nbytes = len.checked_mul(4).and_then(|b| b.checked_next_multiple_of(ALIGN)).ok_or_else(|| bad(format!("tensor {name} is too large")))?;
                    // Grows only as data arrives, so a lying header ends in an error, not a huge allocation.
                    buf.clear();
                    (&mut r).take(nbytes as u64).read_to_end(&mut buf)?;
                    if buf.len() != nbytes {
                        return Err(bad(format!("tensor {name} is truncated")));
                    }
                    fnv.eat(&buf);
                    let vals: Vec<f32> = buf[..len * 4].as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)).collect();
                    ck.tensors.push((name.to_string(), Tensor::from_slice(&shape, &vals)));
                    pos += nbytes;
                }
                _ => return Err(bad(format!("bad header line {line:?}"))),
            }
        }
        let mut sum = [0u8; 8];
        r.read_exact(&mut sum)?;
        if u64::from_le_bytes(sum) != fnv.0 {
            return Err(bad("checksum mismatch"));
        }
        Ok(ck)
    }

    /// Writes beside `path` and renames over it, so a crash never leaves a torn checkpoint.
    pub fn save(&self, path: &Path) -> io::Result<()> {
        let tmp = path.with_extension("qvw.tmp");
        self.write(std::fs::File::create(&tmp)?)?;
        std::fs::rename(&tmp, path)
    }

    pub fn load(path: &Path) -> io::Result<Checkpoint> {
        Checkpoint::read(std::fs::File::open(path)?)
    }

    /// The f64 elementwise mean of checkpoints with the same tensor names and shapes; meta comes
    /// from the first, plus `averaged = <count>`.
    pub fn average(cks: &[Checkpoint]) -> io::Result<Checkpoint> {
        let first = cks.first().ok_or_else(|| bad("nothing to average"))?;
        let mut out = Checkpoint { meta: first.meta.clone(), tensors: Vec::new() };
        for (name, t) in &first.tensors {
            let mut acc = vec![0f64; t.len()];
            for ck in cks {
                let o = ck.get(name).filter(|o| o.shape() == t.shape()).ok_or_else(|| bad(format!("{name} is missing or misshapen")))?;
                acc.iter_mut().zip(o.iter()).for_each(|(a, &v)| *a += v as f64);
            }
            let vals: Vec<f32> = acc.iter().map(|&a| (a / cks.len() as f64) as f32).collect();
            out.tensors.push((name.clone(), Tensor::from_slice(t.shape(), &vals)));
        }
        if cks.iter().any(|c| c.tensors.len() != first.tensors.len()) {
            return Err(bad("checkpoints hold different tensor sets"));
        }
        out.set_meta("averaged", cks.len());
        Ok(out)
    }
}

fn pad(n: usize) -> usize {
    n.next_multiple_of(ALIGN) - n
}

fn parse_tensor(rest: &str) -> Option<(Vec<usize>, usize, usize)> {
    let mut f = rest.split(' ');
    let (dtype, dims, off, len) = (f.next()?, f.next()?, f.next()?, f.next()?);
    if dtype != "f32" || f.next().is_some() {
        return None;
    }
    let shape = if dims == "-" { Vec::new() } else { dims.split('x').map(|d| d.parse().ok()).collect::<Option<_>>()? };
    Some((shape, off.parse().ok()?, len.parse().ok()?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    fn sample(seed: u64) -> Checkpoint {
        let mut rng = Rng::new(seed);
        let mut ck = Checkpoint::default();
        ck.insert("enc.w", Tensor::randn(&[3, 5], 1.0, &mut rng));
        ck.insert("enc.b", Tensor::randn(&[17], 1.0, &mut rng));
        ck.insert("scale", Tensor::from_slice(&[], &[2.5]));
        ck.insert("empty", Tensor::zeros(&[0, 4]));
        ck.set_meta("step", 1200);
        ck.set_meta("note", "warm start from g-b avg");
        ck
    }

    #[test]
    fn round_trips_bit_exact() {
        let ck = sample(1);
        let mut bytes = Vec::new();
        ck.write(&mut bytes).unwrap();
        assert_eq!(&bytes[..4], MAGIC);
        let back = Checkpoint::read(&bytes[..]).unwrap();
        assert_eq!(back.meta, ck.meta);
        for ((n0, t0), (n1, t1)) in ck.tensors.iter().zip(&back.tensors) {
            assert_eq!((n0, t0.shape()), (n1, t1.shape()));
            assert!(t0.iter().zip(t1.iter()).all(|(a, b)| a.to_bits() == b.to_bits()));
        }
        let n = bytes.len();
        bytes[n - 20] ^= 1;
        assert!(Checkpoint::read(&bytes[..]).unwrap_err().to_string().contains("checksum"));
        assert!(Checkpoint::read(&bytes[..n - 3]).is_err());
    }

    #[test]
    fn saves_loads_and_averages() {
        let dir = std::env::temp_dir().join(format!("qv-nn-ckpt-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (a, b) = (sample(1), sample(2));
        a.save(&dir.join("a.qvw")).unwrap();
        b.save(&dir.join("b.qvw")).unwrap();
        let loaded = [Checkpoint::load(&dir.join("a.qvw")).unwrap(), Checkpoint::load(&dir.join("b.qvw")).unwrap()];
        std::fs::remove_dir_all(&dir).unwrap();
        let avg = Checkpoint::average(&loaded).unwrap();
        let (x, y, m) = (a.get("enc.b").unwrap(), b.get("enc.b").unwrap(), avg.get("enc.b").unwrap());
        assert!(m.iter().zip(x.iter().zip(y.iter())).all(|(&m, (&x, &y))| m == ((x as f64 + y as f64) / 2.0) as f32));
        assert_eq!((avg.meta("averaged"), avg.meta("step")), (Some("2"), Some("1200")));
        let mut c = sample(3);
        c.insert("enc.b", Tensor::zeros(&[16]));
        assert!(Checkpoint::average(&[a, c]).is_err());
    }
}
