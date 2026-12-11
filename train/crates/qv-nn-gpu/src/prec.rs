//! Which path each of the model's GEMMs takes, and which operands the tensor-core path scales.
//! A GEMM is named by its weight (`pre.0.ff1.w1`, `proj`, `conv2`, `head`) and its role; an island
//! pattern `p` or `p:role` keeps the GEMMs it matches in f32 (SIMT). `p` matches a name equal to
//! it, ending in `.p` or starting with `p.`: `w2` is every FFN's second linear, `pre.0` one block.

use crate::gemm::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    /// y = x·W.
    Fwd,
    /// dX = dY·Wᵀ.
    Dx,
    /// dW = Xᵀ·dY.
    Dw,
}

impl Role {
    pub fn name(self) -> &'static str {
        match self {
            Role::Fwd => "fwd",
            Role::Dx => "dx",
            Role::Dw => "dw",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Prec {
    /// The path of every GEMM no island matches.
    pub path: Path,
    pub islands: Vec<String>,
    /// Per-tensor power-of-two scales on forward operands (activations and weights).
    pub scale_fwd: bool,
    /// Per-tensor power-of-two scales on backward operands that are gradients (dY).
    pub scale_bwd: bool,
    /// Forward GEMMs on split fp16 (hi + lo, three MMAs) rather than plain fp16.
    pub split_fwd: bool,
}

/// Kept in f32 on the tensor-core path by default: the 36-class head, and conv1 (k = 9, the most
/// sensitive GEMM under plain fp16 in docs/latency/gpu-kaggle-3.md, and too small for MMAs to pay).
pub const ISLANDS: &[&str] = &["head", "conv1"];

impl Prec {
    /// Everything in f32: qv-nn's arithmetic.
    pub fn simt() -> Prec {
        Prec { path: Path::Simt, islands: vec![], scale_fwd: false, scale_bwd: false, split_fwd: false }
    }

    /// The tensor-core path as first run on Kaggle: only the head in f32, no operand scales.
    pub fn tc_plain() -> Prec {
        Prec { path: Path::Tc, islands: vec!["head".into()], scale_fwd: false, scale_bwd: false, split_fwd: false }
    }

    /// The default tensor-core policy (docs/latency/gpu-kaggle-3.md): the taps put plain fp16's
    /// forward error in every GEMM alike, so forward GEMMs run split fp16; backward GEMMs plain fp16
    /// with per-tensor scales on dY. Forward operands are in range: scaling them changed nothing.
    pub fn tc() -> Prec {
        Prec { path: Path::Tc, islands: ISLANDS.iter().map(|s| s.to_string()).collect(), scale_fwd: false, scale_bwd: true, split_fwd: true }
    }

    pub fn of(path: Path) -> Prec {
        if path == Path::Simt { Prec::simt() } else { Prec::tc() }
    }

    pub fn with(mut self, islands: &[&str]) -> Prec {
        self.islands.extend(islands.iter().map(|s| s.to_string()));
        self
    }

    /// The path of GEMM `name` in `role`.
    pub fn path(&self, name: &str, role: Role) -> Path {
        if self.path == Path::Simt || self.islands.iter().any(|p| matches(p, name, role)) {
            Path::Simt
        } else if role == Role::Fwd && self.split_fwd {
            Path::Tc3
        } else {
            Path::Tc
        }
    }
}

fn matches(pat: &str, name: &str, role: Role) -> bool {
    let (p, r) = pat.split_once(':').unwrap_or((pat, ""));
    let role_ok = r.is_empty() || r.split('|').any(|x| x == role.name());
    let name_ok = p == "*" || name == p || name.ends_with(&format!(".{p}")) || name.starts_with(&format!("{p}."));
    role_ok && name_ok
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn islands_match_by_component_and_role() {
        let p = Prec::tc_plain().with(&["w2", "pre.0", "qkv:dx|dw"]);
        assert_eq!(p.path("head", Role::Fwd), Path::Simt);
        assert_eq!(p.path("post.3.ff1.w2", Role::Dw), Path::Simt);
        assert_eq!(p.path("post.3.ff1.w1", Role::Fwd), Path::Tc);
        assert_eq!(p.path("pre.0.pw1", Role::Fwd), Path::Simt);
        assert_eq!(p.path("pre.1.pw1", Role::Fwd), Path::Tc);
        assert_eq!(p.path("inner.2.qkv", Role::Fwd), Path::Tc);
        assert_eq!(p.path("inner.2.qkv", Role::Dx), Path::Simt);
        assert_eq!(p.path("proj", Role::Fwd), Path::Tc);
        assert_eq!(Prec::simt().path("proj", Role::Fwd), Path::Simt);
        assert_eq!(Prec::tc_plain().with(&["*:dw"]).path("proj", Role::Dw), Path::Simt);
        let s = Prec { split_fwd: true, ..Prec::tc_plain() };
        assert_eq!((s.path("pre.0.qkv", Role::Fwd), s.path("pre.0.qkv", Role::Dx), s.path("head", Role::Fwd)), (Path::Tc3, Path::Tc, Path::Simt));
    }
}
