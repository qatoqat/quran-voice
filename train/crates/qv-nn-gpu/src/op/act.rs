//! Elementwise launchers: activations, residuals, dropout, GLU and column blocks.

use super::{Ops, f, stride, u};
use crate::dev::T;
use crate::error::Result;
use crate::kern::math::drop_key;
use qv_nn::model::Drop;

impl Ops<'_> {
    pub fn gelu(&self, x: T, y: T) -> Result<()> {
        self.ew("act_gelu", x.len, &[x, y], &[])
    }

    /// dx += dy·(Φ(x) + x·φ(x)).
    pub fn gelu_bwd(&self, x: T, dy: T, dx: T) -> Result<()> {
        let c = (1.0 / (2.0 * std::f64::consts::PI).sqrt()) as f32;
        self.ew("act_gelu_bwd", x.len, &[x, dy, dx], &[c])
    }

    pub fn silu(&self, x: T, y: T) -> Result<()> {
        self.ew("act_silu", x.len, &[x, y], &[])
    }

    pub fn silu_bwd(&self, x: T, dy: T, dx: T) -> Result<()> {
        self.ew("act_silu_bwd", x.len, &[x, dy, dx], &[])
    }

    /// `out = x + y·k`.
    pub fn residual(&self, x: T, y: T, k: f64, out: T) -> Result<()> {
        self.ew("act_residual", x.len, &[x, y, out], &[k as f32])
    }

    /// qv-nn's `Drop::apply` in place over rows×width, rows counted from 0.
    pub fn dropout(&self, drop: Drop, site: u64, width: usize, x: T) -> Result<()> {
        if drop.p <= 0.0 || x.len == 0 {
            return Ok(());
        }
        let threshold = (drop.p * 65536.0).round() as u32;
        let scale = (1.0 / (1.0 - drop.p)) as f32;
        let args = [u(x.len), x.arg(), u(width), crate::ptx::args::Arg::U64(drop_key(drop.seed, site)), u(threshold as usize), f(scale)];
        self.launch("act_dropout", stride(x.len), &args)
    }

    /// dx = 0 + dy·SiLU'(x) (into a fresh buffer, as `silu_bwd` into zeros).
    pub fn silu_bwd0(&self, x: T, dy: T, dx: T) -> Result<()> {
        self.ew("act_silu_bwd0", x.len, &[x, dy, dx], &[])
    }

    /// A dropout-fused chain (`kern::fused`) over rows×width, or `plain` when dropout is off.
    #[allow(clippy::too_many_arguments)]
    fn fused(&self, name: &str, drop: Drop, site: u64, width: usize, ptrs: &[T], sc: &[f32], plain: impl FnOnce() -> Result<()>) -> Result<()> {
        let n = ptrs[0].len;
        if drop.p <= 0.0 || n == 0 {
            return plain();
        }
        for p in ptrs {
            assert!(p.len >= n, "{name}: operand of {} < {n}", p.len);
        }
        let mut args = vec![u(n)];
        args.extend(ptrs.iter().map(|p| p.arg()));
        let threshold = (drop.p * 65536.0).round() as u32;
        args.extend([u(width), crate::ptx::args::Arg::U64(drop_key(drop.seed, site)), u(threshold as usize), f((1.0 / (1.0 - drop.p)) as f32)]);
        args.extend(sc.iter().map(|&x| f(x)));
        self.launch(name, stride(n), &args)
    }

    /// s = dropout(SiLU(h)).
    pub fn silu_drop(&self, drop: Drop, site: u64, width: usize, h: T, s: T) -> Result<()> {
        self.fused("fz_silu_drop", drop, site, width, &[h, s], &[], || self.silu(h, s))
    }

    /// out = x + dropout(y)·k.
    #[allow(clippy::too_many_arguments)]
    pub fn drop_residual(&self, drop: Drop, site: u64, width: usize, x: T, y: T, k: f64, out: T) -> Result<()> {
        self.fused("fz_drop_residual", drop, site, width, &[x, y, out], &[k as f32], || self.residual(x, y, k, out))
    }

    /// t = dropout(x·k).
    pub fn scale_drop(&self, drop: Drop, site: u64, width: usize, x: T, k: f32, t: T) -> Result<()> {
        self.fused("fz_scale_drop", drop, site, width, &[x, t], &[k], || self.scale(x, k, t))
    }

    /// dh = 0 + dropout(ds)·SiLU'(h).
    pub fn drop_silu_bwd(&self, drop: Drop, site: u64, width: usize, h: T, ds: T, dh: T) -> Result<()> {
        self.fused("fz_drop_silu_bwd", drop, site, width, &[h, ds, dh], &[], || self.silu_bwd0(h, ds, dh))
    }

    /// x rows×2c → y rows×c = a ⊙ σ(b).
    pub fn glu(&self, x: T, c: usize, y: T) -> Result<()> {
        self.launch("act_glu", stride(y.len), &[u(y.len), x.arg(), y.arg(), u(c)])
    }

    pub fn glu_bwd(&self, x: T, c: usize, dy: T, dx: T) -> Result<()> {
        self.glu_bwd_to(x, c, dy, dx, true)
    }

    /// `glu_bwd` with dx added into (`acc`) or written as into zeros.
    pub fn glu_bwd_to(&self, x: T, c: usize, dy: T, dx: T, acc: bool) -> Result<()> {
        self.launch("act_glu_bwd", stride(dy.len), &[u(dy.len), x.arg(), dy.arg(), dx.arg(), u(c), u(acc as usize)])
    }

    /// dst[r, od..od+w] (+)= src[r, os..os+w] for `rows` rows.
    #[allow(clippy::too_many_arguments)]
    pub fn cols(&self, acc: bool, rows: usize, w: usize, dst: T, ldd: usize, od: usize, src: T, lds: usize, os: usize) -> Result<()> {
        let n = rows * w;
        if n == 0 {
            return Ok(());
        }
        let name = if acc { "act_cols_add" } else { "act_cols_copy" };
        self.launch(name, stride(n), &[u(n), dst.arg(), src.arg(), u(w), u(ldd), u(lds), u(od), u(os)])
    }
}
