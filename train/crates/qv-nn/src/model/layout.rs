//! Where every parameter lives in the flat arena, under Burn's module paths (`pre.0.ff1.w1.weight`)
//! and in Burn's layouts, except `proj.weight`, whose input rows run f·channels + c to match the
//! channels-last frontend (Burn's run c·f_sub + f).

use super::Config;
use crate::params::ParamSet;
use crate::rng::Rng;
use std::ops::Range;

#[derive(Clone, Debug)]
pub struct Lin {
    pub w: Range<usize>,
    pub b: Range<usize>,
    pub k: usize,
    pub n: usize,
}

#[derive(Clone, Debug)]
pub struct Ln {
    pub g: Range<usize>,
    pub b: Range<usize>,
}

/// A conv's weight and bias (Conv2d [cout, cin, 3, 3], depthwise Conv1d [d, 1, k]).
#[derive(Clone, Debug)]
pub struct Conv {
    pub w: Range<usize>,
    pub b: Range<usize>,
}

#[derive(Clone, Debug)]
pub struct Ffn {
    pub norm: Ln,
    pub w1: Lin,
    pub w2: Lin,
}

#[derive(Clone, Debug)]
pub struct BlockP {
    pub ff1: Ffn,
    pub attn_norm: Ln,
    pub qkv: Lin,
    pub out: Lin,
    pub conv_norm: Ln,
    pub pw1: Lin,
    pub dw: Conv,
    pub dw_norm: Ln,
    pub pw2: Lin,
    pub ff2: Ffn,
    pub final_norm: Ln,
}

#[derive(Clone, Debug)]
pub struct NetP {
    pub conv1: Conv,
    pub conv2: Conv,
    pub proj: Lin,
    pub in_norm: Ln,
    /// pre, inner, post.
    pub blocks: Vec<BlockP>,
    pub merge: Lin,
    pub head: Lin,
}

struct Add<'a>(&'a mut ParamSet);

impl Add<'_> {
    fn t(&mut self, name: &str, shape: &[usize]) -> Range<usize> {
        let i = self.0.add(name, shape, true);
        let s = &self.0.specs[i];
        s.offset..s.offset + s.len
    }

    fn lin(&mut self, name: &str, k: usize, n: usize) -> Lin {
        Lin { w: self.t(&format!("{name}.weight"), &[k, n]), b: self.t(&format!("{name}.bias"), &[n]), k, n }
    }

    fn ln(&mut self, name: &str, d: usize) -> Ln {
        Ln { g: self.t(&format!("{name}.gamma"), &[d]), b: self.t(&format!("{name}.beta"), &[d]) }
    }

    fn conv(&mut self, name: &str, w: &[usize]) -> Conv {
        Conv { w: self.t(&format!("{name}.weight"), w), b: self.t(&format!("{name}.bias"), &w[..1]) }
    }

    fn ffn(&mut self, name: &str, d: usize, ff: usize) -> Ffn {
        Ffn { norm: self.ln(&format!("{name}.norm"), d), w1: self.lin(&format!("{name}.w1"), d, ff), w2: self.lin(&format!("{name}.w2"), ff, d) }
    }

    fn block(&mut self, name: &str, c: &Config) -> BlockP {
        let (d, n) = (c.d, |s: &str| format!("{name}.{s}"));
        BlockP {
            ff1: self.ffn(&n("ff1"), d, c.ff),
            ff2: self.ffn(&n("ff2"), d, c.ff),
            attn_norm: self.ln(&n("attn_norm"), d),
            qkv: self.lin(&n("qkv"), d, 3 * d),
            out: self.lin(&n("out"), d, d),
            conv_norm: self.ln(&n("conv_norm"), d),
            pw1: self.lin(&n("pw1"), d, 2 * d),
            dw: self.conv(&n("dw"), &[d, 1, c.kernel]),
            dw_norm: self.ln(&n("dw_norm"), d),
            pw2: self.lin(&n("pw2"), d, d),
            final_norm: self.ln(&n("final_norm"), d),
        }
    }
}

/// The zeroed parameters of `c` and where each one is.
pub fn layout(c: &Config) -> (ParamSet, NetP) {
    assert!(c.n_outer >= 1 && c.n_inner >= 1 && c.d.is_multiple_of(c.heads), "unsupported shapes {c:?}");
    let mut ps = ParamSet::default();
    let mut a = Add(&mut ps);
    let ch = c.channels;
    let conv1 = a.conv("conv1", &[ch, 1, 3, 3]);
    let conv2 = a.conv("conv2", &[ch, ch, 3, 3]);
    let proj = a.lin("proj", ch * c.f_sub(), c.d);
    let in_norm = a.ln("in_norm", c.d);
    let mut blocks = Vec::new();
    for (part, n) in [("pre", c.n_outer), ("inner", c.n_inner), ("post", c.n_outer)] {
        blocks.extend((0..n).map(|i| a.block(&format!("{part}.{i}"), c)));
    }
    let merge = a.lin("merge", 2 * c.d, c.d);
    let head = a.lin("head", c.d, c.classes);
    (ps, NetP { conv1, conv2, proj, in_norm, blocks, merge, head })
}

/// Random weights for tests and from-scratch runs: N(0, 1/fan_in) weights, LayerNorm γ near 1,
/// small biases.
pub fn init_random(ps: &mut ParamSet, seed: u64) {
    let mut rng = Rng::new(seed);
    for i in 0..ps.specs.len() {
        let (name, shape) = (ps.specs[i].name.clone(), ps.specs[i].shape.clone());
        let fan_in = if shape.len() == 2 { shape[0] } else { shape[1..].iter().product::<usize>().max(1) };
        let (base, std) = if name.ends_with("gamma") {
            (1.0, 0.1)
        } else if name.ends_with("beta") || name.ends_with("bias") {
            (0.0, 0.1)
        } else {
            (0.0, 1.0 / (fan_in as f32).sqrt())
        };
        ps.get_mut(i).iter_mut().for_each(|v| *v = base + std * rng.normal());
    }
}
