//! The modelled instruction set and its opcode parser.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ty {
    Pred,
    B16,
    B32,
    U32,
    S32,
    B64,
    U64,
    S64,
    F16,
    F32,
    F64,
}

impl Ty {
    pub fn parse(s: &str) -> Option<Ty> {
        Some(match s {
            "pred" => Ty::Pred,
            "b16" | "u16" => Ty::B16,
            "b32" => Ty::B32,
            "u32" => Ty::U32,
            "s32" => Ty::S32,
            "b64" => Ty::B64,
            "u64" => Ty::U64,
            "s64" => Ty::S64,
            "f16" => Ty::F16,
            "f32" => Ty::F32,
            "f64" => Ty::F64,
            _ => return None,
        })
    }

    pub fn bytes(self) -> usize {
        match self {
            Ty::Pred => 1,
            Ty::B16 | Ty::F16 => 2,
            Ty::B32 | Ty::U32 | Ty::S32 | Ty::F32 => 4,
            _ => 8,
        }
    }

    pub fn mask(self, v: u64) -> u64 {
        match self.bytes() {
            1 => v & 1,
            2 => v & 0xFFFF,
            4 => v & 0xFFFF_FFFF,
            _ => v,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Space {
    Param,
    Global,
    Shared,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ar {
    Add,
    Sub,
    MulLo,
    MulWide,
    Mad,
    Min,
    And,
    Or,
    Xor,
    Shl,
    Shr,
    Fma,
    Div,
    Rem,
    Max,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Un {
    Neg,
    Abs,
    Sqrt,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cmp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    /// Either operand NaN (`setp.nan`).
    Nan,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    Ld(Space, Ty, u8),
    St(Space, Ty, u8),
    Mov(Ty),
    Cvta,
    Cvt(Ty, Ty),
    Ar(Ar, Ty),
    Un(Un, Ty),
    Setp(Cmp, Ty),
    Not,
    Selp,
    Bra,
    Bar,
    Ret,
    Ldmatrix(u8, bool),
    Mma,
    /// `red.global.max.u32`: the CTAs run one after another, so it is a plain read-max-write.
    RedMax,
    /// `shfl.sync.{up,down,bfly,idx}.b32` with a full member mask.
    Shfl(Shfl),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shfl {
    Up,
    Down,
    Bfly,
    Idx,
}

pub fn parse_op(mn: &str) -> Option<Op> {
    let t: Vec<&str> = mn.split('.').collect();
    let last = Ty::parse(t.last()?);
    let ar = |a| last.map(|ty| Op::Ar(a, ty));
    match (t[0], &t[1..]) {
        ("ld" | "st", rest) => {
            let space = match rest[0] {
                "param" => Space::Param,
                "global" => Space::Global,
                "shared" => Space::Shared,
                _ => return None,
            };
            let v = match rest.get(1) {
                Some(&"v2") => 2,
                Some(&"v4") => 4,
                _ => 1,
            };
            let ty = last?;
            Some(if t[0] == "ld" { Op::Ld(space, ty, v) } else { Op::St(space, ty, v) })
        }
        ("mov", [_]) => last.map(Op::Mov),
        ("cvta", ["to", "global", "u64"]) => Some(Op::Cvta),
        ("cvt", [d, s]) | ("cvt", ["rn", d, s]) => Some(Op::Cvt(Ty::parse(d)?, Ty::parse(s)?)),
        ("add" | "sub", [_] | ["rn", _]) => ar(if t[0] == "add" { Ar::Add } else { Ar::Sub }),
        ("mul", ["lo", _]) => ar(Ar::MulLo),
        ("mul", ["rn", _]) => ar(Ar::MulLo),
        ("mul", ["wide", "u32"]) => Some(Op::Ar(Ar::MulWide, Ty::U32)),
        ("mad", ["lo", _]) => ar(Ar::Mad),
        ("fma", ["rn", _]) => ar(Ar::Fma),
        ("min", [_]) => ar(Ar::Min),
        ("max", [_]) => ar(Ar::Max),
        ("div", ["rn", _]) => ar(Ar::Div),
        ("div", [t]) if !t.starts_with('f') => ar(Ar::Div),
        ("rem", [_]) => ar(Ar::Rem),
        ("neg", [_]) => last.map(|ty| Op::Un(Un::Neg, ty)),
        ("abs", [_]) => last.map(|ty| Op::Un(Un::Abs, ty)),
        ("sqrt", ["rn", _]) => last.map(|ty| Op::Un(Un::Sqrt, ty)),
        ("and", [_]) => ar(Ar::And),
        ("or", [_]) => ar(Ar::Or),
        ("xor", [_]) => ar(Ar::Xor),
        ("shl", [_]) => ar(Ar::Shl),
        ("shr", [_]) => ar(Ar::Shr),
        ("not", ["pred"]) => Some(Op::Not),
        ("selp", [_]) => Some(Op::Selp),
        ("setp", [c, _]) => {
            let c = match *c {
                "eq" => Cmp::Eq,
                "ne" => Cmp::Ne,
                "lt" => Cmp::Lt,
                "le" => Cmp::Le,
                "gt" => Cmp::Gt,
                "ge" => Cmp::Ge,
                "nan" => Cmp::Nan,
                _ => return None,
            };
            last.map(|ty| Op::Setp(c, ty))
        }
        ("bra", [] | ["uni"]) => Some(Op::Bra),
        ("bar", ["sync"]) => Some(Op::Bar),
        ("ret", []) => Some(Op::Ret),
        ("ldmatrix", ["sync", "aligned", "m8n8", x, rest @ ..]) => {
            let n = x.strip_prefix('x')?.parse().ok()?;
            match rest {
                ["shared", "b16"] => Some(Op::Ldmatrix(n, false)),
                ["trans", "shared", "b16"] => Some(Op::Ldmatrix(n, true)),
                _ => None,
            }
        }
        ("red", ["global", "max", "u32"]) => Some(Op::RedMax),
        ("shfl", ["sync", m, "b32"]) => Some(Op::Shfl(match *m {
            "up" => Shfl::Up,
            "down" => Shfl::Down,
            "bfly" => Shfl::Bfly,
            "idx" => Shfl::Idx,
            _ => return None,
        })),
        ("mma", ["sync", "aligned", "m16n8k8", "row", "col", "f32", "f16", "f16", "f32"]) => Some(Op::Mma),
        _ => None,
    }
}
