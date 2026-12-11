//! Parses the PTX subset our builder emits into executable instructions. Anything outside the
//! subset is an error, so a kernel the interpreter accepts uses only modelled instructions.

use super::ins::{Op, Ty, parse_op};
use crate::error::{Error, Result};
use std::collections::HashMap;

/// Base address of the shared window; global allocations start at 2^32.
pub const SHARED_BASE: u64 = 0x1_0000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Special {
    Tid,
    Ntid,
    Laneid,
    Ctaid(u8),
    Nctaid(u8),
}

#[derive(Clone, Debug, PartialEq)]
pub enum Opd {
    Reg(u32),
    Imm(u64),
    Sp(Special),
    Vec(Vec<u32>),
    /// Register (or, with `None`, absolute) base plus byte offset.
    Addr(Option<u32>, i64),
    Label(String),
}

#[derive(Clone, Debug)]
pub struct Ins {
    pub guard: Option<(u32, bool)>,
    pub op: Op,
    pub ops: Vec<Opd>,
    pub line: usize,
}

#[derive(Clone, Debug, Default)]
pub struct Code {
    pub params: Vec<(Ty, usize)>,
    pub param_bytes: usize,
    pub nregs: usize,
    pub ins: Vec<Ins>,
    pub shared: usize,
    pub maxntid: u32,
}

pub fn err<T>(line: usize, msg: impl std::fmt::Display) -> Result<T> {
    Err(Error::Sim(format!("line {}: {msg}", line + 1)))
}

fn imm(s: &str) -> Option<u64> {
    if let Some(h) = s.strip_prefix("0f").or_else(|| s.strip_prefix("0d")) {
        return u64::from_str_radix(h, 16).ok();
    }
    if let Some(h) = s.strip_prefix("0x") {
        return u64::from_str_radix(h, 16).ok();
    }
    s.parse::<i64>().ok().map(|v| v as u64)
}

fn special(s: &str) -> Option<Special> {
    let dim = |c: &str| match c {
        "x" => Some(0),
        "y" => Some(1),
        "z" => Some(2),
        _ => None,
    };
    match s {
        "%tid.x" => Some(Special::Tid),
        "%ntid.x" => Some(Special::Ntid),
        "%laneid" => Some(Special::Laneid),
        _ => {
            let (n, d) = s.split_once('.')?;
            match n {
                "%ctaid" => dim(d).map(Special::Ctaid),
                "%nctaid" => dim(d).map(Special::Nctaid),
                _ => None,
            }
        }
    }
}

/// Splits on commas outside braces and brackets.
fn split_ops(s: &str) -> Vec<&str> {
    let (mut out, mut depth, mut start) = (vec![], 0, 0);
    for (i, c) in s.char_indices() {
        match c {
            '{' | '[' => depth += 1,
            '}' | ']' => depth -= 1,
            ',' if depth == 0 => {
                out.push(s[start..i].trim());
                start = i + 1;
            }
            _ => {}
        }
    }
    if !s[start..].trim().is_empty() {
        out.push(s[start..].trim());
    }
    out
}

struct Names<'a> {
    regs: HashMap<String, u32>,
    params: HashMap<String, usize>,
    shared: &'a HashMap<String, usize>,
}

impl Names<'_> {
    fn reg(&self, s: &str, line: usize) -> Result<u32> {
        self.regs.get(s).copied().map_or_else(|| err(line, format!("undeclared register {s}")), Ok)
    }

    fn opd(&self, s: &str, line: usize) -> Result<Opd> {
        if let Some(v) = s.strip_prefix('{').and_then(|v| v.strip_suffix('}')) {
            return split_ops(v).iter().map(|r| self.reg(r, line)).collect::<Result<_>>().map(Opd::Vec);
        }
        if let Some(a) = s.strip_prefix('[').and_then(|v| v.strip_suffix(']')) {
            let (base, off) = match a.split_once('+') {
                Some((b, o)) => (b.trim(), imm(o.trim()).map_or_else(|| err(line, format!("bad offset in {s}")), Ok)? as i64),
                None => (a.trim(), 0),
            };
            if base.starts_with('%') {
                return Ok(Opd::Addr(Some(self.reg(base, line)?), off));
            }
            if let Some(&p) = self.params.get(base) {
                return Ok(Opd::Addr(None, p as i64 + off));
            }
            if let Some(&o) = self.shared.get(base) {
                return Ok(Opd::Addr(None, (SHARED_BASE + o as u64) as i64 + off));
            }
            return err(line, format!("unknown address base {base}"));
        }
        if let Some(sp) = special(s) {
            return Ok(Opd::Sp(sp));
        }
        if s.starts_with('%') {
            return self.reg(s, line).map(Opd::Reg);
        }
        if s.starts_with('$') {
            return Ok(Opd::Label(s.into()));
        }
        if let Some(&o) = self.shared.get(s) {
            return Ok(Opd::Imm(SHARED_BASE + o as u64));
        }
        imm(s).map_or_else(|| err(line, format!("bad operand {s}")), |v| Ok(Opd::Imm(v)))
    }
}

pub fn module(text: &str) -> Result<HashMap<String, Code>> {
    let mut shared = HashMap::new();
    let mut kernels = HashMap::new();
    let lines: Vec<&str> = text.lines().collect();
    let mut i = 0;
    while i < lines.len() {
        let l = lines[i].trim();
        if let Some(rest) = l.strip_prefix(".shared .align 16 .b8 ") {
            let (name, size) = rest.trim_end_matches("];").split_once('[').map_or_else(|| err(i, "bad .shared"), Ok)?;
            let size: usize = size.parse().map_err(|_| Error::Sim(format!("line {}: bad size", i + 1)))?;
            shared.insert(name.to_string(), size);
        } else if let Some(name) = l.strip_prefix(".visible .entry ").and_then(|n| n.strip_suffix('(')) {
            let (code, next) = kernel(&lines, i + 1, name, &shared)?;
            kernels.insert(name.to_string(), code);
            i = next;
            continue;
        } else if !(l.is_empty() || l.starts_with("//") || l.starts_with(".version") || l.starts_with(".target") || l.starts_with(".address_size")) {
            return err(i, format!("unexpected {l}"));
        }
        i += 1;
    }
    Ok(kernels)
}

fn kernel(lines: &[&str], mut i: usize, name: &str, shared: &HashMap<String, usize>) -> Result<(Code, usize)> {
    let mut code = Code::default();
    let mut names = Names { regs: HashMap::new(), params: HashMap::new(), shared: &HashMap::new() };
    let mut own = HashMap::new();
    while lines[i].trim() != ")" {
        let p = lines[i].trim().trim_end_matches(',');
        let (ty, pname) = p.strip_prefix(".param .").and_then(|r| r.split_once(' ')).map_or_else(|| err(i, "bad .param"), Ok)?;
        let ty = Ty::parse(ty).map_or_else(|| err(i, "bad param type"), Ok)?;
        code.param_bytes = code.param_bytes.next_multiple_of(ty.bytes());
        names.params.insert(pname.to_string(), code.param_bytes);
        code.params.push((ty, code.param_bytes));
        code.param_bytes += ty.bytes();
        i += 1;
    }
    let maxntid = lines[i + 1].trim().strip_prefix(".maxntid ").and_then(|r| r.split(',').next()).and_then(|v| v.trim().parse().ok());
    code.maxntid = maxntid.map_or_else(|| err(i + 1, "missing .maxntid"), Ok)?;
    if lines[i + 2].trim() != "{" {
        return err(i + 2, "expected {");
    }
    let sym = format!("{name}_smem");
    if let Some(&size) = shared.get(&sym) {
        own.insert(sym, 0usize);
        code.shared = size;
    }
    names.shared = &own;
    let mut labels = HashMap::new();
    i += 3;
    loop {
        let l = lines.get(i).map_or_else(|| err(i, "unterminated kernel"), |l| Ok(l.trim()))?;
        i += 1;
        if l == "}" {
            break;
        }
        if let Some(lab) = l.strip_suffix(':') {
            labels.insert(lab.to_string(), code.ins.len());
            continue;
        }
        let l = l.strip_suffix(';').map_or_else(|| err(i - 1, "missing ;"), Ok)?;
        if let Some(decl) = l.strip_prefix(".reg ") {
            let (_, r) = decl.split_once(' ').map_or_else(|| err(i - 1, "bad .reg"), Ok)?;
            let (prefix, n) = r.trim_end_matches('>').split_once('<').map_or_else(|| err(i - 1, "bad .reg"), Ok)?;
            for k in 0..n.parse::<usize>().unwrap_or(0) {
                names.regs.insert(format!("{prefix}{k}"), code.nregs as u32);
                code.nregs += 1;
            }
            continue;
        }
        let (guard, l) = match l.strip_prefix('@') {
            Some(g) => {
                let (p, rest) = g.split_once(' ').map_or_else(|| err(i - 1, "bad guard"), Ok)?;
                let (neg, p) = p.strip_prefix('!').map_or((false, p), |p| (true, p));
                (Some((names.reg(p, i - 1)?, neg)), rest.trim())
            }
            None => (None, l),
        };
        let (mn, rest) = l.split_once(' ').unwrap_or((l, ""));
        let op = parse_op(mn).map_or_else(|| err(i - 1, format!("unsupported instruction {mn}")), Ok)?;
        let ops = split_ops(rest).iter().map(|o| names.opd(o, i - 1)).collect::<Result<_>>()?;
        code.ins.push(Ins { guard, op, ops, line: i - 1 });
    }
    for ins in &mut code.ins {
        for o in &mut ins.ops {
            if let Opd::Label(l) = o {
                *o = Opd::Imm(*labels.get(l.as_str()).map_or_else(|| err(ins.line, format!("no label {l}")), Ok)? as u64);
            }
        }
    }
    Ok((code, i))
}
