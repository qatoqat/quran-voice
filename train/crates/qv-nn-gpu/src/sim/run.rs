//! One CTA at a time: every thread runs on its own until it reaches `bar.sync`, a warp-collective
//! instruction or `ret`. A barrier releases when every thread is waiting at it; a collective runs
//! when all 32 lanes of its warp wait at the same one. Anything else is reported as divergence.

use super::alu::{arith, compare, convert, unary};
use super::ins::{Op, Space};
use super::mem::{Mem, aligned, get, put};
use super::parse::{Code, Ins, Opd, SHARED_BASE, Special, err};
use super::warp;
use crate::error::Result;

/// Instructions per CTA before the interpreter assumes a runaway loop.
const BUDGET: u64 = 200_000_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum St {
    Run,
    Bar,
    Coll,
    Done,
}

pub struct Thread {
    pub regs: Vec<u64>,
    pub pc: usize,
    pub st: St,
}

pub struct Cx<'a> {
    pub code: &'a Code,
    pub params: &'a [u8],
    pub ctaid: [u32; 3],
    pub nctaid: [u32; 3],
    pub ntid: u32,
    pub shared: Vec<u8>,
    pub mem: &'a mut Mem,
    pub steps: u64,
}

impl Thread {
    pub fn val(&self, o: &Opd, cx: &Cx, tid: u32) -> u64 {
        match o {
            Opd::Reg(r) => self.regs[*r as usize],
            Opd::Imm(v) => *v,
            Opd::Sp(s) => match s {
                Special::Tid => tid as u64,
                Special::Ntid => cx.ntid as u64,
                Special::Laneid => (tid % 32) as u64,
                Special::Ctaid(d) => cx.ctaid[*d as usize] as u64,
                Special::Nctaid(d) => cx.nctaid[*d as usize] as u64,
            },
            Opd::Addr(Some(r), off) => self.regs[*r as usize].wrapping_add(*off as u64),
            Opd::Addr(None, off) => *off as u64,
            Opd::Vec(_) | Opd::Label(_) => u64::MAX,
        }
    }

    fn set(&mut self, o: &Opd, v: u64) {
        if let Opd::Reg(r) = o {
            self.regs[*r as usize] = v;
        }
    }
}

fn regs(o: &Opd) -> Vec<u32> {
    match o {
        Opd::Vec(v) => v.clone(),
        Opd::Reg(r) => vec![*r],
        _ => vec![],
    }
}

pub fn access(cx: &mut Cx, space: Space, addr: u64, n: usize, write: Option<u64>) -> Result<u64> {
    let mut b = [0u8; 8];
    match space {
        Space::Param => {
            let p = cx.params.get(addr as usize..addr as usize + n).map_or_else(|| err(0, "param read out of range"), Ok)?;
            b[..n].copy_from_slice(p);
        }
        Space::Global => match write {
            Some(v) => {
                put(&mut b[..n], v);
                cx.mem.write(addr, &b[..n])?
            }
            None => cx.mem.read(addr, &mut b[..n])?,
        },
        Space::Shared => {
            let off = addr.wrapping_sub(SHARED_BASE) as usize;
            let len = cx.shared.len();
            let s = cx.shared.get_mut(off..off + n).map_or_else(|| err(0, format!("shared access at {off} beyond {len} bytes")), Ok)?;
            match write {
                Some(v) => put(s, v),
                None => b[..n].copy_from_slice(s),
            }
        }
    }
    Ok(get(&b[..n]))
}

/// Runs thread `tid` until it blocks or finishes.
pub fn run(t: &mut Thread, tid: u32, cx: &mut Cx) -> Result<()> {
    while t.st == St::Run {
        let code = cx.code;
        let Some(ins) = code.ins.get(t.pc) else {
            return err(0, "ran past the end");
        };
        cx.steps += 1;
        if cx.steps > BUDGET {
            return err(ins.line, "instruction budget exhausted");
        }
        if let Some((p, neg)) = ins.guard
            && (t.regs[p as usize] != 0) == neg
        {
            t.pc += 1;
            continue;
        }
        step(t, tid, ins, cx).map_err(|e| crate::error::Error::Sim(format!("{e} (line {}, cta {:?}, thread {tid})", ins.line + 1, cx.ctaid)))?;
    }
    Ok(())
}

fn step(t: &mut Thread, tid: u32, ins: &Ins, cx: &mut Cx) -> Result<()> {
    let o = &ins.ops;
    let v = |t: &Thread, i: usize, cx: &Cx| t.val(&o[i], cx, tid);
    match ins.op {
        Op::Bar | Op::Ldmatrix(..) | Op::Mma | Op::Shfl(_) | Op::Ret => {
            // The pc stays on the instruction; the scheduler completes it.
            t.st = match ins.op {
                Op::Bar => St::Bar,
                Op::Ret => St::Done,
                _ => St::Coll,
            };
            return Ok(());
        }
        Op::Bra => {
            t.pc = v(t, 0, cx) as usize;
            return Ok(());
        }
        Op::Ld(space, ty, n) => {
            let a = v(t, 1, cx);
            let (dst, size) = (regs(&o[0]), ty.bytes());
            aligned(a, size * n as usize)?;
            for (i, r) in dst.iter().enumerate() {
                t.regs[*r as usize] = access(cx, space, a + (i * size) as u64, size, None)?;
            }
        }
        Op::St(space, ty, n) => {
            let a = v(t, 0, cx);
            let size = ty.bytes();
            aligned(a, size * n as usize)?;
            let src: Vec<u64> = match &o[1] {
                Opd::Vec(rs) => rs.iter().map(|&r| t.regs[r as usize]).collect(),
                x => vec![t.val(x, cx, tid)],
            };
            for (i, x) in src.into_iter().enumerate() {
                access(cx, space, a + (i * size) as u64, size, Some(ty.mask(x)))?;
            }
        }
        Op::RedMax => {
            let a = v(t, 0, cx);
            aligned(a, 4)?;
            let old = access(cx, Space::Global, a, 4, None)?;
            access(cx, Space::Global, a, 4, Some(old.max(v(t, 1, cx) & 0xFFFF_FFFF)))?;
        }
        Op::Mov(ty) => {
            let x = match &o[1] {
                Opd::Vec(rs) => rs.iter().rev().fold(0, |acc, &r| (acc << 16) | (t.regs[r as usize] & 0xFFFF)),
                _ => v(t, 1, cx),
            };
            t.set(&o[0], ty.mask(x));
        }
        Op::Cvta => t.set(&o[0], v(t, 1, cx)),
        Op::Cvt(d, s) => {
            let x = convert(d, s, v(t, 1, cx)).map_or_else(|| err(ins.line, format!("cvt {d:?} {s:?}")), Ok)?;
            t.set(&o[0], x);
        }
        Op::Ar(a, ty) => {
            let z = if o.len() > 3 { v(t, 3, cx) } else { 0 };
            let x = arith(a, ty, v(t, 1, cx), v(t, 2, cx), z).map_or_else(|| err(ins.line, format!("{a:?} on {ty:?}")), Ok)?;
            t.set(&o[0], x);
        }
        Op::Un(u, ty) => {
            let x = unary(u, ty, v(t, 1, cx)).map_or_else(|| err(ins.line, format!("{u:?} on {ty:?}")), Ok)?;
            t.set(&o[0], x);
        }
        Op::Setp(c, ty) => t.set(&o[0], compare(c, ty, v(t, 1, cx), v(t, 2, cx)) as u64),
        Op::Not => t.set(&o[0], (v(t, 1, cx) == 0) as u64),
        Op::Selp => {
            let x = if v(t, 3, cx) != 0 { v(t, 1, cx) } else { v(t, 2, cx) };
            t.set(&o[0], x);
        }
    }
    t.pc += 1;
    Ok(())
}

/// Runs one CTA of `ntid` threads to completion.
pub fn cta(cx: &mut Cx) -> Result<()> {
    let n = cx.ntid as usize;
    let mut th: Vec<Thread> = (0..n).map(|_| Thread { regs: vec![0; cx.code.nregs], pc: 0, st: St::Run }).collect();
    loop {
        for (i, t) in th.iter_mut().enumerate() {
            run(t, i as u32, cx)?;
        }
        if th.iter().all(|t| t.st == St::Done) {
            return Ok(());
        }
        if th.iter().all(|t| t.st == St::Bar) {
            if th.iter().any(|t| t.pc != th[0].pc) {
                return err(cx.code.ins[th[0].pc].line, "divergent barrier (threads wait at different bar.sync)");
            }
            th.iter_mut().for_each(|t| {
                t.pc += 1;
                t.st = St::Run
            });
            continue;
        }
        let mut progress = false;
        for w in th.chunks_mut(32) {
            let pc = w[0].pc;
            if w.len() == 32 && w.iter().all(|t| t.st == St::Coll && t.pc == pc) {
                warp::collective(w, &cx.code.ins[pc], cx)?;
                w.iter_mut().for_each(|t| {
                    t.pc += 1;
                    t.st = St::Run
                });
                progress = true;
            }
        }
        if !progress {
            let line = th.iter().find(|t| t.st != St::Done).map_or(0, |t| cx.code.ins[t.pc].line);
            return err(line, "divergent barrier or collective (threads wait at different points)");
        }
    }
}
