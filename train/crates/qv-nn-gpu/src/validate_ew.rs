//! Device checks of the elementwise and reduction kernels against their host references, bitwise;
//! shared by the unit tests (interpreter) and `qv-nn-gpu check` (GPU).

use crate::error::Result;
use crate::exec::{Buf, Exec};
use crate::kern::{ew, reduce};
use crate::ptx::args::Arg;
use crate::sim::half;
use qv_nn::Rng;

fn rand(n: usize, rng: &mut Rng) -> Vec<f32> {
    (0..n).map(|_| rng.uniform() * 4.0 - 2.0).collect()
}

fn same(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// (kernel, passed) for every elementwise spec over `n` elements.
pub fn elementwise(e: &dyn Exec, n: usize) -> Result<Vec<(String, bool)>> {
    let mut rng = Rng::new(7);
    let mut out = vec![];
    for s in ew::SPECS {
        let ins: Vec<Vec<f32>> = s.io.iter().map(|_| rand(n, &mut rng)).collect();
        let sc: Vec<f32> = (0..s.scalars).map(|_| rng.uniform() + 0.5).collect();
        let mut bufs = vec![];
        let mut reads = vec![];
        for (m, v) in s.io.iter().zip(&ins) {
            if *m == ew::Mode::ReadHalf {
                let h: Vec<u8> = v.iter().flat_map(|&x| half::from_f32(x).to_le_bytes()).collect();
                let b = Buf::new(e, h.len())?;
                e.write(b.ptr, &h)?;
                bufs.push(b);
                reads.push(v.iter().map(|&x| half::to_f32(half::from_f32(x))).collect());
            } else {
                bufs.push(Buf::from_f32(e, v)?);
                reads.push(v.clone());
            }
        }
        let mut args = vec![Arg::U32(n as u32)];
        args.extend(bufs.iter().map(|b| b.arg()));
        args.extend(sc.iter().map(|&x| Arg::F32(x)));
        e.launch(s.name, [n.div_ceil(4 * ew::BLOCK as usize).max(1) as u32, 1, 1], &args)?;
        e.sync()?;
        let refs: Vec<&[f32]> = reads.iter().map(|v: &Vec<f32>| v.as_slice()).collect();
        let writes: Vec<usize> = s.io.iter().enumerate().filter(|(_, m)| matches!(m, ew::Mode::Write | ew::Mode::ReadWrite)).map(|(i, _)| i).collect();
        let mut ok = true;
        for (w, &o) in writes.iter().enumerate() {
            let want: Vec<f32> = (0..n).map(|i| ew::reference(s.name, &refs, &sc, i)[w]).collect();
            ok &= same(&bufs[o].to_f32()?, &want);
        }
        out.push((s.name.to_string(), ok));
    }
    Ok(out)
}

/// (kernel, passed) for the three reductions, at sizes scaled by `scale` (1 for the interpreter).
pub fn reductions(e: &dyn Exec, scale: usize) -> Result<Vec<(String, bool)>> {
    let mut rng = Rng::new(9);
    let mut out = vec![];
    let (n, count) = (777 * scale, 5);
    let ws = rand(n * count, &mut rng);
    let out0 = rand(n, &mut rng);
    let mut ok = true;
    for beta in [0, 1, 2] {
        let (dw, dout) = (Buf::from_f32(e, &ws)?, Buf::from_f32(e, &out0)?);
        let args = [dout.arg(), dw.arg(), Arg::U32(n as u32), Arg::U32(count as u32), Arg::U32(n as u32), Arg::U32(beta)];
        e.launch("red_slices", [2, 1, 1], &args)?;
        let mut want = out0.clone();
        reduce::slices_ref(&mut want, &ws, count, n, beta);
        ok &= same(&dout.to_f32()?, &want);
    }
    out.push(("red_slices".to_string(), ok));

    let (rows, cols, ld, chunk) = (300 * scale, 70 * scale, 73 * scale, 128);
    let x = rand(rows * ld, &mut rng);
    let nch = rows.div_ceil(chunk);
    let (dx, dp) = (Buf::from_f32(e, &x)?, Buf::new(e, nch * cols * 4)?);
    let args = [dp.arg(), dx.arg(), Arg::U32(rows as u32), Arg::U32(cols as u32), Arg::U32(ld as u32), Arg::U32(chunk as u32)];
    e.launch("red_cols", [cols.div_ceil(reduce::BLOCK as usize) as u32, nch as u32, 1], &args)?;
    let mut want = vec![0f32; nch * cols];
    for c in 0..nch {
        for j in 0..cols {
            want[c * cols + j] = (c * chunk..(c * chunk + chunk).min(rows)).fold(0f32, |s, r| s + x[r * ld + j]);
        }
    }
    out.push(("red_cols".to_string(), same(&dp.to_f32()?, &want)));

    let (n, chunk) = (5000 * scale, 2048);
    let x = rand(n, &mut rng);
    let nch = n.div_ceil(chunk);
    let (dx, dp) = (Buf::from_f32(e, &x)?, Buf::new(e, nch * 8)?);
    e.launch("red_sumsq", [nch as u32, 1, 1], &[dp.arg(), dx.arg(), Arg::U32(n as u32), Arg::U32(chunk as u32)])?;
    let mut raw = vec![0u8; nch * 8];
    e.read(dp.ptr, &mut raw)?;
    let got: Vec<u64> = raw.as_chunks::<8>().0.iter().map(|c| u64::from_le_bytes(*c)).collect();
    let want: Vec<u64> = reduce::sumsq_ref(&x, chunk).iter().map(|v| v.to_bits()).collect();
    out.push(("red_sumsq".to_string(), got == want));
    Ok(out)
}
