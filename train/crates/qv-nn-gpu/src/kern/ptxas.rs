//! With QV_PTXAS=/path/to/ptxas, assembles both modules with `-v --warn-on-spills` and fails on any
//! error, spill, or MMA kernel that no longer fits two 128-thread CTAs per sm_75 SM; writes the
//! per-kernel registers, spills and shared bytes to QV_PTXAS_OUT (default: stdout only). An arch the
//! ptxas no longer knows (CUDA 13 dropped sm_60) is skipped. Without QV_PTXAS it is skipped.

use super::*;

/// T4 with CUDA 13: 216-226 registers, no spills. 2 CTAs of 128 threads fit up to 255; this
/// leaves a little headroom and still catches a big regression.
const TC_REGS: u32 = 240;
/// Shared memory per sm_75 SM (64 KB), shared by the 2 CTAs.
const SM75_SMEM: u32 = 64 * 1024;

#[derive(Debug, Default)]
struct Usage {
    name: String,
    regs: u32,
    spill_bytes: u32,
    smem: u32,
}

fn num_before(s: &str, unit: &str) -> u32 {
    s.split(',').find(|p| p.trim().ends_with(unit)).and_then(|p| p.trim().split(' ').next()?.parse().ok()).unwrap_or(0)
}

fn parse(log: &str) -> Vec<Usage> {
    let mut v: Vec<Usage> = vec![];
    for l in log.lines() {
        if let Some(rest) = l.split("Compiling entry function '").nth(1) {
            v.push(Usage { name: rest.split('\'').next().unwrap_or("").into(), ..Default::default() });
        } else if let Some(u) = v.last_mut() {
            if l.contains("bytes spill stores") {
                u.spill_bytes += num_before(l, "bytes spill stores") + num_before(l, "bytes spill loads");
            } else if l.contains("Used") && l.contains("registers") {
                u.regs = l.split("Used ").nth(1).and_then(|r| r.split(' ').next()?.parse().ok()).unwrap_or(0);
                u.smem = num_before(l, "bytes smem");
            }
        }
    }
    v
}

#[test]
fn ptxas_assembles_every_kernel() {
    let Some(ptxas) = std::env::var_os("QV_PTXAS") else {
        println!("skipped: set QV_PTXAS to a CUDA 12.x ptxas");
        return;
    };
    let dir = std::env::temp_dir().join(format!("qv-ptxas-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut report = String::new();
    for arch in [Arch::Sm60, Arch::Sm75] {
        let src = dir.join(format!("{}.ptx", arch.target()));
        std::fs::write(&src, module(arch, &all(arch))).unwrap();
        let out = std::process::Command::new(&ptxas).args(["-arch", arch.target(), "-v", "--warn-on-spills", "-O3", "-o"]).arg(dir.join("out.cubin")).arg(&src).output().unwrap();
        let log = String::from_utf8_lossy(&out.stderr).into_owned() + &String::from_utf8_lossy(&out.stdout);
        if unknown_arch(&log, arch.target()) {
            report += &format!("{} skipped: this ptxas does not know it\n", arch.target());
            continue;
        }
        assert!(out.status.success(), "ptxas {arch:?} failed:\n{log}");
        for u in parse(&log) {
            report += &format!("{} {:<18} regs {:>3} spill {:>5} B smem {:>6} B\n", arch.target(), u.name, u.regs, u.spill_bytes, u.smem);
            assert_eq!(u.spill_bytes, 0, "{} spills on {arch:?}", u.name);
            if u.name.starts_with("gemm_tc") {
                assert!(u.regs <= TC_REGS && 2 * u.smem <= SM75_SMEM, "{} uses {} registers, {} B smem", u.name, u.regs, u.smem);
            }
        }
    }
    print!("{report}");
    if let Some(p) = std::env::var_os("QV_PTXAS_OUT") {
        std::fs::write(p, report).unwrap();
    }
    std::fs::remove_dir_all(dir).ok();
}

fn unknown_arch(log: &str, target: &str) -> bool {
    log.contains(&format!("Value '{target}' is not defined for option 'gpu-name'"))
}

#[test]
fn ptxas_log_parsing() {
    let log = "ptxas info    : Compiling entry function 'gemm_tc_nn_v' for 'sm_75'\n\
               ptxas info    : Function properties for gemm_tc_nn_v\n\
               \x20   0 bytes stack frame, 8 bytes spill stores, 4 bytes spill loads\n\
               ptxas info    : Used 154 registers, 30720 bytes smem, 472 bytes cmem[0]\n";
    let u = &parse(log)[0];
    assert_eq!((u.name.as_str(), u.regs, u.spill_bytes, u.smem), ("gemm_tc_nn_v", 154, 12, 30720));
    let t4 = "ptxas info    : Compiling entry function 'gemm_tc_tn_v' for 'sm_75'\n\
              ptxas         .     0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n\
              ptxas info    : Used 226 registers, used 1 barriers, 26624 bytes smem, 384 bytes cmem[0]\n";
    let u = &parse(t4)[0];
    assert_eq!((u.regs, u.spill_bytes, u.smem), (226, 0, 26624));
    assert!(u.regs <= TC_REGS && 2 * u.smem <= SM75_SMEM);
    assert!(unknown_arch("ptxas fatal   : Value 'sm_60' is not defined for option 'gpu-name'\n", "sm_60"));
    assert!(!unknown_arch(t4, "sm_75"));
}
