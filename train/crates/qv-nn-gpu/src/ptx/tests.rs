use super::args::PTy;
use super::build::*;

#[test]
fn kernel_text_has_params_regs_and_body() {
    let mut b = Kb::new("k", 64);
    let p = b.ptr();
    let n = b.param(PTy::U32);
    let tid = b.sreg("%tid.x");
    let q = b.setp("ge.u32", tid, n);
    let end = b.label();
    b.bra(Some(Guard(q, false)), end);
    let a = b.index(p, tid, 4);
    b.emit(format_args!("st.global.f32 [{a}], {}", Imm(1.5)));
    b.place(end);
    let k = b.finish();
    assert_eq!(k.params, vec![PTy::U64, PTy::U32]);
    let want = ".visible .entry k(\n\t.param .u64 k_param_0,\n\t.param .u32 k_param_1\n)\n.maxntid 64, 1, 1\n{\n\
        \t.reg .pred %p<1>;\n\t.reg .b32 %r<2>;\n\t.reg .b64 %rd<4>;\n\
        \tld.param.u64 %rd0, [k_param_0];\n\tcvta.to.global.u64 %rd1, %rd0;\n\tld.param.u32 %r0, [k_param_1];\n\
        \tmov.u32 %r1, %tid.x;\n\tsetp.ge.u32 %p0, %r1, %r0;\n\t@%p0 bra $L0;\n\
        \tmul.wide.u32 %rd2, %r1, 4;\n\tadd.u64 %rd3, %rd1, %rd2;\n\tst.global.f32 [%rd3], 0f3FC00000;\n$L0:\n\tret;\n}\n";
    assert_eq!(k.text, want);
}
