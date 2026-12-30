// PORTED SNIPPET — README.md:200-220 (complex numbers, constants), the
// lines that hold a symbol, verbatim except `symbol` → `symbol_typed` and
// `symbol_with` → `symbol_typed_with`.
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let z = ctx.symbol_typed("z");
    let x = ctx.symbol_typed_with("x", &[Assumption::Real]).unwrap();
    let y = ctx.symbol_typed_with("y", &[Assumption::Real]).unwrap();
    let i = ctx.i_unit();

    let w = &x + &i * &y;
    w.conjugate();                                        // x - y*I
    w.abs_squared();                                      // x^2 + y^2
    w.exp().as_real_imag();                               // (cos(y)*exp(x), sin(y)*exp(x))
    z.re();                                               // re(z)   — not assumed real
    z.exp().re();                                         // cos(im(z))*exp(re(z))
    (1 / &ctx.int(0)).eval();                             // zoo   (complex infinity)
}
