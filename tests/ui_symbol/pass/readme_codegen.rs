// PORTED SNIPPET — README.md:685-725 (code generation, export), the lines
// that hold a symbol, verbatim except the typed `syms!`.
use symplex::prelude::*;

include!("../support/syms.rs");

fn main() {
    let ctx = Context::new();
    syms!(ctx; x, y);
    let f = &x.sin().powi(2) + &(&x * 2 + &y).exp() * 3;

    f.to_rust_fn("f", &["x", "y"]).unwrap();
    f.to_c_fn("f", &["x", "y"]).unwrap();

    // Special functions embed only the helpers they need (Rust: `mod symplex_rt`; C: `static inline`)
    x.lambertw().to_c_fn("w0", &["x"]).unwrap();          // contains symplex_lambert_w0

    let opts = CodegenOptions { precision: Precision::F32, checked_domain: true, ..Default::default() };
    x.ln().to_c_fn_with_options("g", &["x"], &opts).unwrap();   // float g(float x) { return assert(x > 0.0f), logf(x); }

    // Compiled closures: Result, arity-checked, Send + Sync; gradients share one CSE pass
    let cf = f.compile(&["x", "y"]).unwrap();
    cf(&[0.5, 0.25]);
    let grad = Ex::compile_many(&[&f.diff(&x), &f.diff(&y)], &["x", "y"]).unwrap();
    grad.call_vec(&[0.5, 0.25]);

    f.to_latex();                                          // \sin^{2}\left(x\right) + 3\exp\left(2x + y\right)

    // More targets and interchange formats
    (x.sin().powi(2) + x.exp()).to_python().unwrap();      // math.sin(x)**2 + math.exp(x)   (executable; tested against eval_f64)
    x.sin().to_numpy().unwrap();                           // numpy.sin(x)
    (x.exp() + x.sin().powi(2)).to_julia().unwrap();       // sin(x)^2 + exp(x)
    (&x.powi(2) + 1).to_mathml().unwrap();                 // <math xmlns=…><mrow><msup><mi>x</mi><mn>2</mn></msup><mo>+</mo><mn>1</mn></mrow></math>
    (2 * &x + 1).to_srepr();                               // Add(Integer(1), Mul(Integer(2), Symbol('x')))
    f.to_dot();                                            // Graphviz digraph of the expression tree
}
