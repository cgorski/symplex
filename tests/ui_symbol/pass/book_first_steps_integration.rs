// PORTED SNIPPET — book/src/getting-started/first-steps.md:221-276
// (integration, the unevaluated result, `try_integrate`), verbatim except
// `symbol` → `symbol_typed`.
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let x = ctx.symbol_typed("x");

    let f = expr!(ctx, x^2);
    let anti = f.integrate(&x);
    println!("{anti}");   // 1/3*x^3

    let zero = ctx.int(0);
    let one = ctx.int(1);
    let area = expr!(ctx, x^2).integrate_definite(&x, &zero, &one);
    println!("{area}");   // 1/3

    let hard = expr!(ctx, x^x);
    let result = hard.integrate(&x);
    println!("{result}");   // Integral(x^x, x)

    if result.has_unevaluated() {
        println!("no closed form found");
    }

    match hard.try_integrate(&x) {
        Ok(anti) => println!("closed form: {anti}"),
        Err(_) => println!("no closed form"),
    }
}
