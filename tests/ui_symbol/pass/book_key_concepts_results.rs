// PORTED SNIPPET — book/src/getting-started/key-concepts.md:70-80, :88-96,
// :111-122 and :138-153 (what the calculus methods return; `try_` forms;
// numeric forms; three-valued queries), verbatim except `symbol` →
// `symbol_typed`.
use symplex::prelude::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    let x = ctx.symbol_typed("x");
    let k = ctx.symbol_typed("k");
    let (a, b) = (ctx.int(0), ctx.int(1));
    let expr = x.sin();
    expr.simplify();       // might return input unchanged
    expr.expand();         // might return input unchanged
    expr.eval();           // sin(pi/4) → 1/2*sqrt(2); symbolic expr → unchanged
    expr.diff(&x);         // might return Derivative(expr, x) if it can't differentiate
    expr.integrate(&x);    // might return Integral(expr, x) if no closed form
    expr.limit(&x, &a);    // might return Limit(expr, x, a)

    // CAS-style: always returns something
    let anti = expr.integrate(&x);

    // Pipeline-style: Err if unevaluated
    let anti = expr.try_integrate(&x)?;

    expr.eval_f64();                  // Err if free symbols remain
    expr.compile(&["x"]);             // Err(FreeSymbol / NotImplemented) → Result<CompiledFn>
    expr.integrate_numeric(&x, &a, &b);   // Err if the quadrature does not converge

    let expr = x.powi(3);
    let other = x.powi(3);
    expr.is_positive();        // Some(true), Some(false), or None
    expr.degree(&x);           // Some(3) or None (not a polynomial)
    expr.equals(&other);       // Some(true), Some(false), or None
    expr.is_convergent(&k);    // decisive answers only
    Ok(())
}
