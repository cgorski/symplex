// MUST COMPILE — `&x` where `&Symbol` is expected: the 1.0 signatures of
// rule V-1 (`var: &Symbol`), as stand-ins.  Inside them the `&Symbol` is
// passed on to today's `&Ex` parameter.
use symplex::prelude::*;

/// The 1.0 signatures (rule V-1) as an extension trait on `Ex`.
trait V1 {
    fn diff_v1(&self, var: &Symbol) -> Ex;
    fn limit_v1(&self, var: &Symbol, point: &Ex) -> Ex;
    fn integrate_definite_v1(&self, var: &Symbol, lo: &Ex, hi: &Ex) -> Ex;
}

impl V1 for Ex {
    fn diff_v1(&self, var: &Symbol) -> Ex {
        self.diff(var)
    }
    fn limit_v1(&self, var: &Symbol, point: &Ex) -> Ex {
        self.limit(var, point)
    }
    fn integrate_definite_v1(&self, var: &Symbol, lo: &Ex, hi: &Ex) -> Ex {
        self.integrate_definite(var, lo, hi)
    }
}

// Review E §2.1.8: a helper of the user, with its 1.0 signature.
fn check(e: &Ex, x: &Symbol) -> Ex {
    e.diff(x)
}

fn main() {
    let ctx = Context::new();
    let x = ctx.symbol_typed("x");
    let y = ctx.symbol_typed("y");
    let ex = ctx.symbol("x");
    let (zero, one) = (ctx.int(0), ctx.int(1));
    let f = x.sin() / &x;
    let g = ex.sin() / &ex;

    assert_eq!(f.diff_v1(&x), g.diff(&ex));
    assert_eq!(check(&f, &x), g.diff(&ex));
    assert_eq!(f.limit_v1(&x, &zero), g.limit(&ex, &zero));
    // The point may be a symbol too: `&Symbol` where `&Ex` is expected.
    assert_eq!(f.limit_v1(&x, &y), g.limit(&ex, &ctx.symbol("y")));
    assert_eq!(
        x.powi(2).integrate_definite_v1(&x, &zero, &one),
        ctx.rational(1, 3)
    );
    // A symbol on the left of the call: the receiver derefs, the argument
    // does not need to.
    assert_eq!(x.diff_v1(&x), one);
}
