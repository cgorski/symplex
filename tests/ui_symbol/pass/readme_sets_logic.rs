// PORTED SNIPPET — README.md:400-420 (sets, logic), verbatim except the
// typed `syms!`.
use symplex::prelude::*;

include!("../support/syms.rs");

fn main() {
    let ctx = Context::new();
    syms!(ctx; x, p, q);

    let a = ctx.interval(&ctx.int(0), &ctx.int(5), IntervalKind::Closed);    // [0, 5]
    let b = ctx.interval(&ctx.int(3), &ctx.int(10), IntervalKind::LeftOpen); // (3, 10]
    a.intersection(&b).simplify();                        // (3, 5]
    a.symmetric_difference(&b);                           // [0, 3] ∪ (5, 10]
    a.contains(&ctx.int(7));                              // Some(false)
    a.contains(&x);                                       // None
    a.union(&b).measure();                                // Some(10)

    let conds = [x.gt(&ctx.int(0)), x.le(&ctx.int(5)), (&x.powi(2) - 4).gt(&ctx.int(0))];
    reduce_inequalities(&conds, &x);                      // Ok((2, 5])

    let (pp, qq) = (p.gt(&ctx.int(0)), q.gt(&ctx.int(0)));
    pp.and(&qq).or(&pp).simplify();                       // p > 0
    pp.and(&qq).not().to_nnf();                           // 0 >= p | 0 >= q
    pp.or(&pp.not()).is_tautology();                      // Some(true)
}
