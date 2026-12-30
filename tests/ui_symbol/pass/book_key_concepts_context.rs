// PORTED SNIPPET — book/src/getting-started/key-concepts.md:9-13, :25-32
// and :40-47 (the context; two contexts; a context in a thread), verbatim
// except `symbol` → `symbol_typed`.
use symplex::prelude::*;

fn main() {
    {
        let ctx = Context::new();
        let x = ctx.symbol_typed("x");
        let f = x.powi(2) + 1;   // this expression lives in ctx's arena
        println!("{f}");
    }
    {
        let ctx_a = Context::new();
        let ctx_b = Context::new();
        let x = ctx_a.symbol_typed("x");
        let y = ctx_b.symbol_typed("y");

        // This panics: "cannot combine expressions from different contexts"
        // let bad = &x + &y;
        println!("{x} {y}");
    }
    {
        let ctx = Context::new();
        let ctx2 = ctx.clone();  // shares the same arena

        std::thread::spawn(move || {
            let y = ctx2.symbol_typed("y");
            println!("{}", y.powi(2));
        });
    }
}
