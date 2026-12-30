// `expr!` has no reserved names: a constant must be bound first (`let pi = ctx.pi();`).
fn main() {
    let ctx = symplex::prelude::Context::new();
    let _circle = symplex::expr!(ctx, 2 * pi);
}
