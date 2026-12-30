// MUST COMPILE — a symbol inside a user's struct, with the derives an `Ex`
// field allows today (`Clone`, `Debug`, `PartialEq`, `Eq`, `Hash`).
use symplex::prelude::*;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Model {
    var: Symbol,
    params: Vec<Symbol>,
    body: Ex,
}

impl Model {
    fn slope(&self) -> Ex {
        self.body.diff(&self.var)
    }
}

fn main() {
    let ctx = Context::new();
    let x = ctx.symbol_typed("x");
    let a = ctx.symbol_typed("a");
    let m = Model {
        body: &a * &x.powi(2),
        var: x,
        params: vec![a],
    };
    assert_eq!(m.clone(), m);
    assert_eq!(format!("{}", m.slope()), "2*a*x");
    assert_eq!(format!("{:?}", m.var), "Symbol(x)");
    assert_eq!(m.params[0].name(), "a");
}
