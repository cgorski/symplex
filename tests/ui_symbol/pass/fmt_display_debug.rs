// MUST COMPILE — printing a symbol (review E: `display`, 564 uses).
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let x = ctx.symbol_typed("x");

    assert_eq!(format!("{x}"), "x");
    assert_eq!(format!("{}", x), "x");
    assert_eq!(format!("{x:?}"), "Symbol(x)");
    assert_eq!(x.to_string(), "x");
    assert_eq!(format!("{x:>3}|"), format!("{:>3}|", ctx.symbol("x")));
    println!("d/d{x} of {} is {}", x.sin(), x.sin().diff(&x));
    let names: Vec<String> = [&x].iter().map(|v| format!("{v}")).collect();
    assert_eq!(names, ["x"]);
}
