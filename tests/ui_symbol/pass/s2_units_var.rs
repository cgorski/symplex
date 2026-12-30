// MUST COMPILE — rule S-2 for the `&impl AsRef<Ex>` variable of the units
// methods (`diff`, `subs`; review E: class QVAR, 186 parameters): a symbol
// satisfies today's bound (examples/quickstart.rs:72, :121).
use symplex::prelude::*;
use symplex::units::*;

fn main() {
    let ctx = Context::new();
    let x_var = ctx.symbol_typed("x_var");
    let k = ctx.symbol_typed("k");
    let pe = Energy::from_ex(&k * x_var.powi(2) / 2);

    let spring_force = Force::from_ex(-pe.diff(&x_var));
    assert_eq!(format!("{}", spring_force.subs(&x_var, &ctx.int(1))), format!("{}", Force::from_ex(-&k)));
    assert!(pe.contains(&x_var));
}
