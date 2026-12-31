// MUST COMPILE — rule S-2 for the variable of the methods of a quantity
// (`diff`, `subs`): a symbol with a unit is a variable, as an `Ex` with a unit
// is (examples/quickstart.rs, sections 3 and 9).
use symplex::prelude::*;
use symplex::quantities::{unit::*, *};

fn main() {
    let ctx = Context::new();
    let x_var = ctx.symbol_typed("x_var");
    let k = ctx.symbol_typed("k");
    let x = &x_var * METER;
    let k = Stiffness::of(&k * (NEWTON / METER));
    let pe = Energy::of(&k * x.pow::<2>() / 2);

    let spring_force = Force::of(-pe.diff(&x));
    assert_eq!(format!("{}", spring_force), format!("{}", Force::of(-&k * &x)));
    let stretched = spring_force.subs(&x, &(ctx.int(1) * METER));
    assert_eq!(format!("{}", stretched), "-k [N]");
    assert!(pe.si().contains(&x_var));
}
