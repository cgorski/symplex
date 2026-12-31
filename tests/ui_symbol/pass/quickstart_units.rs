// PORTED SNIPPET — examples/quickstart.rs, sections 3 and 9 (units, typed
// calculus), with the typed `syms!`.
use symplex::prelude::*;

include!("../support/syms.rs");

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    {
        use symplex::quantities::{unit::*, *};

        quantities!(ctx; m: Mass, a: Acceleration);
        let f = symplex::dim!(ctx, Force: m * a);
        println!("\n--- Physics with Units ---");
        println!("F = m·a = {}", f);

        syms!(ctx; k, x_var);
        let (k, x) = (Stiffness::of(k * (NEWTON / METER)), x_var * METER);
        let pe = symplex::dim!(ctx, Energy: 1 / 2 * k * x ^ 2);
        println!("PE = ½kx² = {}", pe);

        // Derive force from potential energy
        let spring_force = Force::of(-pe.diff(&x));
        println!("F = -dPE/dx = {} (Hooke's law!)", spring_force);
        println!();
    }
    {
        use symplex::quantities::{unit::*, *};
        syms!(ctx; a, t);
        let t_var = &t * SECOND;

        let position = Length::from_si(expr!(ctx, 1 / 2 * a * t ^ 2));
        let velocity = Velocity::of(position.diff(&t_var));
        let acceleration = Acceleration::of(velocity.diff(&t_var));

        println!("\n--- Typed Calculus ---");
        println!("x(t) = {}", position);
        println!("v(t) = dx/dt = {}", velocity);
        println!("a(t) = dv/dt = {}", acceleration);
        println!();
    }
    Ok(())
}
