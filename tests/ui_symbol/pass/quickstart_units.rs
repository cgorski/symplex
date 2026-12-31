// PORTED SNIPPET — examples/quickstart.rs:52-75 and :151-165 (sections 3
// and 9: units, typed calculus), verbatim except the typed `syms!`.
use symplex::prelude::*;

include!("../support/syms.rs");

fn main() {
    let ctx = Context::new();
    {
        use symplex::units::*;

        let m = Mass::symbol(&ctx, "m");
        let a = Acceleration::symbol(&ctx, "a");

        // `dim!` makes quantities of `symplex::quantities` now.
        let f = Force::from_ex(m.inner() * a.inner());
        println!("\n--- Physics with Units ---");
        println!("F = m·a = {}", f);

        // Build complex formulas with expr!, wrap with from_ex
        syms!(ctx; k, x_var);
        let pe = Energy::from_ex(expr!(ctx, 1 / 2 * k * x_var ^ 2));
        println!("PE = ½kx² = {}", pe);

        // Derive force from potential energy
        let spring_force = Force::from_ex(-pe.diff(&x_var));
        println!("F = -dPE/dx = {} (Hooke's law!)", spring_force);
        println!();
    }
    {
        use symplex::units::*;
        syms!(ctx; a, t);
        let t_var = Time::symbol(&ctx, "t");

        let position = Length::from_ex(expr!(ctx, 1 / 2 * a * t ^ 2));
        let velocity: Velocity = position.diff_wrt(&t_var);
        let acceleration: Acceleration = velocity.diff_wrt(&t_var);

        println!("\n--- Typed Calculus ---");
        println!("x(t) = {}", position);
        println!("v(t) = dx/dt = {}", velocity);
        println!("a(t) = dv/dt = {}", acceleration);
        println!();
    }
}
