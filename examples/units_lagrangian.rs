//! Lagrangian mechanics with compile-time dimensional analysis.
//!
//! THE SHOWCASE EXAMPLE: derives equations of motion from energy,
//! with full dimension checking, then generates Rust code.
//!
//! Run with: cargo run --example units_lagrangian

use symplex::prelude::*;
use symplex::quantities::{unit::*, *};

fn main() -> Result<(), SymplexError> {
    println!("═══════════════════════════════════════════════════════════════");
    println!("   Symplex: Lagrangian Mechanics — The Showcase Example");
    println!("═══════════════════════════════════════════════════════════════\n");

    // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    // Section 1: Simple Pendulum
    //   T = ½ml²θ̇²     (kinetic energy)
    //   V = mgl(1−cosθ)  (potential energy)
    //   L = T − V        (Lagrangian)
    //   ∂L/∂θ̇ → angular momentum
    //   ∂L/∂θ → torque (equation of motion)
    // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    println!("── Simple Pendulum ──");

    // Symbols that know what they measure
    let ctx = Context::new();
    quantities!(ctx; m: Mass, l: Length, g: Acceleration, theta: Angle, theta_dot: AngularVelocity);

    // Kinetic energy: T = ½ml²θ̇²
    let ke = dim!(ctx, Energy: 1 / 2 * m * l ^ 2 * theta_dot ^ 2);
    println!("  T = {}", ke);

    // Potential energy: V = mgl(1 − cos θ)
    let pe = dim!(ctx, Energy: m * g * l * (1 - cos(theta)));
    println!("  V = {}", pe);

    // ── Lagrangian: Energy − Energy = Energy (dimension checked!) ──
    let lagrangian: Energy = &ke - &pe;
    println!("  L = T − V = {}", lagrangian);

    // ── ∂L/∂θ̇: an energy by an angular velocity is an angular momentum ──
    // `of` names the derivative, and the compiler checks the name.
    let dl_dthetadot = AngularMomentum::of(lagrangian.diff(&theta_dot));
    println!("  ∂L/∂θ̇ = {}", dl_dthetadot);

    // ── ∂L/∂θ: an energy by an angle is a torque ──
    let dl_dtheta = Torque::of(lagrangian.diff(&theta));
    println!("  ∂L/∂θ  = {}", dl_dtheta);

    // Simplify the torque expression
    println!("  ∂L/∂θ simplified = {}", dl_dtheta.simplify());

    // The Euler–Lagrange equation of motion is:
    //   d/dt(∂L/∂θ̇) − ∂L/∂θ = 0
    // which yields:  ml²θ̈ = −mgl·sin(θ)
    println!("  Euler–Lagrange: d/dt(∂L/∂θ̇) − ∂L/∂θ = 0");
    println!("  → ml²θ̈ = ∂L/∂θ");

    // Using the physical constant for g:
    let g_const = STANDARD_GRAVITY.constant(&ctx);
    println!("  g₀ = {} (physical constant, exact)", g_const);

    // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    // Section 2: Spring-Mass-Damper
    //   F = −kx − cv          (force equation)
    //   a = F/m               (Newton's second law)
    //   PE = ½kx²             (elastic potential energy)
    //   F_from_PE = −dPE/dx   (force derived from potential)
    // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    println!("\n── Spring-Mass-Damper ──");

    quantities!(ctx; k: Stiffness, x: Length, c: Damping, v: Velocity);

    // Spring force: Stiffness × Length → Force (compile-time verified)
    let f_spring = dim!(ctx, Force: -(k * x));
    println!("  F_spring = −kx = {}", f_spring);

    // Damping force: Damping × Velocity → Force (compile-time verified)
    let f_damper = dim!(ctx, Force: -(c * v));
    println!("  F_damper = −cv = {}", f_damper);

    // Total force: Force + Force → Force (same-type addition)
    let f_total: Force = &f_spring + &f_damper;
    println!("  F_total = {}", f_total);

    // Newton's second law: Force / Mass → Acceleration
    let accel = dim!(ctx, Acceleration: f_total / m);
    println!("  a = F/m = {}", accel);

    // ── Potential energy approach: PE = ½kx² ──
    let spring_pe = dim!(ctx, Energy: 1 / 2 * k * x ^ 2);
    println!("\n  PE = ½kx² = {}", spring_pe);

    // Force from potential: F = −dPE/dx
    let f_from_pe = -Force::of(spring_pe.diff(&x));
    println!("  F = −dPE/dx = {}", f_from_pe);
    assert!(f_from_pe.equals(&f_spring).is_true());
    println!("  ✓ This equals −kx (force from Hooke's law)");

    // ── Energy conservation check ──
    let spring_ke = dim!(ctx, Energy: 1 / 2 * m * v ^ 2);
    println!("\n  KE = ½mv² = {}", spring_ke);

    // Total energy: Energy + Energy = Energy
    let total_energy: Energy = &spring_ke + &spring_pe;
    println!("  E_total = KE + PE = {}", total_energy);

    // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    // Section 3: Numerical Evaluation
    //   Substitute concrete values into the pendulum expressions and
    //   compute numerical answers.  A value is put in with its unit.
    // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    println!("\n── Numerical Evaluation ──");

    // Pendulum parameters: m = 1 kg, l = 0.5 m, g = 9.81 m/s², θ = 0.1 rad
    println!("  Parameters: m=1 kg, l=0.5 m, g=9.81 m/s², θ=0.1 rad");
    let one_kilogram = ctx.int(1) * KILOGRAM;
    let half_a_meter = ctx.rational(1, 2) * METER;
    let meters_per_second_squared = METER / SECOND.pow::<2>();

    // Evaluate the angular momentum ∂L/∂θ̇ at θ̇ = 2 rad/s
    let ang_mom_num = dl_dthetadot
        .subs(&m, &one_kilogram)
        .subs(&l, &half_a_meter)
        .subs(&theta_dot, &(ctx.int(2) * RADIAN_PER_SECOND));
    println!("  ∂L/∂θ̇(m=1, l=0.5, θ̇=2) = {}", ang_mom_num);

    // Evaluate the torque ∂L/∂θ at θ = 0.1 rad
    let torque_num = dl_dtheta
        .subs(&m, &one_kilogram)
        .subs(&g, &(ctx.rational(981, 100) * meters_per_second_squared))
        .subs(&l, &half_a_meter)
        .subs(&theta, &(ctx.rational(1, 10) * RADIAN));
    println!("  ∂L/∂θ(m=1, g=9.81, l=0.5, θ=0.1) = {}", torque_num);

    // `eval_f64` makes a fast quantity of an exact one without symbols
    let ke_f64 = ke
        .subs(&m, &one_kilogram)
        .subs(&l, &(ctx.int(1) * METER))
        .subs(&theta_dot, &(ctx.int(3) * RADIAN_PER_SECOND))
        .eval_f64()?;
    println!("  T(m=1, l=1, θ̇=3) = {:.4} (f64)", ke_f64);

    // Evaluate PE at various angles
    println!("\n  PE at various angles (m=1, g=10, l=1):");
    for angle_deg in [0, 15, 30, 45, 60, 90] {
        let pe_val = pe
            .subs(&m, &one_kilogram)
            .subs(&g, &(ctx.int(10) * meters_per_second_squared))
            .subs(&l, &(ctx.int(1) * METER))
            .subs(&theta, &(ctx.int(angle_deg) * DEGREE))
            .eval_f64()?;
        println!("    θ = {:>3}° → V ≈ {:.4}", angle_deg, pe_val);
    }

    // Spring-mass numerical check: PE = ½kx²
    // k = 100 N/m, x = 0.2 m → PE = ½·100·0.04 = 2 J
    let spring_pe_num = spring_pe
        .subs(&k, &(ctx.int(100) * (NEWTON / METER)))
        .subs(&x, &(ctx.int(20) * CENTIMETER));
    println!(
        "\n  Spring PE(k=100, x=0.2) = {} (expect 2 J)",
        spring_pe_num
    );

    // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    // Section 4: Code Generation
    //   Generate optimized Rust code from the symbolic torque expression.
    //   THIS IS THE DEMO: physics → symbolic math → units → code.
    // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    println!("\n── Code Generation ──");
    println!("  Generating Rust code from the pendulum torque expression...\n");

    // The torque expression ∂L/∂θ is the equation of motion for the
    // pendulum.  We can turn it directly into optimized Rust code!
    //
    // .si() is the expression inside, in SI units.
    // .to_rust_fn() performs Common Subexpression Elimination (CSE)
    // and emits a clean Rust function.
    let torque_code = dl_dtheta
        .si()
        .to_rust_fn("pendulum_torque", &["m", "l", "g", "theta"])?;
    println!("{torque_code}");

    // Also generate code for the kinetic energy
    println!("  --- Kinetic energy function ---\n");
    let ke_code = ke
        .si()
        .to_rust_fn("pendulum_kinetic_energy", &["m", "l", "theta_dot"])?;
    println!("{ke_code}");

    // And the spring potential energy
    println!("  --- Spring PE function ---\n");
    let spring_code = spring_pe
        .si()
        .to_rust_fn("spring_potential_energy", &["k", "x"])?;
    println!("{spring_code}");

    // ── Summary ────────────────────────────────────────────────────────
    println!("  The workflow:");
    println!("    1. Declare the symbols with quantities! (each with its kind)");
    println!("    2. Write physics formulas with dim! (compile-time safety)");
    println!("    3. Differentiate (the unit of the variable divides)");
    println!("    4. Substitute & evaluate (numerical answers, with units)");
    println!("    5. Generate Rust code (production deployment)");
    println!("  All with the compiler verifying dimensions at every step!");

    println!("\n✓ All done!");
    Ok(())
}
