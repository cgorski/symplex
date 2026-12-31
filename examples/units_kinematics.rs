//! Kinematics with compile-time dimensional analysis.
//!
//! Demonstrates: free fall, projectile motion, work-energy theorem.
//! `dim!` writes the formulas, `diff` and `integrate` divide and multiply by
//! the unit of the variable, and a value is put in with its unit.
//!
//! Run with: cargo run --example units_kinematics

use symplex::prelude::*;
use symplex::quantities::{unit::*, *};

fn main() -> Result<(), SymplexError> {
    println!("═══════════════════════════════════════════════════════════════");
    println!("   Symplex: Kinematics with Compile-Time Dimensional Analysis");
    println!("═══════════════════════════════════════════════════════════════\n");

    // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    // Section 1: Free Fall
    //   x(t) = ½gt², v(t) = dx/dt, a(t) = dv/dt
    // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    println!("── Free Fall ──");

    // Symbols that know what they measure
    let ctx = Context::new();
    quantities!(ctx; g: Acceleration, t: Time);

    // Position: x(t) = ½gt².  A formula that is no length does not compile.
    let x_t = dim!(ctx, Length: 1 / 2 * g * t ^ 2);
    println!("  x(t) = {}", x_t);

    // Velocity: v(t) = dx/dt.  A length by a time is a velocity: `of` names
    // the derivative, and the compiler checks the name.
    let v_t = Velocity::of(x_t.diff(&t));
    println!("  v(t) = dx/dt = {}", v_t);

    // Acceleration: a(t) = dv/dt
    let a_t = Acceleration::of(v_t.diff(&t));
    println!("  a(t) = dv/dt = {}", a_t);

    // Verify: acceleration should equal g (constant gravitational field)
    println!("  ✓ a(t) = {} (should be g)", a_t.si());

    // Numerical evaluation: x at t=3s with g=9.81 m/s²
    let meters_per_second_squared = METER / SECOND.pow::<2>();
    let g_earth = ctx.rational(981, 100) * meters_per_second_squared;
    let three_seconds = ctx.int(3) * SECOND;
    let x_num = x_t.subs(&g, &g_earth).subs(&t, &three_seconds);
    println!("  x(t=3, g=9.81) = {} (≈44.145 m)", x_num);

    // `eval_f64` makes a fast quantity of an exact one that has no symbols left
    let g_round = ctx.int(10) * meters_per_second_squared;
    let x_f64 = x_t.subs(&g, &g_round).subs(&t, &three_seconds).eval_f64()?;
    println!("  x(t=3, g=10)   = {:.2} (f64)", x_f64);

    // Using the physical constant for g:
    let g_const = STANDARD_GRAVITY.constant(&ctx);
    println!("  g₀ = {} (physical constant, exact)", g_const);

    // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    // Section 2: Projectile Motion
    //   x(t) = v₀·cos(θ)·t,  y(t) = v₀·sin(θ)·t - ½gt²
    //   vx = dx/dt,  vy = dy/dt
    // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    println!("\n── Projectile Motion ──");

    // g and t already declared above in the same context
    quantities!(ctx; v0: Velocity, theta: Angle);

    // Horizontal position: x(t) = v₀·cos(θ)·t
    let x_proj = dim!(ctx, Length: v0 * cos(theta) * t);
    println!("  x(t) = {}", x_proj);

    // Vertical position: y(t) = v₀·sin(θ)·t - ½gt²
    let y_proj = dim!(ctx, Length: v0 * sin(theta) * t - 1 / 2 * g * t ^ 2);
    println!("  y(t) = {}", y_proj);

    // Horizontal velocity: vx = dx/dt
    let vx = Velocity::of(x_proj.diff(&t));
    println!("  vx(t) = dx/dt = {}", vx);

    // Vertical velocity: vy = dy/dt
    let vy = Velocity::of(y_proj.diff(&t));
    println!("  vy(t) = dy/dt = {}", vy);

    // Vertical acceleration: ay = dvy/dt — should be -g
    let ay = Acceleration::of(vy.diff(&t));
    println!("  ay(t) = dvy/dt = {}", ay);
    println!("  ✓ vertical acceleration = {} (should be -g)", ay.si());

    // Substitute v0=20 m/s, θ=π/4, g=9.81 m/s² and evaluate at several times
    println!("\n  Trajectory (v₀=20 m/s, θ=π/4, g=9.81 m/s²):");
    let launch = |q: &Length, seconds: i64| {
        q.subs(&v0, &Velocity::of(ctx.int(20) * (METER / SECOND)))
            .subs(&theta, &(ctx.int(45) * DEGREE))
            .subs(&g, &g_earth)
            .subs(&t, &(ctx.int(seconds) * SECOND))
            .rewrite(|e| e.eval())
    };
    for seconds in [0, 1, 2, 3] {
        let (x, y) = (launch(&x_proj, seconds), launch(&y_proj, seconds));
        println!("    t={seconds}s: x = {}, y = {}", x, y);
    }

    // Quick f64 check at t=1
    let y_f64 = launch(&y_proj, 1).eval_f64()?;
    println!("    y(t=1) ≈ {:.4} (f64)", y_f64);

    // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    // Section 3: Work-Energy Theorem
    //   F = ma
    //   W = ∫F dx → Energy
    //   KE = ½mv²
    //   Conceptually: W = ΔKE
    // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    println!("\n── Work-Energy Theorem ──");

    quantities!(ctx; m: Mass, a: Acceleration, x: Length, v: Velocity);

    // F = ma — Mass × Acceleration → Force (compile-time verified!)
    let force = dim!(ctx, Force: m * a);
    println!("  F = m·a = {}", force);

    // Work: W = ∫F dx.  The integral multiplies by the unit of the variable.
    let work = Energy::of(force.integrate(&x));
    println!("  W = ∫F dx = {}", work);

    // Kinetic energy: KE = ½mv²
    let ke = dim!(ctx, Energy: 1 / 2 * m * v ^ 2);
    println!("  KE = ½mv² = {}", ke);

    // Differentiate KE w.r.t. velocity → Momentum (p = mv)
    let momentum = Momentum::of(ke.diff(&v));
    println!("  dKE/dv = p = {}", momentum);

    // Newton's second law: p = m·(v + a·t) grows by the force
    let later = dim!(ctx, Momentum: m * (v + a * t));
    let force_from_p = Force::of(later.diff(&t));
    println!("  dp/dt = F = {}", force_from_p);

    // Numerical: m=2kg moving at v=5m/s → KE = 25 J
    let ke_num = ke
        .subs(&m, &(ctx.int(2) * KILOGRAM))
        .subs(&v, &Velocity::of(ctx.int(5) * (METER / SECOND)));
    println!("\n  KE(m=2, v=5) = {} (should be 25 J)", ke_num);

    // Work = F·d = ma·d. With m=2, a=3, d=10 → W = 60 J
    let work_num = work
        .subs(&m, &(ctx.int(2) * KILOGRAM))
        .subs(&a, &(ctx.int(3) * meters_per_second_squared))
        .subs(&x, &(ctx.int(10) * METER));
    println!("  W(m=2, a=3, x=10) = {} (should be 60 J)", work_num);

    // Conceptual demonstration: W = ΔKE
    // If a 2kg object accelerates from 0 to v under force F=ma,
    // after distance d: v² = 2·a·d → KE = ½·m·2·a·d = m·a·d = W ✓
    println!("  ✓ Work-Energy Theorem: W = ΔKE (dimensions verified!)");

    println!("\n✓ All done!");
    Ok(())
}
