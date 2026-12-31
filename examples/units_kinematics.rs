//! Kinematics with compile-time dimensional analysis.
//!
//! Demonstrates: free fall, projectile motion, work-energy theorem.
//! Uses expr! for formulas, DiffWrt for typed calculus.
//!
//! Run with: cargo run --example units_kinematics

use symplex::prelude::*;
use symplex::quantities::{unit::*, *};

fn main() {
    println!("═══════════════════════════════════════════════════════════════");
    println!("   Symplex: Kinematics with Compile-Time Dimensional Analysis");
    println!("═══════════════════════════════════════════════════════════════\n");

    // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    // Section 1: Free Fall
    //   x(t) = ½gt², v(t) = dx/dt, a(t) = dv/dt
    //   Uses expr! for the formula, DiffWrt for typed derivatives.
    // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    println!("── Free Fall ──");

    // Declare raw Ex variables for use inside expr!
    let ctx = Context::new();
    symplex::syms!(ctx; g, t);

    // Typed variables for DiffWrt — the compiler tracks dimensions
    let t_var = Time::symbol(&ctx, "t").unwrap();

    // Position: x(t) = ½gt² — built ergonomically with expr!
    // from_ex wraps the raw expression in the Length type
    let x_t = Length::from_si(expr!(ctx, 1 / 2 * g * t ^ 2));
    println!("  x(t) = {}", x_t);

    // Velocity: v(t) = dx/dt — typed differentiation!
    // d(Length)/d(Time) → Velocity, verified at compile time
    let v_t: Velocity = Velocity::of(x_t.diff(&t_var));
    println!("  v(t) = dx/dt = {}", v_t);

    // Acceleration: a(t) = dv/dt
    // d(Velocity)/d(Time) → Acceleration, verified at compile time
    let a_t: Acceleration = Acceleration::of(v_t.diff(&t_var));
    println!("  a(t) = dv/dt = {}", a_t);

    // Verify: acceleration should equal g (constant gravitational field)
    println!("  ✓ a(t) = {} (should be g)", a_t.si());

    // Numerical evaluation: x at t=3s with g=9.81 m/s²
    let x_num = x_t.clone().rewrite(|e| {
        e.subs(&g, &ctx.rational(981, 100))
            .subs(&t, &ctx.int(3))
            .eval()
    });
    println!("  x(t=3, g=9.81) = {} (≈44.145 m)", x_num);

    // Also demonstrate eval_f64_with for quick numeric answers
    let x_f64 = x_t.si().eval_f64_with(&[(&g, 10), (&t, 3)]).unwrap();
    println!("  x(t=3, g=10)   = {:.2} m (f64)", x_f64);

    // Using the physical constant for g:
    let g_const = STANDARD_GRAVITY.constant(&ctx);
    println!("  g₀ = {} (physical constant, exact)", g_const);

    // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    // Section 2: Projectile Motion
    //   x(t) = v₀·cos(θ)·t,  y(t) = v₀·sin(θ)·t - ½gt²
    //   vx = dx/dt,  vy = dy/dt
    // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    println!("\n── Projectile Motion ──");

    // Raw variables for expr!
    symplex::syms!(ctx; v0, theta);
    // g and t already declared above in the same context

    // Horizontal position: x(t) = v₀·cos(θ)·t
    let x_proj = Length::from_si(expr!(ctx, v0 * cos(theta) * t));
    println!("  x(t) = {}", x_proj);

    // Vertical position: y(t) = v₀·sin(θ)·t - ½gt²
    let y_proj = Length::from_si(expr!(ctx, v0 * sin(theta) * t - 1 / 2 * g * t ^ 2));
    println!("  y(t) = {}", y_proj);

    // Horizontal velocity: vx = dx/dt (use raw diff + from_ex)
    let vx = Velocity::from_si(x_proj.si().diff(&t));
    println!("  vx(t) = dx/dt = {}", vx);

    // Vertical velocity: vy = dy/dt
    let vy = Velocity::from_si(y_proj.si().diff(&t));
    println!("  vy(t) = dy/dt = {}", vy);

    // Vertical acceleration: ay = dvy/dt — should be -g
    let ay = Acceleration::from_si(vy.si().diff(&t));
    println!("  ay(t) = dvy/dt = {}", ay);
    println!("  ✓ vertical acceleration = {} (should be -g)", ay.si());

    // Substitute v0=20 m/s, θ=π/4, g=9.81 m/s² and evaluate at several times
    println!("\n  Trajectory (v₀=20 m/s, θ=π/4, g=9.81 m/s²):");
    let pi_over_4 = &ctx.pi() / 4;
    let g_val = ctx.rational(981, 100);

    for t_val in [0, 1, 2, 3] {
        let x_val = x_proj.clone().rewrite(|e| {
            e.subs(&v0, &ctx.int(20))
                .subs(&theta, &pi_over_4)
                .subs(&g, &g_val)
                .subs(&t, &ctx.int(t_val))
                .eval()
        });

        let y_val = y_proj.clone().rewrite(|e| {
            e.subs(&v0, &ctx.int(20))
                .subs(&theta, &pi_over_4)
                .subs(&g, &g_val)
                .subs(&t, &ctx.int(t_val))
                .eval()
        });

        println!("    t={t_val}s: x = {}, y = {}", x_val, y_val);
    }

    // Quick f64 check at t=1
    let y_f64 = y_proj
        .rewrite(|e| {
            e.subs(&v0, &ctx.int(20))
                .subs(&theta, &pi_over_4)
                .subs(&g, &g_val)
                .subs(&t, &ctx.int(1))
        })
        .si()
        .eval_f64()
        .unwrap();
    println!("    y(t=1) ≈ {:.4} m (f64)", y_f64);

    // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    // Section 3: Work-Energy Theorem
    //   F = ma (named arithmetic, compile-time checked)
    //   W = ∫F dx → Energy
    //   KE = ½mv² using expr!
    //   Conceptually: W = ΔKE
    // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    println!("\n── Work-Energy Theorem ──");

    // Named typed variables — compile-time dimension checking
    let mass = Mass::symbol(&ctx, "m").unwrap();
    let accel = Acceleration::symbol(&ctx, "a").unwrap();

    // F = ma — Mass × Acceleration → Force (compile-time verified!)
    let force = symplex::dim!(ctx, Force: mass * accel);
    println!("  F = m·a = {}", force);

    // Work: W = ∫F dx → Energy (typed integration!)
    let x_var = Length::symbol(&ctx, "x").unwrap();
    let work: Energy = Energy::of(force.integrate(&x_var));
    println!("  W = ∫F dx = {}", work);

    // Kinetic energy: KE = ½mv² using expr!
    symplex::syms!(ctx; m, v);
    let ke = Energy::from_si(expr!(ctx, 1 / 2 * m * v ^ 2));
    println!("  KE = ½mv² = {}", ke);

    // Differentiate KE w.r.t. velocity → Momentum (p = mv)
    let v_var = Velocity::symbol(&ctx, "v").unwrap();
    let momentum: Momentum = Momentum::of(ke.diff(&v_var));
    println!("  dKE/dv = p = {}", momentum);

    // Differentiate momentum w.r.t. time → Force (Newton's 2nd law)
    let t_typed = Time::symbol(&ctx, "t").unwrap();
    let force_from_p: Force = Force::of(momentum.diff(&t_typed));
    println!("  dp/dt = F = {}", force_from_p);

    // Numerical: m=2kg moving at v=5m/s → KE = 25 J
    let ke_num = ke.rewrite(|e| e.subs(&m, &ctx.int(2)).subs(&v, &ctx.int(5)).eval());
    println!("\n  KE(m=2, v=5) = {} (should be 25 J)", ke_num);

    // Work = F·d = ma·d. With m=2, a=3, d=10 → W = 60 J
    let work_num = work
        .subs(&mass, &(ctx.int(2) * KILOGRAM))
        .subs(&accel, &Acceleration::from_si(ctx.int(3)))
        .subs(&x_var, &(ctx.int(10) * METER))
        .rewrite(|e| e.eval());
    println!("  W(m=2, a=3, x=10) = {} (should be 60 J)", work_num);

    // Conceptual demonstration: W = ΔKE
    // If a 2kg object accelerates from 0 to v under force F=ma,
    // after distance d: v² = 2·a·d → KE = ½·m·2·a·d = m·a·d = W ✓
    println!("  ✓ Work-Energy Theorem: W = ΔKE (dimensions verified!)");

    println!("\n✓ All done!");
}
