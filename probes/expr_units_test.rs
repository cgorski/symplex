//! Comprehensive demonstration of symplex units + expr! + calculus workflows.
//!
//! Three main patterns:
//!   1. `expr!` + `from_si()` — most ergonomic for complex formulas
//!   2. Named type arithmetic — compile-time dimension checking for simple products
//!   3. `diff` / `integrate` — calculus that divides and multiplies the units
//!
//! Run with: cargo run --example expr_units_test

use symplex::prelude::*;
use symplex::quantities::{unit::*, *};

fn main() {
    let _ctx = Context::new();
    println!("═══════════════════════════════════════════════════════════════");
    println!("   Symplex: expr! + Units + Calculus — Full Workflow Demo");
    println!("═══════════════════════════════════════════════════════════════\n");

    pattern_1_expr_and_from_si();
    pattern_2_named_arithmetic();
    pattern_3_typed_calculus();
    pattern_4_kinematics_chain();
    pattern_5_electrical_power();
    pattern_6_pendulum_lagrangian();
    pattern_7_spring_mass_damper();
    pattern_8_unit_conversions();
    pattern_9_compile_time_assertions();
    pattern_10_physical_constants();

    println!("═══════════════════════════════════════════════════════════════");
    println!("   Recommended Workflow Summary");
    println!("═══════════════════════════════════════════════════════════════");
    println!();
    println!("  a) expr! + from_si()        — MOST ERGONOMIC");
    println!("     Build complex formulas with natural math syntax.");
    println!("     Example: Energy::from_si(expr!(ctx, 1/2 * m * v^2))");
    println!();
    println!("  b) dim! macro arithmetic    — COMPILE-TIME CHECKED");
    println!("     Simple products with dimension-checked output type.");
    println!("     Example: let f = symplex::dim!(ctx, Force: m * a);");
    println!();
    println!("  c) diff / integrate — UNIQUE FEATURE");
    println!("     Typed calculus: the compiler verifies physical laws.");
    println!("     Example: let v = Velocity::of(position.diff(&t_var));");
    println!();
    println!("═══════════════════════════════════════════════════════════════");
    println!("   ✓ All 10 patterns demonstrated successfully!");
    println!("═══════════════════════════════════════════════════════════════");
}

// ─────────────────────────────────────────────────────────────────────────
// Pattern 1: Build with expr!, type with from_si()
//   The most ergonomic approach for complex symbolic expressions.
// ─────────────────────────────────────────────────────────────────────────
fn pattern_1_expr_and_from_si() {
    println!("── Pattern 1: expr! + from_si() ──");

    // Declare raw Ex variables for use inside expr!
    let ctx = Context::new();
    symplex::syms!(ctx; m, v, a, t, g, k, x);

    // Build complex expressions ergonomically with expr!, wrap with from_si()
    // from_si() takes the expression on trust; Energy::try_from_ex(&e)? checks it
    let ke = Energy::from_si(expr!(ctx, 1/2 * m * v^2));
    println!("  KE = ½mv² = {}", ke);

    let pe = Energy::from_si(expr!(ctx, m * g * x));
    println!("  PE = mgx  = {}", pe);

    // Constant gravity as an Acceleration
    let grav = Acceleration::from_si(expr!(ctx, g).clone());
    println!("  g = {}", grav);

    // Force = -dPE/dx (Hooke's law from spring PE)
    let spring_pe = Energy::from_si(expr!(ctx, 1/2 * k * x^2));
    let spring_force = Force::from_si(-spring_pe.si().diff(&x));
    println!("  F = -d(½kx²)/dx = {}", spring_force);

    // Substitute numerical values — dimension preserved!
    let ke_val = ke.clone()
        .rewrite(|e| e.subs(&m, &ctx.int(2))
        .subs(&v, &ctx.int(3))
        .eval());
    println!("  KE(m=2, v=3) = {}", ke_val);

    println!();
}

// ─────────────────────────────────────────────────────────────────────────
// Pattern 2: Named type arithmetic (compile-time dimension checking)
//   Best for simple products/quotients where the multiplication table
//   has a named result type.
// ─────────────────────────────────────────────────────────────────────────
fn pattern_2_named_arithmetic() {
    let ctx = Context::new();
    println!("── Pattern 2: Named Type Arithmetic ──");

    let mass = Mass::symbol(&ctx, "m").unwrap();
    let accel = Acceleration::symbol(&ctx, "a").unwrap();

    // Mass × Acceleration → Force (compile-time checked!)
    let force = symplex::dim!(ctx, Force: mass * accel);
    println!("  F = m·a = {}", force);

    // Force + Force → Force (same-type addition)
    let gravity = Force::symbol(&ctx, "F_g").unwrap();
    let total: Force = &force + &gravity;
    println!("  F_total = F + F_g = {}", total);

    // Scalar multiplication preserves dimension
    let doubled: Force = &force * 2;
    println!("  2F = {}", doubled);

    // Division: Force / Mass → Acceleration
    let a_back = symplex::dim!(ctx, Acceleration: force / mass);
    println!("  F/m = {}", a_back);

    // Negation preserves dimension
    let reaction: Force = -&force;
    println!("  -F = {}", reaction);

    // COMPILE-TIME ERROR if uncommented:
    // let bad = &mass + &force;  // ERROR: expected Mass, found Force

    println!();
}

// ─────────────────────────────────────────────────────────────────────────
// Pattern 3: Typed calculus with diff / integrate
//   The compiler verifies that differentiating Velocity w.r.t. Time
//   produces Acceleration. No manual type wrapping needed.
// ─────────────────────────────────────────────────────────────────────────
fn pattern_3_typed_calculus() {
    println!("── Pattern 3: Typed Calculus (diff / integrate) ──");

    let ctx = Context::new();
    symplex::syms!(ctx; a, t);

    // Create typed variables
    let t_var = Time::symbol(&ctx, "t").unwrap();

    // Build a position expression: x(t) = ½at²
    let position = Length::from_si(expr!(ctx, 1/2 * a * t^2));
    println!("  x(t) = {}", position);

    // Typed differentiation: d(Length)/d(Time) → Velocity
    let velocity: Velocity = Velocity::of(position.diff(&t_var));
    println!("  v(t) = dx/dt = {}", velocity);

    // Again: d(Velocity)/d(Time) → Acceleration
    let acceleration: Acceleration = Acceleration::of(velocity.diff(&t_var));
    println!("  a(t) = dv/dt = {}", acceleration);

    // Typed integration: ∫ Acceleration dt → Velocity
    let v_integrated: Velocity = Velocity::of(acceleration.integrate(&t_var));
    println!("  ∫a dt = {}", v_integrated);

    // ∫ Velocity dt → Length
    let x_integrated: Length = Length::of(velocity.integrate(&t_var));
    println!("  ∫v dt = {}", x_integrated);

    println!();
}

// ─────────────────────────────────────────────────────────────────────────
// Pattern 4: Full kinematics chain — position → velocity → acceleration
// ─────────────────────────────────────────────────────────────────────────
fn pattern_4_kinematics_chain() {
    println!("── Pattern 4: Kinematics Chain ──");

    let ctx = Context::new();
    symplex::syms!(ctx; g, t, v0, x0);

    // Free-fall: x(t) = x₀ + v₀t + ½gt²
    let position = Length::from_si(expr!(ctx, x0 + v0 * t + 1/2 * g * t^2));
    println!("  x(t) = {}", position);

    // v = dx/dt  (use untyped diff + from_si)
    let velocity = Velocity::from_si(position.si().diff(&t));
    println!("  v(t) = dx/dt = {}", velocity);

    // a = dv/dt
    let acceleration = Acceleration::from_si(velocity.si().diff(&t));
    println!("  a(t) = dv/dt = {}", acceleration);

    // Substitute: g=9.81, t=2, v0=5, x0=0
    let x_num = position.clone()
        .rewrite(|e| e.subs(&g, &ctx.rational(981, 100))
        .subs(&t, &ctx.int(2))
        .subs(&v0, &ctx.int(5))
        .subs(&x0, &ctx.int(0))
        .eval());
    println!("  x(g=9.81, t=2, v0=5, x0=0) = {}", x_num);

    println!();
}

// ─────────────────────────────────────────────────────────────────────────
// Pattern 5: Ohm's Law, Power, and dP/dI
// ─────────────────────────────────────────────────────────────────────────
fn pattern_5_electrical_power() {
    let ctx = Context::new();
    println!("── Pattern 5: Electrical — V=IR, P=IV, dP/dI ──");

    // Named typed variables
    let i_cur = Current::symbol(&ctx, "I").unwrap();
    let r = Resistance::symbol(&ctx, "R").unwrap();

    // V = IR (dim! macro: Current × Resistance → Voltage)
    let v = symplex::dim!(ctx, Voltage: i_cur * r);
    println!("  V = IR = {}", v);

    // P = IV (dim! macro: Current × Voltage → Power)
    let p = symplex::dim!(ctx, Power: i_cur * v);
    println!("  P = IV = {}", p);

    // Expand to see I²R form
    let p_expanded = p.clone().rewrite(|e| e.expand());
    println!("  P expanded = {}", p_expanded);

    // dP/dI using typed `diff`: Power / Current → Voltage
    let dp_di: Voltage = Voltage::of(p.diff(&i_cur));
    println!("  dP/dI = {} (should be 2IR = 2V)", dp_di);

    // Numerical check: I=3A, R=10Ω → P=90W, dP/dI=60V
    let i_ex = i_cur.si();
    let r_ex = r.si();
    let p_val = p.si().eval_f64_with(&[(i_ex, 3), (r_ex, 10)]);
    println!("  P(I=3, R=10) = {:?}", p_val);

    println!();
}

// ─────────────────────────────────────────────────────────────────────────
// Pattern 6: Pendulum Lagrangian — the full physics workflow
//   T = ½mL²θ̇²   V = mgL(1 - cos θ)   L = T - V
//   ∂L/∂θ̇ → angular momentum   ∂L/∂θ → torque
// ─────────────────────────────────────────────────────────────────────────
fn pattern_6_pendulum_lagrangian() {
    println!("── Pattern 6: Pendulum Lagrangian ──");

    // Raw vars for expr! — most ergonomic for complex formulas
    let ctx = Context::new();
    symplex::syms!(ctx; m, l, g, theta, theta_dot);

    // Typed variables for `diff`
    let theta_var = Angle::symbol(&ctx, "theta").unwrap();
    let theta_dot_var = AngularVelocity::symbol(&ctx, "theta_dot").unwrap();

    // ── Build energies with expr! ──
    let ke = Energy::from_si(expr!(ctx, 1/2 * m * l^2 * theta_dot^2));
    let pe = Energy::from_si(expr!(ctx, m * g * l * (1 - cos(theta))));
    println!("  T = {}", ke);
    println!("  V = {}", pe);

    // ── Lagrangian: Energy - Energy = Energy (dimension checked!) ──
    let lagrangian: Energy = &ke - &pe;
    println!("  L = T - V = {}", lagrangian);

    // ── ∂L/∂θ̇ = angular momentum (typed!) ──
    let dl_dthetadot: AngularMomentum = AngularMomentum::of(lagrangian.diff(&theta_dot_var));
    println!("  ∂L/∂θ̇ = {}", dl_dthetadot);

    // ── ∂L/∂θ = torque (typed!) ──
    let dl_dtheta: Torque = Torque::of(lagrangian.diff(&theta_var));
    println!("  ∂L/∂θ = {}", dl_dtheta);

    // ── Simplify preserves dimension ──
    let dl_dtheta_simplified = dl_dtheta.simplify();
    println!("  ∂L/∂θ simplified = {}", dl_dtheta_simplified);

    // ── Substitute and evaluate ──
    let torque_at = dl_dtheta_simplified
        .rewrite(|e| e.subs(&m, &ctx.int(1))
        .subs(&g, &ctx.rational(981, 100))
        .subs(&l, &ctx.rational(1, 2))
        .subs(&theta, &ctx.rational(1, 10))  // θ = 0.1 rad
        .eval());
    println!("  τ(m=1, g=9.81, l=0.5, θ=0.1) = {}", torque_at);

    // ── LaTeX output works on typed quantities ──
    let latex = ke.si().to_latex();
    println!("  KE in LaTeX: {}", latex);

    println!();
}

// ─────────────────────────────────────────────────────────────────────────
// Pattern 7: Spring-Mass-Damper — F = -kx - cv + F_ext
// ─────────────────────────────────────────────────────────────────────────
fn pattern_7_spring_mass_damper() {
    let ctx = Context::new();
    println!("── Pattern 7: Spring-Mass-Damper ──");

    // Use named types for the force equation
    let k = Stiffness::symbol(&ctx, "k").unwrap();
    let x = Length::symbol(&ctx, "x").unwrap();
    let c = Damping::symbol(&ctx, "c").unwrap();
    let v = Velocity::symbol(&ctx, "v").unwrap();

    // dim! macro: Stiffness × Length → Force, Damping × Velocity → Force
    let f_spring = symplex::dim!(ctx, Force: -(k * x));
    let f_damper = symplex::dim!(ctx, Force: -(c * v));
    let f_ext = Force::symbol(&ctx, "F_ext").unwrap();

    // Force + Force + Force → Force (same-type addition)
    let f_total: Force = &(&f_spring + &f_damper) + &f_ext;
    println!("  F = -kx - cv + F_ext = {}", f_total);

    // Newton's law: a = F/m
    let mass = Mass::symbol(&ctx, "m").unwrap();
    let accel = symplex::dim!(ctx, Acceleration: f_total / mass);
    println!("  a = F/m = {}", accel);

    // Expand to see full form
    let accel_expanded = accel.rewrite(|e| e.expand());
    println!("  a expanded = {}", accel_expanded);

    println!();
}

// ─────────────────────────────────────────────────────────────────────────
// Pattern 8: Unit conversions — constructors that normalize to SI
// ─────────────────────────────────────────────────────────────────────────
fn pattern_8_unit_conversions() {
    println!("── Pattern 8: Unit Conversions ──");

    let ctx = Context::new();
    symplex::syms!(ctx; val);

    // Length: 5 kilometers → meters
    let five = ctx.int(5);
    let distance = &five * KILOMETER;
    println!("  5 km = {}", distance.rewrite(|e| e.eval()));

    // Power: 120 horsepower → watts
    let hp_val = ctx.int(120);
    let power = &hp_val * HORSEPOWER;
    println!("  120 hp = {}", power.rewrite(|e| e.eval()));

    // Temperature: 100°C → kelvin
    let boiling = ctx.int(100);
    let temp = &boiling * CELSIUS;
    println!("  100°C = {}", temp.rewrite(|e| e.eval()));

    // Angle: 90 degrees → radians
    let right_angle = ctx.int(90);
    let angle = &right_angle * DEGREE;
    println!("  90° = {} rad", angle);

    // Pressure: 1 atmosphere → pascals
    let one = ctx.int(1);
    let atm = &one * ATMOSPHERE;
    println!("  1 atm = {}", atm.rewrite(|e| e.eval()));

    // Frequency: 3600 RPM → hertz
    let rpm_val = ctx.int(3600);
    let freq = (&rpm_val * RPM).to_frequency();
    println!("  3600 RPM = {}", freq.rewrite(|e| e.eval()));

    println!();
}

// ─────────────────────────────────────────────────────────────────────────
// Pattern 9: Compile-time formula verification
// ─────────────────────────────────────────────────────────────────────────

// These are verified at COMPILE TIME — wrong formulas won't compile!
// F = ma: Mass × Acceleration must equal Force
const _: Unit<kind::Force> = KILOGRAM.times(METER.per(SECOND.pow::<2>())).named();

// W = Fd: Force × Length must equal Energy
const _: Unit<kind::Energy> = NEWTON.times(METER).named();

// P = E/t: Energy / Time must equal Power
const _: Unit<kind::Power> = JOULE.per(SECOND).named();

// V = IR: Current × Resistance must equal Voltage
const _: Unit<kind::Voltage> = AMPERE.times(OHM).named();

// v = dx/dt: Length / Time must equal Velocity
const _: Unit<kind::Velocity> = METER.per(SECOND).named();

fn pattern_9_compile_time_assertions() {
    let ctx = Context::new();
    println!("── Pattern 9: Compile-Time Assertions ──");
    println!("  ✓ F = ma     (verified at compile time)");
    println!("  ✓ W = Fd     (verified at compile time)");
    println!("  ✓ P = E/t    (verified at compile time)");
    println!("  ✓ V = IR     (verified at compile time)");
    println!("  ✓ v = dx/dt  (verified at compile time)");

    // Runtime dim! checkpoint
    let m = Mass::symbol(&ctx, "m").unwrap();
    let a = Acceleration::symbol(&ctx, "a").unwrap();
    let f = symplex::dim!(ctx, Force: m * a);
    println!("  ✓ dim!(ctx, Force: m*a) = {}", f);

    println!();
}

fn pattern_10_physical_constants() {
    println!("── Pattern 10: Physical Constants ──");

    use symplex::quantities::unit::*;

    let ctx = Context::new();

    let c = SPEED_OF_LIGHT.constant(&ctx);
    let m = Mass::symbol(&ctx, "m").unwrap();
    let energy = symplex::dim!(ctx, Energy: m * c * c);

    // Symbolic display
    println!("  E = mc² = {}", energy);
    assert!(format!("{}", energy.si()).contains("c"),
        "Should display with 'c', not numeric value");

    // Exact evaluation
    let val = energy.subs(&m, &(ctx.int(1) * KILOGRAM)).si().eval_f64().unwrap();
    assert!((val - 8.987551787e16).abs() / val < 1e-8);
    println!("  E(m=1) = {:.3e} J ✓", val);

    // Derivative of constant is zero
    symplex::syms!(ctx; x);
    assert_eq!(format!("{}", c.si().diff(&x)), "0");
    println!("  d/dx(c) = 0 ✓");

    println!();
}
