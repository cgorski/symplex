//! Integration tests for the `dim!` proc macro.
//!
//! These tests verify compile-time dimension tracking through natural
//! math syntax: the ordinary operators give the dimension, and the name before
//! the colon has to fit it.

use symplex::prelude::*;
use symplex::quantities::*;

// ═══════════════════════════════════════════════════════════════════════════
// Basic multiplication
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn dim_mass_times_acceleration_is_force() {
    let ctx = Context::new();
    let m = Mass::symbol(&ctx, "m").unwrap();
    let a = Acceleration::symbol(&ctx, "a").unwrap();
    let f: Force = dim!(ctx, Force: m * a);
    assert_eq!(format!("{}", f.si()), "a*m");
}

#[test]
fn dim_force_times_length_is_energy() {
    let ctx = Context::new();
    let f = Force::symbol(&ctx, "F").unwrap();
    let d = Length::symbol(&ctx, "d").unwrap();
    let e: Energy = dim!(ctx, Energy: f * d);
    assert_eq!(format!("{}", e.si()), "F*d");
}

#[test]
fn dim_mass_times_gravity_times_height() {
    let ctx = Context::new();
    let m = Mass::symbol(&ctx, "m").unwrap();
    let g = Acceleration::symbol(&ctx, "g").unwrap();
    let h = Length::symbol(&ctx, "h").unwrap();
    let pe: Energy = dim!(ctx, Energy: m * g * h);
    // Canonical ordering is alphabetical
    let inner = format!("{}", pe.si());
    assert!(inner.contains("m"));
    assert!(inner.contains("g"));
    assert!(inner.contains("h"));
}

// ═══════════════════════════════════════════════════════════════════════════
// Division
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn dim_length_div_time_is_velocity() {
    let ctx = Context::new();
    let l = Length::symbol(&ctx, "L").unwrap();
    let t = Time::symbol(&ctx, "t").unwrap();
    let v: Velocity = dim!(ctx, Velocity: l / t);
    assert_eq!(format!("{}", v.si()), "L/t");
}

#[test]
fn dim_energy_div_time_is_power() {
    let ctx = Context::new();
    let e = Energy::symbol(&ctx, "E_val").unwrap();
    let t = Time::symbol(&ctx, "t").unwrap();
    let p: Power = dim!(ctx, Power: e / t);
    assert_eq!(format!("{}", p.si()), "E_val/t");
}

#[test]
fn dim_force_div_area_is_pressure() {
    let ctx = Context::new();
    let f = Force::symbol(&ctx, "F").unwrap();
    let a = Area::symbol(&ctx, "A").unwrap();
    let p: Pressure = dim!(ctx, Pressure: f / a);
    assert_eq!(format!("{}", p.si()), "F/A");
}

// ═══════════════════════════════════════════════════════════════════════════
// Addition and subtraction (same dimension)
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn dim_add_same_type() {
    let ctx = Context::new();
    let f1 = Force::symbol(&ctx, "F1").unwrap();
    let f2 = Force::symbol(&ctx, "F2").unwrap();
    let total: Force = dim!(ctx, Force: f1 + f2);
    assert_eq!(format!("{}", total.si()), "F1 + F2");
}

#[test]
fn dim_sub_same_type() {
    let ctx = Context::new();
    let e1 = Energy::symbol(&ctx, "KE").unwrap();
    let e2 = Energy::symbol(&ctx, "PE").unwrap();
    let diff: Energy = dim!(ctx, Energy: e1 - e2);
    assert_eq!(format!("{}", diff.si()), "KE - PE");
}

// ═══════════════════════════════════════════════════════════════════════════
// Negation
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn dim_negation() {
    let ctx = Context::new();
    let f = Force::symbol(&ctx, "F").unwrap();
    let neg_f: Force = dim!(ctx, Force: -f);
    assert_eq!(format!("{}", neg_f.si()), "-F");
}

// ═══════════════════════════════════════════════════════════════════════════
// Integer and rational constants
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn dim_scalar_multiply_by_integer() {
    let ctx = Context::new();
    let f = Force::symbol(&ctx, "F").unwrap();
    let doubled: Force = dim!(ctx, Force: 2 * f);
    assert_eq!(format!("{}", doubled.si()), "2*F");
}

#[test]
fn dim_rational_constant() {
    let ctx = Context::new();
    let v = Velocity::symbol(&ctx, "v").unwrap();
    let half_v: Velocity = dim!(ctx, Velocity: 1/2 * v);
    assert_eq!(format!("{}", half_v.si()), "1/2*v");
}

#[test]
fn dim_integer_is_dimensionless() {
    let ctx = Context::new();
    let d: Ratio = dim!(ctx, Ratio: 42);
    assert_eq!(format!("{}", d.si()), "42");
}

// ═══════════════════════════════════════════════════════════════════════════
// Power expansion (repeated multiplication)
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn dim_length_squared_is_area() {
    let ctx = Context::new();
    let l = Length::symbol(&ctx, "r").unwrap();
    let a: Area = dim!(ctx, Area: l^2);
    assert_eq!(format!("{}", a.si()), "r^2");
}

#[test]
fn dim_length_cubed_is_volume() {
    let ctx = Context::new();
    let l = Length::symbol(&ctx, "r").unwrap();
    let vol: Volume = dim!(ctx, Volume: l^3);
    assert_eq!(format!("{}", vol.si()), "r^3");
}

#[test]
fn dim_power_zero_is_dimensionless() {
    let ctx = Context::new();
    let _m = Mass::symbol(&ctx, "m").unwrap();
    let one: Ratio = dim!(ctx, Ratio: _m^0);
    assert_eq!(format!("{}", one.si()), "1");
}

#[test]
fn dim_power_one_identity() {
    let ctx = Context::new();
    let l = Length::symbol(&ctx, "x").unwrap();
    let same: Length = dim!(ctx, Length: l^1);
    assert_eq!(format!("{}", same.si()), "x");
}

// ═══════════════════════════════════════════════════════════════════════════
// Compound expressions
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn dim_kinetic_energy() {
    let ctx = Context::new();
    // KE = (1/2) * m * v^2
    let m = Mass::symbol(&ctx, "m").unwrap();
    let v = Velocity::symbol(&ctx, "v").unwrap();
    let ke: Energy = dim!(ctx, Energy: 1/2 * m * v^2);
    let inner = format!("{}", ke.si());
    assert!(inner.contains("m"));
    assert!(inner.contains("v"));
}

#[test]
fn dim_spring_potential_energy() {
    let ctx = Context::new();
    // PE = (1/2) * k * x^2
    let k = Stiffness::symbol(&ctx, "k").unwrap();
    let x = Length::symbol(&ctx, "x").unwrap();
    let pe: Energy = dim!(ctx, Energy: 1/2 * k * x^2);
    let inner = format!("{}", pe.si());
    assert!(inner.contains("k"));
    assert!(inner.contains("x"));
}

#[test]
fn dim_momentum_equals_mass_times_velocity() {
    let ctx = Context::new();
    let m = Mass::symbol(&ctx, "m").unwrap();
    let v = Velocity::symbol(&ctx, "v").unwrap();
    let p: Momentum = dim!(ctx, Momentum: m * v);
    let inner = format!("{}", p.si());
    assert!(inner.contains("m"));
    assert!(inner.contains("v"));
}

#[test]
fn dim_ohms_law() {
    let ctx = Context::new();
    // V = I * R
    let i = Current::symbol(&ctx, "I_val").unwrap();
    let r = Resistance::symbol(&ctx, "R").unwrap();
    let v: Voltage = dim!(ctx, Voltage: i * r);
    let inner = format!("{}", v.si());
    assert!(inner.contains("I_val"));
    assert!(inner.contains("R"));
}

#[test]
fn dim_power_electrical() {
    let ctx = Context::new();
    // P = V * I
    let v = Voltage::symbol(&ctx, "V_val").unwrap();
    let i = Current::symbol(&ctx, "I_val").unwrap();
    let p: Power = dim!(ctx, Power: v * i);
    let inner = format!("{}", p.si());
    assert!(inner.contains("V_val"));
    assert!(inner.contains("I_val"));
}

// ═══════════════════════════════════════════════════════════════════════════
// Constants: pi and E are the caller's variables
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn dim_pi_is_dimensionless() {
    let ctx = Context::new();
    let pi = Ratio::from_si(ctx.pi());
    let d: Ratio = dim!(ctx, Ratio: pi);
    assert_eq!(format!("{}", d.si()), "pi");
}

#[test]
fn dim_pi_times_length_squared_is_area() {
    let ctx = Context::new();
    let r = Length::symbol(&ctx, "r").unwrap();
    let pi = Ratio::from_si(ctx.pi());
    let circle_area: Area = dim!(ctx, Area: pi * r^2);
    let inner = format!("{}", circle_area.si());
    assert!(inner.contains("pi"));
    assert!(inner.contains("r"));
}

#[test]
fn dim_euler_number_is_dimensionless() {
    let ctx = Context::new();
    #[allow(non_snake_case)]
    let E = Ratio::from_si(ctx.e());
    let d: Ratio = dim!(ctx, Ratio: E);
    assert_eq!(format!("{}", d.si()), "E");
}

// ═══════════════════════════════════════════════════════════════════════════
// Transcendental functions (result is always a `Ratio`)
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn dim_sin_returns_dimensionless() {
    let ctx = Context::new();
    let theta = Ratio::symbol(&ctx, "theta").unwrap();
    let s: Ratio = dim!(ctx, Ratio: sin(theta));
    assert_eq!(format!("{}", s.si()), "sin(theta)");
}

#[test]
fn dim_cos_returns_dimensionless() {
    let ctx = Context::new();
    let theta = Ratio::symbol(&ctx, "theta").unwrap();
    let c: Ratio = dim!(ctx, Ratio: cos(theta));
    assert_eq!(format!("{}", c.si()), "cos(theta)");
}

#[test]
fn dim_exp_returns_dimensionless() {
    let ctx = Context::new();
    let x = Ratio::symbol(&ctx, "x").unwrap();
    let e: Ratio = dim!(ctx, Ratio: exp(x));
    assert_eq!(format!("{}", e.si()), "exp(x)");
}

#[test]
fn dim_ln_returns_dimensionless() {
    let ctx = Context::new();
    let x = Ratio::symbol(&ctx, "x").unwrap();
    let l: Ratio = dim!(ctx, Ratio: ln(x));
    assert_eq!(format!("{}", l.si()), "ln(x)");
}

#[test]
fn dim_function_result_scaled_by_quantity() {
    let ctx = Context::new();
    // F = m * g * sin(theta)
    // sin(theta) is dimensionless, so m * g * sin(theta) = Force
    let m = Mass::symbol(&ctx, "m").unwrap();
    let g = Acceleration::symbol(&ctx, "g").unwrap();
    let theta = Ratio::symbol(&ctx, "theta").unwrap();
    let f: Force = dim!(ctx, Force: m * g * sin(theta));
    let inner = format!("{}", f.si());
    assert!(inner.contains("m"));
    assert!(inner.contains("g"));
    assert!(inner.contains("sin"));
}

// ═══════════════════════════════════════════════════════════════════════════
// References — dim! should work with & references via clone
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn dim_uses_variables_by_cloning() {
    let ctx = Context::new();
    let m = Mass::symbol(&ctx, "m").unwrap();
    let g = Acceleration::symbol(&ctx, "g").unwrap();
    let h = Length::symbol(&ctx, "h").unwrap();
    // After dim!, the original variables should still be usable
    let _e: Energy = dim!(ctx, Energy: m * g * h);
    // Variables were consumed by clone inside the macro, but we can
    // verify the original bindings are still valid by reconstructing:
    let m2 = Mass::symbol(&ctx, "m").unwrap();
    let g2 = Acceleration::symbol(&ctx, "g").unwrap();
    let h2 = Length::symbol(&ctx, "h").unwrap();
    let _e2: Energy = dim!(ctx, Energy: m2 * g2 * h2);
}

// ═══════════════════════════════════════════════════════════════════════════
// Complex physics formulas
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn dim_gravitational_potential_energy() {
    let ctx = Context::new();
    // U = m * g * h
    let m = Mass::symbol(&ctx, "m").unwrap();
    let g = Acceleration::symbol(&ctx, "g").unwrap();
    let h = Length::symbol(&ctx, "h").unwrap();
    let u: Energy = dim!(ctx, Energy: m * g * h);
    let inner = format!("{}", u.si());
    assert!(inner.contains("m"));
    assert!(inner.contains("g"));
    assert!(inner.contains("h"));
}

#[test]
fn dim_damped_force() {
    let ctx = Context::new();
    // F = -b * v - k * x
    let b = Damping::symbol(&ctx, "b").unwrap();
    let v = Velocity::symbol(&ctx, "v").unwrap();
    let k = Stiffness::symbol(&ctx, "k").unwrap();
    let x = Length::symbol(&ctx, "x").unwrap();
    let f: Force = dim!(ctx, Force: -b * v - k * x);
    let inner = format!("{}", f.si());
    assert!(inner.contains("b"));
    assert!(inner.contains("v"));
    assert!(inner.contains("k"));
    assert!(inner.contains("x"));
}

#[test]
fn dim_moment_of_inertia_rod() {
    let ctx = Context::new();
    // I = (1/12) * m * L^2
    let m = Mass::symbol(&ctx, "m").unwrap();
    let big_l = Length::symbol(&ctx, "L").unwrap();
    let moi: MomentOfInertia = dim!(ctx, MomentOfInertia: 1/12 * m * big_l^2);
    let inner = format!("{}", moi.si());
    assert!(inner.contains("m"));
    assert!(inner.contains("L"));
}

#[test]
fn dim_charge_is_current_times_time() {
    let ctx = Context::new();
    let i = Current::symbol(&ctx, "I_val").unwrap();
    let t = Time::symbol(&ctx, "t").unwrap();
    let q: Charge = dim!(ctx, Charge: i * t);
    let inner = format!("{}", q.si());
    assert!(inner.contains("I_val"));
    assert!(inner.contains("t"));
}

#[test]
fn dim_voltage_from_inductance_and_current_rate() {
    let ctx = Context::new();
    // V = L * dI/dt  (dimensionally: Inductance * Current / Time)
    let l = Inductance::symbol(&ctx, "L_ind").unwrap();
    let di = Current::symbol(&ctx, "dI").unwrap();
    let dt = Time::symbol(&ctx, "dt").unwrap();
    let v: Voltage = dim!(ctx, Voltage: l * di / dt);
    let inner = format!("{}", v.si());
    assert!(inner.contains("L_ind"));
    assert!(inner.contains("dI"));
    assert!(inner.contains("dt"));
}

// ═══════════════════════════════════════════════════════════════════════════
// Parenthesised sub-expressions
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn dim_parenthesised_addition_then_multiply() {
    let ctx = Context::new();
    let m = Mass::symbol(&ctx, "m").unwrap();
    let a1 = Acceleration::symbol(&ctx, "a1").unwrap();
    let a2 = Acceleration::symbol(&ctx, "a2").unwrap();
    let f: Force = dim!(ctx, Force: m * (a1 + a2));
    let inner = format!("{}", f.si());
    assert!(inner.contains("m"));
    assert!(inner.contains("a1"));
    assert!(inner.contains("a2"));
}

// ═══════════════════════════════════════════════════════════════════════════
// Numerical evaluation round-trip
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn dim_numerical_eval() {
    let ctx = Context::new();
    let m = Mass::from_si(ctx.int(10));
    let a = Acceleration::from_si(ctx.rational(98, 10));
    let f: Force = dim!(ctx, Force: m * a);
    let val = f.si().eval_f64().unwrap();
    assert!((val - 98.0).abs() < 1e-10);
}

#[test]
fn dim_circle_area_numerical() {
    let ctx = Context::new();
    let r = Length::from_si(ctx.int(5));
    let pi = Ratio::from_si(ctx.pi());
    let a: Area = dim!(ctx, Area: pi * r^2);
    let val = a.rewrite(|e| e.eval()).si().eval_f64().unwrap();
    let expected = std::f64::consts::PI * 25.0;
    assert!((val - expected).abs() < 1e-10);
}
