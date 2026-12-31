//! Exact quantities: derivatives, integrals and the round trip of both,
//! numbers through `dim!`, `from_si`, and operations that keep the dimension.
//! Written for `symplex::units`, moved to `symplex::quantities` in 0.65.

use symplex::prelude::*;
use symplex::quantities::{unit::*, *};

// ═══════════════════════════════════════════════════════════════════════════
// Section 1: derivatives
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn diff_length_wrt_time_is_velocity() {
    let ctx = Context::new();
    symplex::syms!(ctx; a, t);
    let x = Length::from_si(expr!(ctx, a * t));
    let t_var = Time::symbol(&ctx, "t").unwrap();
    let v: Velocity = Velocity::of(x.diff(&t_var));
    assert_eq!(format!("{}", v.si()), "a");
}

#[test]
fn diff_velocity_wrt_time_is_acceleration() {
    let ctx = Context::new();
    symplex::syms!(ctx; a, t);
    let v = Velocity::from_si(expr!(ctx, a * t));
    let t_var = Time::symbol(&ctx, "t").unwrap();
    let acc: Acceleration = Acceleration::of(v.diff(&t_var));
    assert_eq!(format!("{}", acc.si()), "a");
}

#[test]
fn diff_angle_wrt_time_is_angular_velocity() {
    let ctx = Context::new();
    symplex::syms!(ctx; w, t);
    let theta = Angle::from_si(expr!(ctx, w * t));
    let t_var = Time::symbol(&ctx, "t").unwrap();
    let omega: AngularVelocity = AngularVelocity::radians(theta.diff(&t_var));
    assert_eq!(format!("{}", omega.si()), "w");
}

#[test]
fn diff_angular_velocity_wrt_time_is_angular_acceleration() {
    let ctx = Context::new();
    symplex::syms!(ctx; a, t);
    let omega = AngularVelocity::from_si(expr!(ctx, a * t));
    let t_var = Time::symbol(&ctx, "t").unwrap();
    let alpha: AngularAcceleration = AngularAcceleration::radians(omega.diff(&t_var));
    assert_eq!(format!("{}", alpha.si()), "a");
}

#[test]
fn diff_energy_wrt_time_is_power() {
    let ctx = Context::new();
    symplex::syms!(ctx; p, t);
    let e = Energy::from_si(expr!(ctx, p * t));
    let t_var = Time::symbol(&ctx, "t").unwrap();
    let pwr: Power = Power::of(e.diff(&t_var));
    assert_eq!(format!("{}", pwr.si()), "p");
}

#[test]
fn diff_momentum_wrt_time_is_force() {
    let ctx = Context::new();
    symplex::syms!(ctx; f, t);
    let p = Momentum::from_si(expr!(ctx, f * t));
    let t_var = Time::symbol(&ctx, "t").unwrap();
    let force: Force = Force::of(p.diff(&t_var));
    assert_eq!(format!("{}", force.si()), "f");
}

#[test]
fn diff_angular_momentum_wrt_time_is_torque() {
    let ctx = Context::new();
    symplex::syms!(ctx; tau, t);
    let l = AngularMomentum::from_si(expr!(ctx, tau * t));
    let t_var = Time::symbol(&ctx, "t").unwrap();
    let torque: Torque = Torque::of(l.diff(&t_var));
    assert_eq!(format!("{}", torque.si()), "tau");
}

#[test]
fn diff_charge_wrt_time_is_current() {
    let ctx = Context::new();
    symplex::syms!(ctx; i, t);
    let q = Charge::from_si(expr!(ctx, i * t));
    let t_var = Time::symbol(&ctx, "t").unwrap();
    let current: Current = Current::of(q.diff(&t_var));
    assert_eq!(current.si(), &ctx.symbol("i"));
}

#[test]
fn diff_magnetic_flux_wrt_time_is_voltage() {
    let ctx = Context::new();
    symplex::syms!(ctx; v, t);
    let phi = MagneticFlux::from_si(expr!(ctx, v * t));
    let t_var = Time::symbol(&ctx, "t").unwrap();
    let voltage: Voltage = Voltage::of(phi.diff(&t_var));
    assert_eq!(format!("{}", voltage.si()), "v");
}

#[test]
fn diff_energy_wrt_length_is_force() {
    let ctx = Context::new();
    symplex::syms!(ctx; f, x);
    let e = Energy::from_si(expr!(ctx, f * x));
    let x_var = Length::symbol(&ctx, "x").unwrap();
    let force: Force = Force::of(e.diff(&x_var));
    assert_eq!(format!("{}", force.si()), "f");
}

#[test]
fn diff_energy_wrt_angle_is_torque() {
    let ctx = Context::new();
    symplex::syms!(ctx; tau, theta);
    let e = Energy::from_si(expr!(ctx, tau * theta));
    let th_var = Angle::symbol(&ctx, "theta").unwrap();
    let torque: Torque = Torque::of(e.diff(&th_var));
    assert_eq!(format!("{}", torque.si()), "tau");
}

#[test]
fn diff_energy_wrt_velocity_is_momentum() {
    let ctx = Context::new();
    symplex::syms!(ctx; p, v);
    let e = Energy::from_si(expr!(ctx, p * v));
    let v_var = Velocity::symbol(&ctx, "v").unwrap();
    let mom: Momentum = Momentum::of(e.diff(&v_var));
    assert_eq!(format!("{}", mom.si()), "p");
}

#[test]
fn diff_energy_wrt_angular_velocity_is_angular_momentum() {
    let ctx = Context::new();
    symplex::syms!(ctx; l, w);
    let e = Energy::from_si(expr!(ctx, l * w));
    let w_var = AngularVelocity::symbol(&ctx, "w").unwrap();
    let am: AngularMomentum = AngularMomentum::of(e.diff(&w_var));
    assert_eq!(format!("{}", am.si()), "l");
}

#[test]
fn diff_power_wrt_current_is_voltage() {
    let ctx = Context::new();
    symplex::syms!(ctx; v, i);
    let p = Power::from_si(expr!(ctx, v * i));
    let i_var = Current::symbol(&ctx, "i").unwrap();
    let voltage: Voltage = Voltage::of(p.diff(&i_var));
    assert_eq!(format!("{}", voltage.si()), "v");
}

#[test]
fn diff_power_wrt_voltage_is_current() {
    let ctx = Context::new();
    symplex::syms!(ctx; i, v);
    let p = Power::from_si(expr!(ctx, i * v));
    let v_var = Voltage::symbol(&ctx, "v").unwrap();
    let current: Current = Current::of(p.diff(&v_var));
    assert_eq!(current.si(), &ctx.symbol("i"));
}

#[test]
fn diff_momentum_wrt_length_is_damping() {
    let ctx = Context::new();
    symplex::syms!(ctx; k, x);
    let p = Momentum::from_si(expr!(ctx, k * x));
    let x_var = Length::symbol(&ctx, "x").unwrap();
    let damping: Damping = Damping::of(p.diff(&x_var));
    assert_eq!(format!("{}", damping.si()), "k");
}

#[test]
fn diff_force_wrt_length_is_stiffness() {
    let ctx = Context::new();
    symplex::syms!(ctx; k, x);
    let f = Force::from_si(expr!(ctx, k * x));
    let x_var = Length::symbol(&ctx, "x").unwrap();
    let stiffness: Stiffness = Stiffness::of(f.diff(&x_var));
    assert_eq!(format!("{}", stiffness.si()), "k");
}

// ═══════════════════════════════════════════════════════════════════════════
// Section 2: integrals
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn int_velocity_wrt_time_is_length() {
    let ctx = Context::new();
    symplex::syms!(ctx; v, t);
    let vel = Velocity::from_si(expr!(ctx, v).clone());
    let t_var = Time::symbol(&ctx, "t").unwrap();
    let x: Length = Length::of(vel.integrate(&t_var));
    assert_eq!(format!("{}", x.si()), "t*v");
}

#[test]
fn int_acceleration_wrt_time_is_velocity() {
    let ctx = Context::new();
    symplex::syms!(ctx; a, t);
    let acc = Acceleration::from_si(expr!(ctx, a).clone());
    let t_var = Time::symbol(&ctx, "t").unwrap();
    let v: Velocity = Velocity::of(acc.integrate(&t_var));
    assert_eq!(format!("{}", v.si()), "a*t");
}

#[test]
fn int_angular_velocity_wrt_time_is_angle() {
    let ctx = Context::new();
    symplex::syms!(ctx; w, t);
    let omega = AngularVelocity::from_si(expr!(ctx, w).clone());
    let t_var = Time::symbol(&ctx, "t").unwrap();
    let theta: Angle = Angle::of(omega.integrate(&t_var));
    assert_eq!(format!("{}", theta.si()), "t*w");
}

#[test]
fn int_angular_acceleration_wrt_time_is_angular_velocity() {
    let ctx = Context::new();
    symplex::syms!(ctx; a, t);
    let alpha = AngularAcceleration::from_si(expr!(ctx, a).clone());
    let t_var = Time::symbol(&ctx, "t").unwrap();
    let omega: AngularVelocity = AngularVelocity::radians(alpha.integrate(&t_var));
    assert_eq!(format!("{}", omega.si()), "a*t");
}

#[test]
fn int_power_wrt_time_is_energy() {
    let ctx = Context::new();
    symplex::syms!(ctx; p, t);
    let pwr = Power::from_si(expr!(ctx, p).clone());
    let t_var = Time::symbol(&ctx, "t").unwrap();
    let e: Energy = Energy::of(pwr.integrate(&t_var));
    assert_eq!(format!("{}", e.si()), "p*t");
}

#[test]
fn int_force_wrt_time_is_momentum() {
    let ctx = Context::new();
    symplex::syms!(ctx; f, t);
    let force = Force::from_si(expr!(ctx, f).clone());
    let t_var = Time::symbol(&ctx, "t").unwrap();
    let p: Momentum = Momentum::of(force.integrate(&t_var));
    assert_eq!(format!("{}", p.si()), "f*t");
}

#[test]
fn int_torque_wrt_time_is_angular_momentum() {
    let ctx = Context::new();
    symplex::syms!(ctx; tau, t);
    let torque = Torque::from_si(expr!(ctx, tau).clone());
    let t_var = Time::symbol(&ctx, "t").unwrap();
    let l: AngularMomentum = AngularMomentum::of(torque.integrate(&t_var));
    assert_eq!(format!("{}", l.si()), "t*tau");
}

#[test]
fn int_current_wrt_time_is_charge() {
    let ctx = Context::new();
    symplex::syms!(ctx; i, t);
    let cur = Current::from_si(expr!(ctx, i).clone());
    let t_var = Time::symbol(&ctx, "t").unwrap();
    let q: Charge = Charge::of(cur.integrate(&t_var));
    assert_eq!(q.si(), &(ctx.symbol("i") * ctx.symbol("t")));
}

#[test]
fn int_voltage_wrt_time_is_magnetic_flux() {
    let ctx = Context::new();
    symplex::syms!(ctx; v, t);
    let volt = Voltage::from_si(expr!(ctx, v).clone());
    let t_var = Time::symbol(&ctx, "t").unwrap();
    let phi: MagneticFlux = MagneticFlux::of(volt.integrate(&t_var));
    assert_eq!(format!("{}", phi.si()), "t*v");
}

#[test]
fn int_force_wrt_length_is_energy() {
    let ctx = Context::new();
    symplex::syms!(ctx; f, x);
    let force = Force::from_si(expr!(ctx, f).clone());
    let x_var = Length::symbol(&ctx, "x").unwrap();
    let e: Energy = Energy::of(force.integrate(&x_var));
    assert_eq!(format!("{}", e.si()), "f*x");
}

#[test]
fn int_stiffness_wrt_length_is_force() {
    let ctx = Context::new();
    symplex::syms!(ctx; k, x);
    let stiff = Stiffness::from_si(expr!(ctx, k).clone());
    let x_var = Length::symbol(&ctx, "x").unwrap();
    let f: Force = Force::of(stiff.integrate(&x_var));
    assert_eq!(format!("{}", f.si()), "k*x");
}

#[test]
fn int_momentum_wrt_velocity_is_energy() {
    let ctx = Context::new();
    symplex::syms!(ctx; p, v);
    let mom = Momentum::from_si(expr!(ctx, p).clone());
    let v_var = Velocity::symbol(&ctx, "v").unwrap();
    let e: Energy = Energy::of(mom.integrate(&v_var));
    assert_eq!(format!("{}", e.si()), "p*v");
}

#[test]
fn int_angular_momentum_wrt_angular_velocity_is_energy() {
    let ctx = Context::new();
    symplex::syms!(ctx; l, w);
    let am = AngularMomentum::from_si(expr!(ctx, l).clone());
    let w_var = AngularVelocity::symbol(&ctx, "w").unwrap();
    let e: Energy = Energy::of(am.integrate(&w_var));
    assert_eq!(format!("{}", e.si()), "l*w");
}

// ═══════════════════════════════════════════════════════════════════════════
// Section 3: FTC Round-trips (~5 tests)
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn ftc_acceleration_through_velocity() {
    let ctx = Context::new();
    symplex::syms!(ctx; a, t);
    let accel = Acceleration::from_si(expr!(ctx, a).clone());
    let t_var = Time::symbol(&ctx, "t").unwrap();
    let vel: Velocity = Velocity::of(accel.integrate(&t_var));
    let accel_back: Acceleration = Acceleration::of(vel.diff(&t_var));
    assert_eq!(format!("{}", accel_back.si()), "a");
}

#[test]
fn ftc_force_through_momentum() {
    let ctx = Context::new();
    symplex::syms!(ctx; f, t);
    let force = Force::from_si(expr!(ctx, f).clone());
    let t_var = Time::symbol(&ctx, "t").unwrap();
    let mom: Momentum = Momentum::of(force.integrate(&t_var));
    let force_back: Force = Force::of(mom.diff(&t_var));
    assert_eq!(format!("{}", force_back.si()), "f");
}

#[test]
fn ftc_power_through_energy() {
    let ctx = Context::new();
    symplex::syms!(ctx; p, t);
    let pwr = Power::from_si(expr!(ctx, p).clone());
    let t_var = Time::symbol(&ctx, "t").unwrap();
    let energy: Energy = Energy::of(pwr.integrate(&t_var));
    let pwr_back: Power = Power::of(energy.diff(&t_var));
    assert_eq!(format!("{}", pwr_back.si()), "p");
}

#[test]
fn ftc_current_through_charge() {
    let ctx = Context::new();
    symplex::syms!(ctx; i, t);
    let cur = Current::from_si(expr!(ctx, i).clone());
    let t_var = Time::symbol(&ctx, "t").unwrap();
    let charge: Charge = Charge::of(cur.integrate(&t_var));
    let cur_back: Current = Current::of(charge.diff(&t_var));
    assert_eq!(cur_back.si(), &ctx.symbol("i"));
}

#[test]
fn ftc_force_through_energy_spatial() {
    let ctx = Context::new();
    symplex::syms!(ctx; f, x);
    let force = Force::from_si(expr!(ctx, f).clone());
    let x_var = Length::symbol(&ctx, "x").unwrap();
    let energy: Energy = Energy::of(force.integrate(&x_var));
    let force_back: Force = Force::of(energy.diff(&x_var));
    assert_eq!(format!("{}", force_back.si()), "f");
}

// ═══════════════════════════════════════════════════════════════════════════
// Section 4: Mul/Div numerical spot-checks (~15 tests)
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn mul_mass_acceleration_equals_force() {
    let ctx = Context::new();
    let m = ctx.int(10) * KILOGRAM;
    let a = Acceleration::from_si(ctx.rational(981, 100));
    let f = dim!(ctx, Force: m * a);
    let val = f.si().eval_f64().unwrap();
    assert!((val - 98.1).abs() < 1e-10, "Expected 98.1, got {val}");
}

#[test]
fn mul_current_resistance_equals_voltage() {
    let ctx = Context::new();
    let i = ctx.int(2) * AMPERE;
    let r = ctx.int(100) * OHM;
    let v = dim!(ctx, Voltage: i * r);
    let val = v.si().eval_f64().unwrap();
    assert!((val - 200.0).abs() < 1e-10, "Expected 200, got {val}");
}

#[test]
fn mul_voltage_current_equals_power() {
    let ctx = Context::new();
    let v = ctx.int(200) * VOLT;
    let i = ctx.int(2) * AMPERE;
    let p = dim!(ctx, Power: v * i);
    let val = p.si().eval_f64().unwrap();
    assert!((val - 400.0).abs() < 1e-10, "Expected 400, got {val}");
}

#[test]
fn mul_force_length_equals_energy() {
    let ctx = Context::new();
    let f = ctx.int(50) * NEWTON;
    let x = ctx.int(3) * METER;
    let e = dim!(ctx, Energy: f * x);
    let val = e.si().eval_f64().unwrap();
    assert!((val - 150.0).abs() < 1e-10, "Expected 150, got {val}");
}

#[test]
fn mul_mass_velocity_equals_momentum() {
    let ctx = Context::new();
    let m = ctx.int(5) * KILOGRAM;
    let v = Velocity::from_si(ctx.int(10));
    let p = dim!(ctx, Momentum: m * v);
    let val = p.si().eval_f64().unwrap();
    assert!((val - 50.0).abs() < 1e-10, "Expected 50, got {val}");
}

#[test]
fn div_length_time_equals_velocity() {
    let ctx = Context::new();
    let x = ctx.int(100) * METER;
    let t = ctx.int(10) * SECOND;
    let v = dim!(ctx, Velocity: x / t);
    let val = v.si().eval_f64().unwrap();
    assert!((val - 10.0).abs() < 1e-10, "Expected 10, got {val}");
}

#[test]
fn div_energy_time_equals_power() {
    let ctx = Context::new();
    let e = ctx.int(1000) * JOULE;
    let t = ctx.int(10) * SECOND;
    let p = dim!(ctx, Power: e / t);
    let val = p.si().eval_f64().unwrap();
    assert!((val - 100.0).abs() < 1e-10, "Expected 100, got {val}");
}

#[test]
fn div_force_mass_equals_acceleration() {
    let ctx = Context::new();
    let f = ctx.rational(981, 10) * NEWTON;
    let m = ctx.int(10) * KILOGRAM;
    let a = dim!(ctx, Acceleration: f / m);
    let val = a.si().eval_f64().unwrap();
    assert!((val - 9.81).abs() < 1e-10, "Expected 9.81, got {val}");
}

#[test]
fn div_voltage_current_equals_resistance() {
    let ctx = Context::new();
    let v = ctx.int(200) * VOLT;
    let i = ctx.int(2) * AMPERE;
    let r = dim!(ctx, Resistance: v / i);
    let val = r.si().eval_f64().unwrap();
    assert!((val - 100.0).abs() < 1e-10, "Expected 100, got {val}");
}

#[test]
fn div_power_voltage_equals_current() {
    let ctx = Context::new();
    let p = ctx.int(400) * WATT;
    let v = ctx.int(200) * VOLT;
    let i = dim!(ctx, Current: p / v);
    let val = i.si().eval_f64().unwrap();
    assert!((val - 2.0).abs() < 1e-10, "Expected 2, got {val}");
}

#[test]
fn mul_stiffness_length_equals_force() {
    let ctx = Context::new();
    let k = Stiffness::from_si(ctx.int(100));
    let x = ctx.rational(1, 2) * METER;
    let f = dim!(ctx, Force: k * x);
    let val = f.si().eval_f64().unwrap();
    assert!((val - 50.0).abs() < 1e-10, "Expected 50, got {val}");
}

#[test]
fn mul_damping_velocity_equals_force() {
    let ctx = Context::new();
    let c = Damping::from_si(ctx.int(10));
    let v = Velocity::from_si(ctx.int(3));
    let f = dim!(ctx, Force: c * v);
    let val = f.si().eval_f64().unwrap();
    assert!((val - 30.0).abs() < 1e-10, "Expected 30, got {val}");
}

#[test]
fn mul_acceleration_time_equals_velocity() {
    let ctx = Context::new();
    let a = Acceleration::from_si(ctx.rational(981, 100));
    let t = ctx.int(2) * SECOND;
    let v = dim!(ctx, Velocity: a * t);
    let val = v.si().eval_f64().unwrap();
    assert!((val - 19.62).abs() < 1e-10, "Expected 19.62, got {val}");
}

#[test]
fn mul_power_time_equals_energy() {
    let ctx = Context::new();
    let p = ctx.int(100) * WATT;
    let t = ctx.int(10) * SECOND;
    let e = dim!(ctx, Energy: p * t);
    let val = e.si().eval_f64().unwrap();
    assert!((val - 1000.0).abs() < 1e-10, "Expected 1000, got {val}");
}

#[test]
fn mul_current_time_equals_charge() {
    let ctx = Context::new();
    let i = ctx.int(5) * AMPERE;
    let t = ctx.int(10) * SECOND;
    let q = dim!(ctx, Charge: i * t);
    let val = q.si().eval_f64().unwrap();
    assert!((val - 50.0).abs() < 1e-10, "Expected 50, got {val}");
}

// ═══════════════════════════════════════════════════════════════════════════
// Section 5: from_si
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn from_si_accepts_ref_ex() {
    let ctx = Context::new();
    symplex::syms!(ctx; x);
    let l = Length::from_si(expr!(ctx, x).clone());
    assert_eq!(format!("{}", l.si()), "x");
}

#[test]
fn from_si_accepts_owned_ex() {
    let ctx = Context::new();
    let ex = ctx.symbol("x");
    let l = Length::from_si(ex);
    assert_eq!(format!("{}", l.si()), "x");
}

#[test]
fn from_si_accepts_expr_compound() {
    let ctx = Context::new();
    symplex::syms!(ctx; a, t);
    // expr!(ctx, a * t) produces an Ex from &a * &t
    let v = Velocity::from_si(expr!(ctx, a * t));
    assert_eq!(format!("{}", v.si()), "a*t");
}

// ═══════════════════════════════════════════════════════════════════════════
// Section 6: Dimension-preserving operations (~5 tests)
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn simplify_preserves_dimension() {
    let ctx = Context::new();
    symplex::syms!(ctx; x);
    let f = Force::from_si(expr!(ctx, x + x));
    let f2 = f.simplify();
    // simplify should still produce a Force
    assert_eq!(format!("{}", f2.si()), "2*x");
}

#[test]
fn expand_preserves_dimension() {
    let ctx = Context::new();
    symplex::syms!(ctx; a, b);
    // (a + b)^2 expanded = a^2 + 2*a*b + b^2
    let e = Energy::from_si(expr!(ctx, (a + b) * (a + b)));
    let e2 = e.rewrite(|e| e.expand());
    // The result should still be Energy; check it contains expected terms
    let inner_str = format!("{}", e2.si());
    assert!(
        inner_str.contains("a") && inner_str.contains("b"),
        "Expanded expression should contain a and b: {inner_str}"
    );
}

#[test]
fn eval_preserves_dimension() {
    let ctx = Context::new();
    let v = Velocity::from_si(ctx.rational(22, 7));
    let v2 = v.rewrite(|e| e.eval());
    // eval on a rational should keep it as-is (already evaluated)
    let val = v2.si().eval_f64().unwrap();
    assert!((val - 22.0 / 7.0).abs() < 1e-10);
}

#[test]
fn subs_preserves_dimension() {
    let ctx = Context::new();
    symplex::syms!(ctx; x, y);
    let f = Force::from_si(expr!(ctx, x + y));
    let two = ctx.int(2);
    let f2 = f.rewrite(|e| e.subs(&x, &two));
    // After substituting x=2, should get 2 + y
    let inner_str = format!("{}", f2.si());
    assert!(
        inner_str.contains("2") && inner_str.contains("y"),
        "After subs x=2, should contain 2 and y: {inner_str}"
    );
}

#[test]
fn to_latex_preserves_dimension() {
    let ctx = Context::new();
    symplex::syms!(ctx; f);
    let force = Force::from_si(expr!(ctx, f).clone());
    let latex = force.si().to_latex();
    // to_latex should return a non-empty LaTeX string
    assert!(!latex.is_empty(), "LaTeX output should not be empty");
    assert!(
        latex.contains("f"),
        "LaTeX should contain the variable name f: {latex}"
    );
}

// ═══════════════════════════════════════════════════════════════════════════
// AsRef<Ex> tests
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn si_of_a_force_returns_ex() {
    let ctx = Context::new();
    let f = ctx.int(98) * NEWTON;
    let ex: &Ex = f.si();
    assert_eq!(format!("{}", ex), "98");
}

#[test]
fn si_of_an_unnamed_quantity_returns_ex() {
    let ctx = Context::new();
    let q = (ctx.int(42) * METER).unnamed();
    let ex: &Ex = q.si();
    assert_eq!(format!("{}", ex), "42");
}

#[test]
fn subs_accepts_named_type_var() {
    let ctx = Context::new();
    let m = Mass::symbol(&ctx, "m").unwrap();
    let a = Acceleration::symbol(&ctx, "a").unwrap();
    let f = dim!(ctx, Force: m * a);
    let f2 = f.subs(&m, &(ctx.int(10) * KILOGRAM));
    assert_eq!(format!("{}", f2.si()), "10*a");
}

#[test]
fn subs_still_accepts_raw_ex() {
    let ctx = Context::new();
    symplex::syms!(ctx; m, a);
    let m_ex = ctx.symbol("m");
    let f = Force::from_si(expr!(ctx, m * a));
    // On the expression: `rewrite` keeps the kind.
    let f2 = f.rewrite(|e| e.subs(&m_ex, &ctx.int(10)));
    assert!(format!("{}", f2.si()).contains("10"));
}

#[test]
fn subs_chain_no_inner() {
    let ctx = Context::new();
    symplex::syms!(ctx; m, a);
    let f = Force::from_si(expr!(ctx, m * a));
    let m_var = Mass::symbol(&ctx, "m").unwrap();
    let a_var = Acceleration::symbol(&ctx, "a").unwrap();
    let result = f
        .subs(&m_var, &(ctx.int(5) * KILOGRAM))
        .subs(&a_var, &Acceleration::from_si(ctx.int(10)))
        .rewrite(|e| e.eval());
    assert_eq!(format!("{}", result.si()), "50");
}

#[test]
fn diff_accepts_named_type_var() {
    let ctx = Context::new();
    symplex::syms!(ctx; x, t);
    let pos = Length::from_si(expr!(ctx, x * t));
    let t_var = Time::symbol(&ctx, "t").unwrap();
    let result = Velocity::of(pos.diff(&t_var));
    assert_eq!(result.to_string(), "x [m/s]");
}

#[test]
fn integrate_accepts_named_type_var() {
    let ctx = Context::new();
    symplex::syms!(ctx; v, t);
    let vel = Velocity::from_si(expr!(ctx, v).clone());
    let t_var = Time::symbol(&ctx, "t").unwrap();
    let result = Length::of(vel.integrate(&t_var));
    assert_eq!(result.to_string(), "t*v [m]");
}

#[test]
fn contains_accepts_named_type() {
    let ctx = Context::new();
    symplex::syms!(ctx; m, a);
    let f = Force::from_si(expr!(ctx, m * a));
    let m_var = Mass::symbol(&ctx, "m").unwrap();
    assert!(f.si().contains(m_var.si()));
}

#[test]
fn unnamed_subs_accepts_named_type() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; m: Mass, a: Acceleration);
    let q = &m * &a;
    let q2 = q.subs(&m, &(ctx.int(7) * KILOGRAM));
    assert_eq!(format!("{}", q2.si()), "7*a");
    Ok(())
}

// ═══════════════════════════════════════════════════════════════════════════
// Printing without a name
// ═══════════════════════════════════════════════════════════════════════════

/// `Qty<D>` printed the number alone; now the unit in base units.
#[test]
fn unnamed_display_known_dim() {
    let ctx = Context::new();
    let q = (ctx.int(42) * METER).unnamed();
    assert_eq!(format!("{}", q), "42 [m]");
}

#[test]
fn unnamed_display_exotic_dim() {
    // A dimension without a name of its own.
    let ctx = Context::new();
    let kb = BOLTZMANN.constant(&ctx);
    let s = format!("{}", kb);
    assert!(s.contains("k_B"), "should display the constant name: {s}");
}

#[test]
fn unnamed_debug_exotic_dim() {
    let ctx = Context::new();
    let kb = BOLTZMANN.constant(&ctx);
    let s = format!("{:?}", kb);
    assert!(s.contains("k_B"), "debug should contain constant name: {s}");
}

#[test]
fn named_display_keeps_suffix() {
    let ctx = Context::new();
    let f = ctx.int(98) * NEWTON;
    let s = format!("{}", f);
    assert!(
        s.contains("[N]"),
        "Force display should keep unit suffix: {s}"
    );
}

// ═══════════════════════════════════════════════════════════════════════════
// New Mul chain entries
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn momentum_times_velocity_is_energy() {
    let ctx = Context::new();
    let p = Momentum::from_si(ctx.int(10));
    let v = Velocity::from_si(ctx.int(3));
    let e = dim!(ctx, Energy: p * v);
    assert_eq!(e.si().eval_f64().unwrap(), 30.0);
}

#[test]
fn velocity_times_momentum_is_energy() {
    let ctx = Context::new();
    let v = Velocity::from_si(ctx.int(3));
    let p = Momentum::from_si(ctx.int(10));
    let e = dim!(ctx, Energy: v * p);
    assert_eq!(e.si().eval_f64().unwrap(), 30.0);
}

#[test]
fn e_mc_squared_typed_chain() {
    let ctx = symplex::prelude::Context::new();
    let m = ctx.int(1) * KILOGRAM;
    use symplex::quantities::unit::*;
    let c = SPEED_OF_LIGHT.constant(&ctx);
    // Mass × Velocity × Velocity = Energy (via dim! macro)
    let e = dim!(ctx, Energy: m * c * c);
    let val = e.si().eval_f64().unwrap();
    let expected = 299792458.0_f64 * 299792458.0;
    assert!((val - expected).abs() / expected < 1e-10);
}

#[test]
fn angular_momentum_times_angvel_is_energy() {
    let ctx = Context::new();
    let l = AngularMomentum::from_si(ctx.int(5));
    let w = ctx.int(4) * RADIAN_PER_SECOND;
    let e = dim!(ctx, Energy: l * w);
    assert_eq!(e.si().eval_f64().unwrap(), 20.0);
}

#[test]
fn half_i_omega_squared_chain() {
    let ctx = Context::new();
    // T = ½Iω²: MoI×AngVel×AngVel=Energy (via dim! macro)
    let i_moi = MomentOfInertia::from_si(ctx.int(2));
    let w = ctx.int(3) * RADIAN_PER_SECOND;
    let ke = dim!(ctx, Energy: i_moi * w * w);
    // Result should be 2*3*3 = 18 (without the ½)
    assert_eq!(ke.si().eval_f64().unwrap(), 18.0);
}

#[test]
fn force_times_time_is_momentum() {
    let ctx = Context::new();
    let f = ctx.int(50) * NEWTON;
    let t = ctx.int(2) * SECOND;
    let j = dim!(ctx, Momentum: f * t);
    assert_eq!(j.si().eval_f64().unwrap(), 100.0);
}

#[test]
fn capacitance_times_voltage_is_charge() {
    let ctx = Context::new();
    let cap = ctx.rational(1, 1000) * FARAD; // 1 mF
    let v = ctx.int(5) * VOLT;
    let q = dim!(ctx, Charge: cap * v);
    let val = q.si().eval_f64().unwrap();
    assert!((val - 0.005).abs() < 1e-10);
}

#[test]
fn pressure_times_area_is_force() {
    let ctx = Context::new();
    let p = ctx.int(100000) * PASCAL; // 100 kPa
    let a = ctx.int(2) * SQUARE_METER;
    let f = dim!(ctx, Force: p * a);
    assert_eq!(f.si().eval_f64().unwrap(), 200000.0);
}

#[test]
fn pressure_times_volume_is_energy() {
    let ctx = Context::new();
    let p = ctx.int(101325) * PASCAL; // 1 atm
    let v = ctx.int(1) * CUBIC_METER;
    let e = dim!(ctx, Energy: p * v);
    assert_eq!(e.si().eval_f64().unwrap(), 101325.0);
}
