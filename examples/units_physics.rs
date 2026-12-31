//! Compile-time dimensional analysis for physics — a symplex demo.
//!
//! Every multiplication, division, and addition in this file is verified
//! at compile time by Rust's type system.  Try changing a `Force` annotation
//! to `Velocity` and watch the compiler refuse.
//!
//! Patterns demonstrated:
//!   1. `quantities!` — symbols that know what they measure
//!   2. `dim!` — a formula as in a book, with the name of its result
//!   3. `diff` / `integrate` — calculus that divides and multiplies the units
//!   4. `10 * KILOGRAM`, `in_unit`, `show` — units on the way in and out
//!
//! Run with: cargo run --example units_physics

use symplex::prelude::*;
use symplex::quantities::{unit::*, *};

// ═══════════════════════════════════════════════════════════════════════════
// Compile-time formula verification (checked before main() even runs)
// ═══════════════════════════════════════════════════════════════════════════

const METER_PER_SECOND_SQUARED: Unit<kind::Acceleration> = METER.per(SECOND.pow::<2>()).named();

// F = ma: Mass * Acceleration must equal Force
const _: Unit<kind::Force> = KILOGRAM.times(METER_PER_SECOND_SQUARED).named();

// E = Fd: Force * Length must equal Energy
const _: Unit<kind::Energy> = NEWTON.times(METER).named();

// P = E/t: Energy / Time must equal Power
const _: Unit<kind::Power> = JOULE.per(SECOND).named();

// V = IR: Current * Resistance must equal Voltage
const _: Unit<kind::Voltage> = AMPERE.times(OHM).named();

// P = IV: Current * Voltage must equal Power
const _: Unit<kind::Power> = AMPERE.times(VOLT).named();

// τ = Iα: MomentOfInertia * AngularAcceleration must equal Torque
const _: Unit<kind::Torque> = KILOGRAM
    .times(SQUARE_METER)
    .times(RADIAN.per(SECOND.pow::<2>()))
    .named();

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();

    println!("=== Symplex: Compile-Time Dimensional Analysis ===\n");

    // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    // 1. Newton's Second Law: F = ma
    // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    println!("── Newton's Second Law: F = ma ──");

    quantities!(ctx; m: Mass, a: Acceleration, d: Length, v: Velocity);

    // The name before the colon is a compile-time assertion.
    // If Mass × Acceleration didn't produce Force, this wouldn't compile.
    let f = dim!(ctx, Force: m * a);
    println!("  F = m·a = {}", f);

    // Values are put in with their units: m = 10 kg, a = 9.81 m/s²
    let f_num = f
        .subs(&m, &(ctx.int(10) * KILOGRAM))
        .subs(&a, &(ctx.rational(981, 100) * METER_PER_SECOND_SQUARED));
    println!("  F(m=10, a=9.81) = {}", f_num);

    // Work done: W = F·d
    let w = dim!(ctx, Energy: f * d);
    println!("  W = F·d = {}", w);

    // Power: P = F·v
    let p = dim!(ctx, Power: f * v);
    println!("  P = F·v = {}", p);

    // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    // 2. Electrical: Ohm's Law & Power
    // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    println!("\n── Ohm's Law: V = IR, P = IV ──");

    let i = Current::symbol(&ctx, "I")?;
    let r = Resistance::symbol(&ctx, "R")?;

    // Ohm's law — the compiler verifies Current × Resistance = Voltage
    let volt = dim!(ctx, Voltage: i * r);
    println!("  V = I·R = {}", volt);

    // Electrical power — Current × Voltage = Power
    let p_elec = dim!(ctx, Power: i * volt);
    println!("  P = I·V = {}", p_elec);

    // Every form of an expression is reached through `rewrite`
    let p_expanded = p_elec.rewrite(|e| e.expand());
    println!("  P expanded = {}", p_expanded);

    // Numerical: I = 3 A, R = 47 Ω → V = 141 V, P = 423 W
    let (three_amperes, r_num) = (ctx.int(3) * AMPERE, ctx.int(47) * OHM);
    let v_num = volt.subs(&i, &three_amperes).subs(&r, &r_num);
    println!("  V(I=3, R=47) = {}", v_num);

    let p_num = p_elec.subs(&i, &three_amperes).subs(&r, &r_num);
    println!("  P(I=3, R=47) = {}", p_num);

    // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    // 3. Pendulum: Potential Energy with Trig
    // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    println!("\n── Pendulum: V = mgl(1 - cos θ) ──");

    quantities!(ctx; g: Acceleration, l: Length);
    let theta = Angle::symbol(&ctx, "θ")?;

    let mgl = dim!(ctx, Energy: m * g * l);
    println!("  m·g·l = {}", mgl);

    // sin, cos and tan take an angle or a pure number, not a length, and
    // give a pure number: the energy keeps its unit.
    let pe = dim!(ctx, Energy: mgl * (1 - cos(theta)));
    println!("  V = m·g·l·(1 - cos θ) = {}", pe);

    // Restoring torque: τ = -dV/dθ = -mgl·sin(θ).  An energy and a torque have
    // the same dimension, kg·m²/s², and stay two kinds: `of` says which it is.
    let tau = Torque::of(-pe.diff(&theta));
    println!("  τ = -m·g·l·sin(θ) = {}", tau);

    // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    // 4. Spring-Mass-Damper System
    // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    println!("\n── Spring-Mass-Damper: F = -kx - cv + F_ext ──");

    quantities!(ctx; k: Stiffness, x: Length, c: Damping);
    let f_ext = Force::symbol(&ctx, "F_ext")?;

    // Spring force: Stiffness × Length = Force
    let f_spring = dim!(ctx, Force: -(k * x));
    println!("  F_spring = -kx = {}", f_spring);

    // Damping force: Damping × Velocity = Force
    let f_damp = dim!(ctx, Force: -(c * v));
    println!("  F_damp  = -cv = {}", f_damp);

    // Total force — addition is type-safe: Force + Force = Force
    let f_total: Force = &f_spring + &f_damp + &f_ext;
    println!("  F_total = {}", f_total);

    // Acceleration from Newton's second law: Force / Mass = Acceleration
    let a_smd = dim!(ctx, Acceleration: f_total / m);
    println!("  a = F/m = {}", a_smd);

    // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    // 5. DC Motor (Steady-State): V = R·I + Ke·ω
    // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    println!("\n── DC Motor Steady-State: V = R·I + Ke·ω ──");

    let omega = AngularVelocity::symbol(&ctx, "ω")?;

    // Back-EMF constant Ke has units of Wb (V·s/rad ≡ magnetic flux)
    let ke = MagneticFlux::symbol(&ctx, "Ke")?;

    // Resistive voltage drop: Resistance × Current = Voltage
    let v_resistive = dim!(ctx, Voltage: r * i);
    println!("  V_R  = R·I  = {}", v_resistive);

    // Back-EMF: MagneticFlux × AngularVelocity = Voltage
    let v_emf = dim!(ctx, Voltage: ke * omega);
    println!("  V_emf = Ke·ω = {}", v_emf);

    // Total supply voltage — Voltage + Voltage = Voltage
    let v_supply: Voltage = &v_resistive + &v_emf;
    println!("  V = R·I + Ke·ω = {}", v_supply);

    // Electrical power into the motor
    let p_motor = dim!(ctx, Power: i * v_supply);
    println!("  P_in = I·V = {}", p_motor);

    // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    // 6. Unit Conversions
    // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    println!("\n── Unit Conversions ──");

    // A number times a unit is a quantity.  Inside there are always SI units,
    // and every factor is exact.
    let distance = ctx.int(5) * KILOMETER;
    println!("  5 km = {}", distance);

    let engine = ctx.int(300) * HORSEPOWER;
    println!("  300 hp = {}", engine);

    // A temperature is a place on a scale: the zero moves with the unit.
    let boiling = ctx.int(100) * CELSIUS;
    println!("  100 °C = {}", boiling);

    let body_temp = ctx.rational(986, 10) * FAHRENHEIT;
    println!("  98.6 °F = {}", body_temp);

    let highway = Velocity::of(ctx.int(120) * (KILOMETER / HOUR));
    println!("  120 km/h = {}", highway);

    let one_g = ctx.int(1) * STANDARD_GRAVITY;
    println!("  1 g = {}", one_g);

    let atm = ctx.int(1) * ATMOSPHERE;
    println!("  1 atm = {}", atm);

    // ... and the way back, in the unit you want
    println!("  5 km = {} ft", distance.in_unit(FOOT));
    println!("  120 km/h = {}", highway.show(MILE / HOUR, 5)?);

    // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    // 7. Typed Calculus
    // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    println!("\n── Typed Calculus (diff / integrate) ──");

    // A derivative divides by the unit of its variable and an integral
    // multiplies with it.  The result has no name until `of` gives it one,
    // and the compiler checks the name: the physical law.
    quantities!(ctx; t: Time);

    // Position x(t) = ½at²
    let position = dim!(ctx, Length: 1 / 2 * a * t ^ 2);
    println!("  x(t) = {}", position);

    // d(Length)/d(Time) → Velocity  (compiler-verified!)
    let velocity = Velocity::of(position.diff(&t));
    println!("  v(t) = dx/dt = {}", velocity);

    // d(Velocity)/d(Time) → Acceleration  (compiler-verified!)
    let acceleration = Acceleration::of(velocity.diff(&t));
    println!("  a(t) = dv/dt = {}", acceleration);

    // ∫ Acceleration dt → Velocity
    let v_back = Velocity::of(acceleration.integrate(&t));
    println!("  ∫ a dt = {} (Velocity)", v_back);

    // ∫ Velocity dt → Length
    let x_back = Length::of(velocity.integrate(&t));
    println!("  ∫ v dt = {} (Length)", x_back);

    // ── More derivatives ──

    // Energy / Time → Power
    let energy = dim!(ctx, Energy: 1 / 2 * m * (a * t) ^ 2);
    let power = Power::of(energy.diff(&t));
    println!("  dE/dt = {} (Power)", power);

    // Momentum / Time → Force (Newton's second law: F = dp/dt)
    let momentum = dim!(ctx, Momentum: m * a * t);
    let force_from_p = Force::of(momentum.diff(&t));
    println!("  dp/dt = {} (Force)", force_from_p);

    // Charge / Time → Current (I = dQ/dt)
    let charge = dim!(ctx, Charge: i * t);
    let current_from_q = Current::of(charge.diff(&t));
    println!("  dQ/dt = {} (Current)", current_from_q);

    // MagneticFlux / Time → Voltage (Faraday's law: V = dΦ/dt)
    let flux = dim!(ctx, MagneticFlux: volt * t);
    let emf = Voltage::of(flux.diff(&t));
    println!("  dΦ/dt = {} (Voltage — Faraday's law)", emf);

    // Energy / Length → Force (F = -dU/dx)
    let spring_pe = dim!(ctx, Energy: 1 / 2 * k * x ^ 2);
    let spring_force = Force::of(spring_pe.diff(&x));
    println!("  dU/dx = {} (Force from spring PE)", spring_force);

    // Power / Current → Voltage (dP/dI)
    let dp_di = Voltage::of(p_expanded.diff(&i));
    println!("  dP/dI = {} (Voltage)", dp_di);

    // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    // 8. The verification at the top of the file
    // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    println!("\n── Compile-Time Formula Verification (units in a const) ──");
    println!("  ✓ F = ma   (Mass × Acceleration = Force)");
    println!("  ✓ E = Fd   (Force × Length = Energy)");
    println!("  ✓ P = E/t  (Energy / Time = Power)");
    println!("  ✓ V = IR   (Current × Resistance = Voltage)");
    println!("  ✓ P = IV   (Current × Voltage = Power)");
    println!("  ✓ τ = Iα   (MomentOfInertia × AngularAcceleration = Torque)");
    println!("  (All verified at compile time — see top of file)");

    println!("\n── Physical Constants ──");
    let c = SPEED_OF_LIGHT.constant(&ctx);
    let energy = dim!(ctx, Energy: m * c ^ 2);
    println!("  E = mc² = {}", energy);
    println!("  (Displays symbolically — 'c' not '299792458')");
    let one_kilogram = energy.subs(&m, &(ctx.int(1) * KILOGRAM));
    println!("  E(m=1kg) = {}", one_kilogram.show(JOULE, 4)?);

    println!("\n✓ All dimensional checks passed!");
    Ok(())
}
