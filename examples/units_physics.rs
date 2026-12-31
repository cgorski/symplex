//! Compile-time dimensional analysis for physics — a symplex demo.
//!
//! Every multiplication, division, and addition in this file is verified
//! at compile time by Rust's type system.  Try changing a `Force` annotation
//! to `Velocity` and watch the compiler refuse.
//!
//! Patterns demonstrated:
//!   1. `expr!` + `from_ex()` — ergonomic formula building
//!   2. Named type arithmetic — compile-time dimension checking
//!   3. `diff_wrt` / `integrate_wrt` — typed calculus via DiffWrt/IntWrt traits
//!
//! Run with: cargo run --example units_physics

use symplex::prelude::*;
use symplex::quantities::{unit::*, *};

// ═══════════════════════════════════════════════════════════════════════════
// Compile-time formula verification (checked before main() even runs)
// ═══════════════════════════════════════════════════════════════════════════

// F = ma
// F = ma: Mass * Acceleration must equal Force
const _: Unit<kind::Force> = KILOGRAM.times(METER.per(SECOND.pow::<2>())).named();

// E = F·d
// E = Fd: Force * Length must equal Energy
const _: Unit<kind::Energy> = NEWTON.times(METER).named();

// P = E / t
// P = E/t: Energy / Time must equal Power
const _: Unit<kind::Power> = JOULE.per(SECOND).named();

// V = IR
// V = IR: Current * Resistance must equal Voltage
const _: Unit<kind::Voltage> = AMPERE.times(OHM).named();

// P = IV
// P = IV: Current * Voltage must equal Power
const _: Unit<kind::Power> = AMPERE.times(VOLT).named();

// τ = Iα  (moment of inertia × angular acceleration = torque)
// tau = I*alpha: MomentOfInertia * AngularAcceleration must equal Torque
const _: Unit<kind::Torque> = KILOGRAM
    .times(SQUARE_METER)
    .times(RADIAN.per(SECOND.pow::<2>()))
    .named();

fn main() {
    let ctx = Context::new();

    println!("=== Symplex: Compile-Time Dimensional Analysis ===\n");

    // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    // 1. Newton's Second Law: F = ma
    // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    println!("── Newton's Second Law: F = ma ──");

    let m = Mass::symbol(&ctx, "m").unwrap();
    let a = Acceleration::symbol(&ctx, "a").unwrap();

    // The type annotation `: Force` is a compile-time assertion.
    // If Mass × Acceleration didn't produce Force, this wouldn't compile.
    let f = symplex::dim!(ctx, Force: m * a);
    println!("  F = m·a = {}", f);

    // Substitute numerical values: m = 10 kg, a = 9.81 m/s²
    let f_num = f
        .clone()
        .subs(&m, &(ctx.rational(10, 1) * KILOGRAM))
        .subs(&a, &Acceleration::from_si(ctx.rational(981, 100)))
        .rewrite(|e| e.eval());
    println!("  F(m=10, a=9.81) = {}", f_num);

    // Work done: W = F·d
    let d = Length::symbol(&ctx, "d").unwrap();
    let w = symplex::dim!(ctx, Energy: f * d);
    println!("  W = F·d = {}", w);

    // Power: P = F·v
    let v = Velocity::symbol(&ctx, "v").unwrap();
    let p = symplex::dim!(ctx, Power: f * v);
    println!("  P = F·v = {}", p);

    // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    // 2. Electrical: Ohm's Law & Power
    // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    println!("\n── Ohm's Law: V = IR, P = IV ──");

    let i = Current::symbol(&ctx, "I").unwrap();
    let r = Resistance::symbol(&ctx, "R").unwrap();

    // Ohm's law — the compiler verifies Current × Resistance = Voltage
    let volt = symplex::dim!(ctx, Voltage: i * r);
    println!("  V = I·R = {}", volt);

    // Electrical power — Current × Voltage = Power
    let p_elec = symplex::dim!(ctx, Power: i * volt);
    println!("  P = I·V = {}", p_elec);

    // Expand P = I·(I·R) to see P = I²·R
    let p_expanded = p_elec.clone().rewrite(|e| e.expand());
    println!("  P expanded = {}", p_expanded);

    // Numerical: I = 3 A, R = 47 Ω → V = 141 V, P = 423 W
    let v_num = volt
        .clone()
        .subs(&i, &(ctx.rational(3, 1) * AMPERE))
        .subs(&r, &(ctx.rational(47, 1) * OHM))
        .rewrite(|e| e.eval());
    println!("  V(I=3, R=47) = {}", v_num);

    let p_num = p_elec
        .subs(&i, &(ctx.rational(3, 1) * AMPERE))
        .subs(&r, &(ctx.rational(47, 1) * OHM))
        .rewrite(|e| e.eval());
    println!("  P(I=3, R=47) = {}", p_num);

    // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    // 3. Pendulum: Potential Energy with Trig
    // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    println!("\n── Pendulum: V = mgl(1 - cos θ) ──");

    let m_pend = Mass::symbol(&ctx, "m").unwrap();
    let g = Acceleration::symbol(&ctx, "g").unwrap();
    let l = Length::symbol(&ctx, "l").unwrap();
    let theta = Angle::symbol(&ctx, "θ").unwrap();

    // Build up step by step — each intermediate has a verified type:
    //   Mass × Acceleration = Force
    //   Force × Length = Energy
    let weight = symplex::dim!(ctx, Force: m_pend * g);
    let mgl = symplex::dim!(ctx, Energy: weight * l);
    println!("  m·g·l = {}", mgl);

    // Angle::cos() returns Dimensionless — enforced by the type system.
    // sin/cos/tan are *only* callable on Angle, not on arbitrary quantities.
    let cos_theta: Ratio = theta.cos();
    let one_minus_cos: Ratio = Ratio::from_si(ctx.int(1)) - cos_theta;

    // Energy × Dimensionless = Energy (dimensionless scaling preserves units)
    let pe = symplex::dim!(ctx, Energy: mgl * one_minus_cos);
    println!("  V = m·g·l·(1 - cos θ) = {}", pe);

    // Restoring torque: τ = -mgl·sin(θ)
    // Energy and Torque share the same dimension vector (L²·M·T⁻²),
    // so we convert explicitly with Torque::from_energy().
    let sin_theta: Ratio = Angle::symbol(&ctx, "θ").unwrap().sin();
    // Reuse the mgl Energy we already built, scale by sin(θ).
    // Energy × Dimensionless = Energy (dimensionless scaling).
    let torque_magnitude = symplex::dim!(ctx, Energy: mgl * sin_theta);
    let tau: Torque = Torque::of(-torque_magnitude.unnamed());
    println!("  τ = -m·g·l·sin(θ) = {}", tau);

    // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    // 4. Spring-Mass-Damper System
    // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    println!("\n── Spring-Mass-Damper: F = -kx - cv + F_ext ──");

    let k = Stiffness::symbol(&ctx, "k").unwrap();
    let x = Length::symbol(&ctx, "x").unwrap();
    let c = Damping::symbol(&ctx, "c").unwrap();
    let v_smd = Velocity::symbol(&ctx, "v").unwrap();
    let f_ext = Force::symbol(&ctx, "F_ext").unwrap();

    // Spring force: Stiffness × Length = Force
    let f_spring = symplex::dim!(ctx, Force: -(k * x));
    println!("  F_spring = -kx = {}", f_spring);

    // Damping force: Damping × Velocity = Force
    let f_damp = symplex::dim!(ctx, Force: -(c * v_smd));
    println!("  F_damp  = -cv = {}", f_damp);

    // Total force — addition is type-safe: Force + Force = Force
    let f_total: Force = &f_spring + &f_damp + f_ext.clone();
    println!("  F_total = {}", f_total);

    // Acceleration from Newton's second law: Force / Mass = Acceleration
    let m_smd = Mass::symbol(&ctx, "m").unwrap();
    let a_smd = symplex::dim!(ctx, Acceleration: f_total / m_smd);
    println!("  a = F/m = {}", a_smd);

    // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    // 5. DC Motor (Steady-State): V = R·I + Ke·ω
    // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    println!("\n── DC Motor Steady-State: V = R·I + Ke·ω ──");

    let r_motor = Resistance::symbol(&ctx, "R").unwrap();
    let i_motor = Current::symbol(&ctx, "I").unwrap();
    let omega = AngularVelocity::symbol(&ctx, "ω").unwrap();

    // Back-EMF constant Ke has units of Wb (V·s/rad ≡ magnetic flux)
    // MagneticFlux × AngularVelocity = Voltage
    let ke = MagneticFlux::symbol(&ctx, "Ke").unwrap();

    // Resistive voltage drop: Resistance × Current = Voltage
    let v_resistive = symplex::dim!(ctx, Voltage: r_motor * i_motor);
    println!("  V_R  = R·I  = {}", v_resistive);

    // Back-EMF: MagneticFlux × AngularVelocity = Voltage
    let v_emf = symplex::dim!(ctx, Voltage: ke * omega);
    println!("  V_emf = Ke·ω = {}", v_emf);

    // Total supply voltage — Voltage + Voltage = Voltage
    let v_supply: Voltage = &v_resistive + &v_emf;
    println!("  V = R·I + Ke·ω = {}", v_supply);

    // Electrical power into the motor
    let p_motor = symplex::dim!(ctx, Power: i_motor * v_supply);
    println!("  P_in = I·V = {}", p_motor);

    // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    // 6. Unit Conversions
    // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    println!("\n── Unit Conversions ──");

    // All quantities store SI internally; constructors convert automatically.
    let distance = ctx.rational(5, 1) * KILOMETER;
    println!("  5 km = {}", distance);

    let engine = ctx.rational(300, 1) * HORSEPOWER;
    println!("  300 hp = {}", engine);

    let boiling = ctx.rational(100, 1) * CELSIUS;
    println!("  100 °C = {}", boiling);

    let body_temp = ctx.rational(986, 10) * FAHRENHEIT;
    println!("  98.6 °F = {}", body_temp);

    let highway = Velocity::of(ctx.rational(120, 1) * (KILOMETER / HOUR));
    println!("  120 km/h = {}", highway);

    let one_g = ctx.int(1) * STANDARD_GRAVITY;
    println!("  1 g = {}", one_g);

    let atm = ctx.rational(1, 1) * ATMOSPHERE;
    println!("  1 atm = {}", atm);

    // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    // 7. Typed Calculus with DiffWrt / IntWrt
    // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    println!("\n── Typed Calculus (DiffWrt / IntWrt) ──");

    // DiffWrt and IntWrt traits let you differentiate and integrate
    // named types directly — the compiler verifies the physical law.

    symplex::syms!(ctx; a, t);

    let t_var = Time::symbol(&ctx, "t").unwrap();

    // Position x(t) = ½at²  (built with expr!, typed with from_ex)
    let position = Length::from_si(expr!(ctx, 1 / 2 * a * t ^ 2));
    println!("  x(t) = {}", position);

    // d(Length)/d(Time) → Velocity  (compiler-verified!)
    let velocity: Velocity = Velocity::of(position.diff(&t_var));
    println!("  v(t) = dx/dt = {}", velocity);

    // d(Velocity)/d(Time) → Acceleration  (compiler-verified!)
    let acceleration: Acceleration = Acceleration::of(velocity.diff(&t_var));
    println!("  a(t) = dv/dt = {}", acceleration);

    // ∫ Acceleration dt → Velocity  (IntWrt: reverse of differentiation)
    let v_back: Velocity = Velocity::of(acceleration.integrate(&t_var));
    println!("  ∫ a dt = {} (Velocity)", v_back);

    // ∫ Velocity dt → Length
    let x_back: Length = Length::of(velocity.integrate(&t_var));
    println!("  ∫ v dt = {} (Length)", x_back);

    // ── More DiffWrt examples ──

    // Energy / Time → Power
    let energy = Energy::from_si(expr!(ctx, 1 / 2 * a * t ^ 2));
    let power: Power = Power::of(energy.diff(&t_var));
    println!("  dE/dt = {} (Power)", power);

    // Momentum / Time → Force (Newton's second law: F = dp/dt)
    let momentum = Momentum::from_si(expr!(ctx, a * t));
    let force_from_p: Force = Force::of(momentum.diff(&t_var));
    println!("  dp/dt = {} (Force)", force_from_p);

    // Charge / Time → Current (I = dQ/dt)
    let charge = Charge::from_si(expr!(ctx, a * t));
    let current_from_q: Current = Current::of(charge.diff(&t_var));
    println!("  dQ/dt = {} (Current)", current_from_q);

    // MagneticFlux / Time → Voltage (Faraday's law: V = dΦ/dt)
    let flux = MagneticFlux::from_si(expr!(ctx, a * t));
    let emf: Voltage = Voltage::of(flux.diff(&t_var));
    println!("  dΦ/dt = {} (Voltage — Faraday's law)", emf);

    // Energy / Length → Force (F = -dU/dx)
    symplex::syms!(ctx; k, x);
    let x_var = Length::symbol(&ctx, "x").unwrap();
    let spring_pe = Energy::from_si(expr!(ctx, 1 / 2 * k * x ^ 2));
    let spring_force: Force = Force::of(spring_pe.diff(&x_var));
    println!("  dU/dx = {} (Force from spring PE)", spring_force);

    // Power / Current → Voltage (dP/dI)
    symplex::syms!(ctx; i_p, r_p);
    let i_var = Current::symbol(&ctx, "i_p").unwrap();
    let power_expr = Power::from_si(expr!(ctx, i_p ^ 2 * r_p));
    let dp_di: Voltage = Voltage::of(power_expr.diff(&i_var));
    println!("  dP/dI = {} (Voltage)", dp_di);

    // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    // 8. Dimension-Checked Assertions (runtime demo of compile-time safety)
    // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    println!("\n── assert_dim! Macro ──");

    // assert_dim! is a compile-time check disguised as an expression.
    // If the dimension is wrong, the code won't compile at all.
    let m_check = Mass::symbol(&ctx, "m").unwrap();
    let a_check = Acceleration::symbol(&ctx, "a").unwrap();
    let f_check = symplex::dim!(ctx, Force: m_check * a_check);
    println!("  dim!(ctx, Force: m*a) ✓ = {}", f_check);

    let v_check = Velocity::symbol(&ctx, "v").unwrap();
    let t_check = Time::symbol(&ctx, "t").unwrap();
    let x_check = symplex::dim!(ctx, Length: v_check * t_check);
    println!("  dim!(ctx, Length: v*t) ✓ = {}", x_check);

    // Momentum: Mass × Velocity
    let p_check = symplex::dim!(ctx, Momentum: m_check * v_check);
    println!("  dim!(ctx, Momentum: m*v) ✓ = {}", p_check);

    // Momentum: Mass × Velocity = Momentum (verified at compile time)
    let impulse = symplex::dim!(ctx, Momentum: m_check * v_check);
    println!("  dim!(ctx, Momentum: m*v) ✓ = {}", impulse);

    // Energy: Force × Length
    let l_check = Length::symbol(&ctx, "d").unwrap();
    let w_check = symplex::dim!(ctx, Energy: f_check * l_check);
    println!("  dim!(ctx, Energy: F*d) ✓ = {}", w_check);

    // Power: Energy / Time
    let pw_check = symplex::dim!(ctx, Power: w_check / t_check);
    println!("  dim!(ctx, Power: E/t) ✓ = {}", pw_check);

    // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    println!("\n── Compile-Time Formula Verification (const_assert_dim!) ──");
    println!("  ✓ F = ma   (Mass × Acceleration = Force)");
    println!("  ✓ E = Fd   (Force × Length = Energy)");
    println!("  ✓ P = E/t  (Energy / Time = Power)");
    println!("  ✓ V = IR   (Current × Resistance = Voltage)");
    println!("  ✓ P = IV   (Current × Voltage = Power)");
    println!("  ✓ τ = Iα   (MomentOfInertia × AngularAcceleration = Torque)");
    println!("  (All verified at compile time — see top of file)");

    println!("\n── Physical Constants ──");
    {
        use symplex::quantities::unit::*;
        let c = SPEED_OF_LIGHT.constant(&ctx);
        let m = Mass::symbol(&ctx, "m").unwrap();
        let energy = symplex::dim!(ctx, Energy: m * c * c);
        println!("  E = mc² = {}", energy);
        println!("  (Displays symbolically — 'c' not '299792458')");
        println!(
            "  E(m=1kg) = {:.3e} J",
            energy
                .subs(&m, &(ctx.int(1) * KILOGRAM))
                .si()
                .eval_f64()
                .unwrap()
        );
    }

    println!("\n✓ All dimensional checks passed!");
}
