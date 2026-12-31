//! Electrical circuits with compile-time dimensional analysis.
//!
//! Demonstrates: Ohm's law, RC circuit, DC motor equation, power analysis.
//!
//! Run with: cargo run --example units_electrical

use symplex::prelude::*;
use symplex::quantities::{unit::*, *};

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();

    println!("═══════════════════════════════════════════════════════════════");
    println!("   Symplex: Electrical Circuits — Dimensional Analysis");
    println!("═══════════════════════════════════════════════════════════════\n");

    // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    // Section 1: Ohm's Law & Power
    //   V = IR, P = IV, P = I²R, dP/dI = 2IR
    //   Every product is checked at compile time.
    // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    println!("── Ohm's Law & Power ──");

    // Symbols with a kind — the compiler tracks their dimensions
    let i = Current::symbol(&ctx, "I")?;
    let r = Resistance::symbol(&ctx, "R")?;

    // V = IR — Current × Resistance → Voltage (compile-time checked!)
    let v = dim!(ctx, Voltage: i * r);
    println!("  V = I·R = {}", v);

    // P = IV — Current × Voltage → Power (compile-time checked!)
    let p = dim!(ctx, Power: i * v);
    println!("  P = I·V = {}", p);

    // Expand P = I·(I·R) to see the I²R form
    let p_expanded = p.rewrite(|e| e.expand());
    println!("  P expanded = {}", p_expanded);

    // dP/dI: a derivative divides by the unit of its variable.  W/A is a volt.
    let dp_di = Voltage::of(p.diff(&i));
    println!("  dP/dI = {} (should be 2·I·R)", dp_di);

    // Numerical evaluation: I = 3 A, R = 47 Ω
    let (i_num, r_num) = (ctx.int(3) * AMPERE, ctx.int(47) * OHM);
    println!("\n  Numerical (I=3 A, R=47 Ω):");
    println!("    V = {}", v.subs(&i, &i_num).subs(&r, &r_num));
    println!("    P = {}", p.subs(&i, &i_num).subs(&r, &r_num));
    println!("    dP/dI = {}", dp_di.subs(&i, &i_num).subs(&r, &r_num));

    // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    // Section 2: RC Circuit Time Constant
    //   τ = R·C
    //   V_C(t) = V₀·(1 − e^(−t/(R·C)))
    // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    println!("\n── RC Circuit Time Constant ──");

    let c = Capacitance::symbol(&ctx, "C")?;
    let v0 = Voltage::symbol(&ctx, "V0")?;
    let t = Time::symbol(&ctx, "t")?;

    // Time constant τ = R·C: ohm times farad is a second
    let tau = dim!(ctx, Time: r * c);
    println!("  τ = R·C = {}", tau);

    // Capacitor voltage during charging.  The exponent has to be a pure
    // number: `exp(-t)` does not compile.
    let v_cap = dim!(ctx, Voltage: v0 * (1 - exp(-t / (r * c))));
    println!("  V_C(t) = {}", v_cap);

    // Charging current: I(t) = C·dV_C/dt = (V₀/R)·e^(−t/(R·C))
    let charging = Current::of(&c * v_cap.diff(&t));
    println!("  I(t) = C·dV_C/dt = {}", charging);

    // Numerical: R = 1 kΩ, C = 100 µF, V₀ = 5 V.
    // τ = 1000 × 0.0001 = 0.1 s, so at t = τ we expect ≈ 63.2% of V₀
    let (r_num, c_num) = (ctx.int(1) * KILOOHM, ctx.int(100) * MICROFARAD);
    println!("\n  Numerical (R=1kΩ, C=100µF, V₀=5V):");
    println!("    τ = {}", tau.subs(&r, &r_num).subs(&c, &c_num));

    let v_cap_at_tau = v_cap
        .subs(&r, &r_num)
        .subs(&c, &c_num)
        .subs(&v0, &(ctx.int(5) * VOLT))
        .subs(&t, &(ctx.int(100) * MILLISECOND));
    println!("    V_C(t=0.1s = τ) = {}", v_cap_at_tau);

    // f64 check: should be ≈ 5·(1 - e⁻¹) ≈ 3.1606
    let v_cap_f64 = v_cap_at_tau.eval_f64()?;
    println!("    V_C(t=τ) ≈ {:.4} (f64, expect ≈3.1606)", v_cap_f64);

    // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    // Section 3: DC Motor Steady-State
    //   V = R·I + Ke·ω
    //   P_in = I·V, P_mech = Ke·ω·I
    //   The kinds enforce dimension correctness at every step.
    // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    println!("\n── DC Motor Steady-State ──");

    let r_motor = Resistance::symbol(&ctx, "R_m")?;
    let i_motor = Current::symbol(&ctx, "I_m")?;
    let omega = AngularVelocity::symbol(&ctx, "ω")?;

    // Back-EMF constant Ke has units of Wb (V·s/rad ≡ magnetic flux)
    let ke = MagneticFlux::symbol(&ctx, "Ke")?;

    // Resistive voltage drop: Resistance × Current → Voltage
    let v_resistive = dim!(ctx, Voltage: r_motor * i_motor);
    println!("  V_R   = R·I = {}", v_resistive);

    // Back-EMF: MagneticFlux × AngularVelocity → Voltage
    let v_emf = dim!(ctx, Voltage: ke * omega);
    println!("  V_emf = Ke·ω = {}", v_emf);

    // Total supply voltage: Voltage + Voltage → Voltage (same-type addition)
    let v_supply: Voltage = &v_resistive + &v_emf;
    println!("  V_supply = R·I + Ke·ω = {}", v_supply);

    // Input electrical power: Current × Voltage → Power
    let p_in = dim!(ctx, Power: i_motor * v_supply);
    println!("  P_in = I·V = {}", p_in);

    // Mechanical output power: Ke·ω·I
    let p_mech = dim!(ctx, Power: i_motor * v_emf);
    println!("  P_mech = Ke·ω·I = {}", p_mech);

    // Resistive loss: I²R
    let p_loss = dim!(ctx, Power: i_motor * v_resistive);
    println!("  P_loss = I²R = {}", p_loss);

    // Power balance: P_in = P_mech + P_loss, proved
    assert!(p_in.equals(&(&p_mech + &p_loss)).is_true());
    println!("  ✓ P_in = P_mech + P_loss (dimension-verified)");

    // Numerical motor example: R_m = 2 Ω, Ke = 0.05 Wb, ω = 100 rad/s
    let omega_num = ctx.int(100) * RADIAN_PER_SECOND;
    let v_emf_num = v_emf
        .subs(&ke, &(ctx.rational(5, 100) * WEBER))
        .subs(&omega, &omega_num);
    println!("\n  Numerical (R=2Ω, Ke=0.05Wb, ω=100rad/s):");
    println!("    V_emf = {}", v_emf_num);

    let i_num = ctx.int(3) * AMPERE;
    let p_mech_f64 = p_mech
        .subs(&i_motor, &i_num)
        .subs(&ke, &(ctx.int(1) * WEBER)) // approximate Ke=1 for integer check
        .subs(&omega, &omega_num)
        .eval_f64()?;
    println!("    P_mech(I=3, Ke≈1, ω=100) ≈ {:.1} (f64)", p_mech_f64);

    let p_loss_f64 = p_loss
        .subs(&i_motor, &i_num)
        .subs(&r_motor, &(ctx.int(2) * OHM))
        .eval_f64()?;
    println!("    P_loss(I=3, R=2) = {:.1} (f64)", p_loss_f64);

    // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    // Section 4: Unit Conversions
    //   A number times a unit is a quantity, kept in SI units.
    // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    println!("\n── Unit Conversions ──");

    // Current: 500 milliamps → amperes
    println!("  500 mA  = {}", ctx.int(500) * MILLIAMPERE);

    // Resistance: 4.7 kilohms → ohms
    println!("  4.7 kΩ  = {}", ctx.rational(47, 10) * KILOOHM);

    // Power: 1 horsepower → watts
    println!("  1 hp    = {}", ctx.int(1) * HORSEPOWER);

    // Frequency: 3600 turns per minute → hertz.  `RPM` measures an angular
    // velocity, 2π/60 rad/s; one turn is one cycle.
    println!("  3600 RPM = {}", (ctx.int(3600) * RPM).to_frequency());

    // Capacitance: 100 µF → farads
    println!("  100 µF  = {}", ctx.int(100) * MICROFARAD);

    // Voltage: 3300 mV → volts
    println!("  3300 mV = {}", ctx.int(3300) * MILLIVOLT);

    // Charge: 2000 mAh → coulombs
    println!("  2000 mAh = {}", ctx.int(2000) * MILLIAMPERE_HOUR);

    // Inductance: 10 mH → henrys
    println!("  10 mH   = {}", ctx.int(10) * MILLIHENRY);

    println!("\n── Physical Constants in Circuits ──");
    let e_charge = ELEMENTARY_CHARGE.constant(&ctx);
    println!("  Elementary charge: e = {}", e_charge);
    println!("  e = {}", e_charge.show(COULOMB, 11)?);

    // Energy of an electron accelerated through 1 V: 1 eV = 1.602e-19 J
    let one_volt = ctx.int(1) * VOLT;
    let energy = dim!(ctx, Energy: e_charge * one_volt);
    println!("  Energy of 1 eV = {} = {}", energy, energy.show(JOULE, 7)?);
    println!("  ... in electronvolts: {}", energy.show(ELECTRONVOLT, 6)?);

    println!("\n✓ All done!");
    Ok(())
}
