//! Engineering Units — motor design, imperial conversions, and code generation.
//!
//! Demonstrates a practical engineering workflow with compile-time dimensional
//! analysis, exact imperial unit conversions, and code generation with uom types.
//!
//! Run with: cargo run --example units_engineering

use symplex::prelude::*;
use symplex::quantities::{unit::*, *};

fn main() {
    println!("═══════════════════════════════════════════════════════════════");
    println!("   Engineering Units — Motor Design & Imperial Conversions");
    println!("═══════════════════════════════════════════════════════════════\n");

    section_1_motor_specs();
    section_2_power_analysis();
    section_3_imperial_conversions();
    section_4_unit_conversion_showcase();
    section_5_codegen_with_uom();

    println!("═══════════════════════════════════════════════════════════════");
    println!("   ✓ All computations dimension-checked. All conversions exact.");
    println!("═══════════════════════════════════════════════════════════════");
}

fn section_1_motor_specs() {
    let ctx = Context::new();
    println!("── 1. DC Motor Specification ──\n");

    // Define motor parameters with units
    let v_rated = ctx.int(24) * VOLT; // 24 V
    let i_rated = ctx.int(10) * AMPERE; // 10 A
    let r_wind = ctx.rational(12, 10) * OHM; // 1.2 Ω
    let l_wind = ctx.rational(5, 1000) * HENRY; // 5 mH

    println!("  Rated voltage:  {}", v_rated);
    println!("  Rated current:  {}", i_rated);
    println!("  Winding R:      {}", r_wind);
    println!("  Winding L:      {}", l_wind);

    // Ohm's law: V = IR (compile-time dimension check)
    let v_drop = symplex::dim!(ctx, Voltage: i_rated * r_wind);
    println!("\n  Voltage drop across winding: V = IR = {}", v_drop);

    // Back-EMF voltage
    let v_bemf: Voltage = &v_rated - &v_drop;
    println!("  Back-EMF voltage: V_bemf = V_rated - IR = {}", v_bemf);
    println!();
}

fn section_2_power_analysis() {
    let ctx = Context::new();
    println!("── 2. Power Analysis ──\n");

    let v = ctx.int(24) * VOLT;
    let i = ctx.int(10) * AMPERE;
    let r = ctx.rational(12, 10) * OHM;

    // Input power: P_in = I × V  (Current × Voltage → Power, dimension-checked via dim!)
    let p_in = symplex::dim!(ctx, Power: i * v);
    println!("  P_in = V × I = {}", p_in);

    // Copper losses: P_loss = I²R = I × (I × R) = I × V_drop
    let v_drop = symplex::dim!(ctx, Voltage: i * r);
    let p_loss = symplex::dim!(ctx, Power: i * v_drop);
    println!("  P_loss = I²R = {}", p_loss);

    // Mechanical power: P_mech = P_in - P_loss
    let p_mech: Power = &p_in - &p_loss;
    println!("  P_mech = P_in - P_loss = {}", p_mech);

    // Efficiency
    let p_mech_f64 = p_mech.si().eval_f64().unwrap();
    let p_in_f64 = p_in.si().eval_f64().unwrap();
    println!(
        "\n  Efficiency = P_mech/P_in = {}/{} = {}%",
        p_mech.si(),
        p_in.si(),
        (p_mech_f64 / p_in_f64 * 100.0) as i32
    );

    // Convert to horsepower (exact!)
    let one = ctx.int(1);
    let hp_factor = (&one * HORSEPOWER).si().eval_f64().unwrap();
    println!("  P_mech = {:.3} hp", p_mech_f64 / hp_factor);
    println!();
}

fn section_3_imperial_conversions() {
    let ctx = Context::new();
    println!("── 3. Imperial Conversions (all exact!) ──\n");

    let one = ctx.int(1);

    // Every conversion is an exact rational — no floating point
    println!("  Force:");
    println!(
        "    1 lbf = {} N",
        (&one * POUND_FORCE).rewrite(|e| e.eval())
    );
    println!(
        "    1 kgf = {} N",
        (&one * KILOGRAM_FORCE).rewrite(|e| e.eval())
    );

    println!("  Pressure:");
    println!("    1 psi  = {} Pa", (&one * PSI).rewrite(|e| e.eval()));
    println!("    1 torr = {} Pa", (&one * TORR).rewrite(|e| e.eval()));

    println!("  Energy:");
    println!("    1 BTU  = {} J", (&one * BTU).rewrite(|e| e.eval()));
    println!("    1 cal  = {} J", (&one * CALORIE).rewrite(|e| e.eval()));
    println!(
        "    1 ft·lbf = {} J",
        (&one * FOOT_POUND).rewrite(|e| e.eval())
    );

    println!("  Volume:");
    println!(
        "    1 US gal = {} m³",
        (&one * US_GALLON).rewrite(|e| e.eval())
    );
    println!(
        "    1 US gal = {:.6} L",
        (&one * US_GALLON).si().eval_f64().unwrap() * 1000.0
    );
    println!(
        "    1 imp gal = {} m³",
        (&one * IMPERIAL_GALLON).rewrite(|e| e.eval())
    );

    println!("  Speed:");
    println!(
        "    60 mph = {} m/s",
        Velocity::of(ctx.int(60) * (MILE / HOUR)).rewrite(|e| e.eval())
    );
    println!("    1 knot = {} m/s", (&one * KNOT).rewrite(|e| e.eval()));

    println!("  Mass:");
    println!("    1 slug = {} kg", (&one * SLUG).rewrite(|e| e.eval()));
    println!("    1 oz = {} kg", (&one * OUNCE).rewrite(|e| e.eval()));

    println!();
}

fn section_4_unit_conversion_showcase() {
    let ctx = Context::new();
    println!("── 4. Real-World Conversions ──\n");

    // Tire pressure: 32 psi → kPa
    let tire_psi = ctx.int(32);
    let tire_pa = &tire_psi * PSI;
    println!(
        "  Tire pressure: 32 psi = {:.1} kPa",
        tire_pa.si().eval_f64().unwrap() / 1000.0
    );

    // Speed limit: 65 mph → km/h
    let speed_mph = ctx.int(65);
    let speed_ms = Velocity::of(&speed_mph * (MILE / HOUR));
    println!(
        "  Speed limit: 65 mph = {:.1} km/h",
        speed_ms.si().eval_f64().unwrap() * 3.6
    );

    // Engine power: 200 hp → kW
    let engine_hp = ctx.int(200);
    let engine_w = &engine_hp * HORSEPOWER;
    println!(
        "  Engine power: 200 hp = {:.1} kW",
        engine_w.si().eval_f64().unwrap() / 1000.0
    );

    // Fuel tank: 15 US gallons → liters
    let tank_gal = ctx.int(15);
    let tank_m3 = &tank_gal * US_GALLON;
    println!(
        "  Fuel tank: 15 gal = {:.1} L",
        tank_m3.si().eval_f64().unwrap() * 1000.0
    );

    // Room temperature: 72°F → K
    let temp_f = ctx.int(72);
    let temp_k = &temp_f * FAHRENHEIT;
    println!(
        "  Room temp: 72°F = {:.2} K = {:.2}°C",
        temp_k.si().eval_f64().unwrap(),
        temp_k.si().eval_f64().unwrap() - 273.15
    );

    // Standard gravity from physical constants
    let g = STANDARD_GRAVITY.constant(&ctx);
    println!(
        "\n  Standard gravity: g₀ = {} (physical constant, exact)",
        g
    );
    println!("  g₀ = {:.5} m/s²", g.si().eval_f64().unwrap());

    println!();
}

#[allow(non_snake_case)]
fn section_5_codegen_with_uom() {
    println!("── 5. Code Generation with uom Types ──\n");

    // Build a simple motor torque equation symbolically
    let ctx = Context::new();
    symplex::syms!(ctx; V, R_m, Kt);

    // Stall torque: τ = Kt·V/R
    // At stall (ω=0): I_stall = V/R, τ_stall = Kt × V/R
    let tau_stall = expr!(ctx, Kt * V / R_m);

    println!("  Stall torque: τ = Kt·V/R = {}", tau_stall);

    // Generate code with uom annotations
    use symplex::codegen::{CodegenOptions, UnitAnnotation};
    use symplex::quantities::kind::Torque;
    use symplex::quantities::unit::{METER, NEWTON, OHM, VOLT, WEBER};
    let opts = CodegenOptions::default()
        .with_units(UnitAnnotation::Uom)
        .param_unit("V", VOLT)
        .param_unit("R_m", OHM)
        .param_unit("Kt", WEBER)
        .return_unit((NEWTON * METER).named::<Torque>());

    let code = tau_stall.to_rust_fn_with_options("stall_torque", &["Kt", "V", "R_m"], &opts);

    match code {
        Ok(c) => {
            println!("  Generated function with uom types:");
            for line in c.lines().take(10) {
                println!("    {}", line);
            }
            if c.lines().count() > 10 {
                println!("    ...");
            }
        }
        Err(e) => println!("  Codegen: {:?}", e),
    }
    println!();
}
