//! Engineering Units — motor design, imperial conversions, and code generation.
//!
//! Demonstrates a practical engineering workflow with compile-time dimensional
//! analysis, exact imperial unit conversions, and code generation with uom types.
//!
//! Run with: cargo run --example units_engineering

use symplex::prelude::*;
use symplex::quantities::{unit::*, *};

fn main() -> Result<(), SymplexError> {
    println!("═══════════════════════════════════════════════════════════════");
    println!("   Engineering Units — Motor Design & Imperial Conversions");
    println!("═══════════════════════════════════════════════════════════════\n");

    section_1_motor_specs();
    section_2_power_analysis()?;
    section_3_imperial_conversions()?;
    section_4_unit_conversion_showcase()?;
    section_5_codegen_with_uom();

    println!("═══════════════════════════════════════════════════════════════");
    println!("   ✓ All computations dimension-checked. All conversions exact.");
    println!("═══════════════════════════════════════════════════════════════");
    Ok(())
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
    let v_drop = dim!(ctx, Voltage: i_rated * r_wind);
    println!("\n  Voltage drop across winding: V = IR = {}", v_drop);

    // Back-EMF voltage
    let v_bemf: Voltage = &v_rated - &v_drop;
    println!("  Back-EMF voltage: V_bemf = V_rated - IR = {}", v_bemf);
    println!();
}

fn section_2_power_analysis() -> Result<(), SymplexError> {
    let ctx = Context::new();
    println!("── 2. Power Analysis ──\n");

    let v = ctx.int(24) * VOLT;
    let i = ctx.int(10) * AMPERE;
    let r = ctx.rational(12, 10) * OHM;

    // Input power: P_in = I × V  (Current × Voltage → Power, checked by the compiler)
    let p_in = dim!(ctx, Power: i * v);
    println!("  P_in = V × I = {}", p_in);

    // Copper losses: P_loss = I²R = I × (I × R) = I × V_drop
    let v_drop = dim!(ctx, Voltage: i * r);
    let p_loss = dim!(ctx, Power: i * v_drop);
    println!("  P_loss = I²R = {}", p_loss);

    // Mechanical power: P_mech = P_in - P_loss
    let p_mech: Power = &p_in - &p_loss;
    println!("  P_mech = P_in - P_loss = {}", p_mech);

    // Efficiency: a power over a power is a pure number
    let efficiency = &p_mech / &p_in;
    println!(
        "\n  Efficiency = P_mech/P_in = {}/{} = {}%",
        p_mech.in_unit(WATT),
        p_in.in_unit(WATT),
        efficiency.in_unit(PERCENT)
    );

    // In horsepower (the factor is exact)
    println!("  P_mech = {}", p_mech.show(HORSEPOWER, 3)?);
    println!();
    Ok(())
}

fn section_3_imperial_conversions() -> Result<(), SymplexError> {
    let ctx = Context::new();
    println!("── 3. Imperial Conversions (all exact!) ──\n");

    let one = ctx.int(1);

    // Every conversion is an exact rational — no floating point
    println!("  Force:");
    println!("    1 lbf = {}", &one * POUND_FORCE);
    println!("    1 kgf = {}", &one * KILOGRAM_FORCE);

    println!("  Pressure:");
    println!("    1 psi  = {}", &one * PSI);
    println!("    1 torr = {}", &one * TORR);

    println!("  Energy:");
    println!("    1 BTU  = {}", &one * BTU);
    println!("    1 cal  = {}", &one * CALORIE);
    println!("    1 ft·lbf = {}", &one * FOOT_POUND);

    println!("  Volume:");
    println!("    1 US gal = {}", &one * US_GALLON);
    println!("    1 US gal = {}", (&one * US_GALLON).show(LITER, 7)?);
    println!("    1 imp gal = {}", &one * IMPERIAL_GALLON);

    println!("  Speed:");
    println!("    60 mph = {}", Velocity::of(ctx.int(60) * (MILE / HOUR)));
    println!("    1 knot = {}", &one * KNOT);

    println!("  Mass:");
    println!("    1 slug = {}", &one * SLUG);
    println!("    1 oz = {}", &one * OUNCE);

    println!();
    Ok(())
}

fn section_4_unit_conversion_showcase() -> Result<(), SymplexError> {
    let ctx = Context::new();
    println!("── 4. Real-World Conversions ──\n");

    // A quantity is made with one unit and read in another
    let tire = ctx.int(32) * PSI;
    println!("  Tire pressure: 32 psi = {}", tire.show(KILOPASCAL, 4)?);

    let speed = Velocity::of(ctx.int(65) * (MILE / HOUR));
    println!(
        "  Speed limit: 65 mph = {}",
        speed.show(KILOMETER / HOUR, 4)?
    );

    let engine = ctx.int(200) * HORSEPOWER;
    println!("  Engine power: 200 hp = {}", engine.show(KILOWATT, 4)?);

    let tank = ctx.int(15) * US_GALLON;
    println!("  Fuel tank: 15 gal = {}", tank.show(LITER, 3)?);

    // A temperature is a place on a scale: the zero moves with the unit
    let room = ctx.int(72) * FAHRENHEIT;
    println!(
        "  Room temp: 72°F = {} = {}",
        room.show(KELVIN, 5)?,
        room.show(CELSIUS, 4)?
    );

    // Standard gravity from physical constants
    let g = STANDARD_GRAVITY.constant(&ctx);
    println!(
        "\n  Standard gravity: g₀ = {} (physical constant, exact)",
        g
    );
    println!("  g₀ = {:.5}", g.eval_f64()?);

    println!();
    Ok(())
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
