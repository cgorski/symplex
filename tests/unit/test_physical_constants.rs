//! Integration tests for physical constants with units.

use symplex::prelude::*;
use symplex::quantities::{unit::*, *};

#[test]
fn e_mc_squared_symbolic_display() {
    let ctx = Context::new();
    let m = Mass::symbol(&ctx, "m").unwrap();
    let c = SPEED_OF_LIGHT.constant(&ctx);
    // Build E = m·c² using raw expressions, then wrap as Energy
    let e = Energy::from_si(m.si() * c.si() * c.si());
    let display = format!("{}", e.si());
    assert!(
        display.contains("c"),
        "Should display symbolically with c: {display}"
    );
}

#[test]
fn e_mc_squared_numerical() {
    let ctx = Context::new();
    let c = SPEED_OF_LIGHT.constant(&ctx);
    let m = ctx.int(1) * KILOGRAM;
    let e = Energy::from_si(m.si() * c.si() * c.si());
    let val = e.si().eval_f64().unwrap();
    let expected = 299792458.0_f64.powi(2);
    assert!(
        (val - expected).abs() / expected < 1e-10,
        "E = {val}, expected {expected}"
    );
}

#[test]
fn photon_energy_e_equals_hf() -> Result<(), SymplexError> {
    let ctx = Context::new();
    // E = hf: an action (M·L²·T⁻¹) times a frequency (T⁻¹) is an energy.
    let f = Frequency::symbol(&ctx, "f")?;
    let e: Energy = Energy::of(PLANCK.constant(&ctx) * &f);
    assert_eq!(e.to_string(), "f*h_P [J]");
    Ok(())
}

#[test]
fn thermal_energy_kb_t() -> Result<(), SymplexError> {
    let ctx = Context::new();
    let t = Temperature::symbol(&ctx, "T")?;
    // k_B·T is an energy (M·L²·T⁻²·Θ⁻¹ × Θ); a temperature enters a product
    // as the distance from absolute zero.
    let e: Energy = Energy::of(BOLTZMANN.constant(&ctx) * t.absolute());
    assert_eq!(e.to_string(), "T*k_B [J]");
    Ok(())
}

#[test]
fn constant_derivative_is_zero() {
    let ctx = Context::new();
    let c = SPEED_OF_LIGHT.constant(&ctx);
    let h = PLANCK.constant(&ctx);
    symplex::syms!(ctx; x);
    let dc = c.si().diff(&x);
    let dh = h.si().diff(&x);
    assert!(
        dc.is_zero().unwrap_or(false) || format!("{}", dc) == "0",
        "d/dx(c) should be 0, got {dc}"
    );
    assert!(
        dh.is_zero().unwrap_or(false) || format!("{}", dh) == "0",
        "d/dx(h) should be 0, got {dh}"
    );
}

#[test]
fn gravitational_force() {
    let ctx = Context::new();
    let g_const = GRAVITATIONAL_CONSTANT.constant(&ctx);
    symplex::syms!(ctx; m1, m2, r);
    // F = G·m1·m2/r² — raw expression arithmetic (no type-level dimension check)
    let f_expr = g_const.si() * &m1 * &m2 / &r.powi(2);
    let display = format!("{}", f_expr);
    assert!(
        display.contains("G"),
        "F=Gm1m2/r² should contain G: {display}"
    );
}

#[test]
fn speed_of_light_value() {
    let ctx = Context::new();
    let c = SPEED_OF_LIGHT.constant(&ctx);
    let val = c.si().eval_f64().unwrap();
    assert!(
        (val - 299_792_458.0).abs() < 1.0,
        "c should be 299792458 m/s, got {val}"
    );
}

#[test]
fn planck_constant_value() {
    let ctx = Context::new();
    let h = PLANCK.constant(&ctx);
    let val = h.si().eval_f64().unwrap();
    let expected = 6.62607015e-34;
    assert!(
        (val - expected).abs() / expected < 1e-10,
        "h should be ~6.626e-34, got {val}"
    );
}

#[test]
fn boltzmann_constant_value() {
    let ctx = Context::new();
    let kb = BOLTZMANN.constant(&ctx);
    let val = kb.si().eval_f64().unwrap();
    let expected = 1.380649e-23;
    assert!(
        (val - expected).abs() / expected < 1e-10,
        "k_B should be ~1.381e-23, got {val}"
    );
}

#[test]
fn elementary_charge_value() {
    let ctx = Context::new();
    let e = ELEMENTARY_CHARGE.constant(&ctx);
    let val = e.si().eval_f64().unwrap();
    let expected = 1.602176634e-19;
    assert!(
        (val - expected).abs() / expected < 1e-10,
        "e should be ~1.602e-19, got {val}"
    );
}

#[test]
fn standard_gravity_value() {
    let ctx = Context::new();
    let g = STANDARD_GRAVITY.constant(&ctx);
    let val = g.si().eval_f64().unwrap();
    assert!(
        (val - 9.80665).abs() < 1e-10,
        "g₀ should be 9.80665, got {val}"
    );
}

#[test]
fn avogadro_constant_value() {
    let ctx = Context::new();
    let na = AVOGADRO.constant(&ctx);
    let val = na.si().eval_f64().unwrap();
    let expected = 6.02214076e23;
    assert!(
        (val - expected).abs() / expected < 1e-10,
        "N_A should be ~6.022e23, got {val}"
    );
}

#[test]
fn constant_in_product_preserves_symbol() {
    let ctx = Context::new();
    let c = SPEED_OF_LIGHT.constant(&ctx);
    symplex::syms!(ctx; x);
    let cx = c.si() * &x;
    let display = format!("{}", cx);
    assert!(
        display.contains("c"),
        "c*x should display with c symbol: {display}"
    );
}

#[test]
fn constant_survives_simplify() {
    let ctx = Context::new();
    let c = SPEED_OF_LIGHT.constant(&ctx);
    symplex::syms!(ctx; x, y);
    let expr = c.si() * &x + c.si() * &y;
    let simplified = expr.simplify();
    let display = format!("{}", simplified);
    assert!(
        display.contains("c"),
        "simplify should preserve c: {display}"
    );
}

#[test]
fn constant_diff_in_product() {
    let ctx = Context::new();
    let c = SPEED_OF_LIGHT.constant(&ctx);
    symplex::syms!(ctx; x);
    let cx = c.si() * &x;
    let d = cx.diff(&x);
    // d/dx(c*x) = c
    let display = format!("{}", d);
    assert!(
        display.contains("c"),
        "d/dx(c*x) should contain c: {display}"
    );
}

#[test]
fn multiple_constants_in_expression() {
    // Build h * c — both should display as their symbols
    let ctx = Context::new();
    let h = PLANCK.constant(&ctx);
    let c = SPEED_OF_LIGHT.constant(&ctx);
    let product = h.si() * c.si();
    let display = format!("{}", product);
    assert!(
        display.contains("h") && display.contains("c"),
        "h*c should contain both symbols: {display}"
    );
}

#[test]
fn gravitational_constant_value() {
    let ctx = Context::new();
    let g = GRAVITATIONAL_CONSTANT.constant(&ctx);
    let val = g.si().eval_f64().unwrap();
    let expected = 6.67430e-11;
    assert!(
        (val - expected).abs() / expected < 1e-4,
        "G should be ~6.674e-11, got {val}"
    );
}
