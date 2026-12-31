//! The less common stories that the types cover.  Oracles as in
//! `stories_common.rs`.

use symplex::prelude::*;
use symplex::quantities::{unit::*, *};

type R = Result<(), SymplexError>;

const KMH: Unit<kind::Velocity> = KILOMETER.per(HOUR).named();

#[test]
fn torque_and_energy_stay_apart() {
    let product = 2.0 * NEWTON * (3.0 * METER);
    assert_eq!(Torque::of(product).to_string(), "6 N·m");
    assert_eq!(Energy::of(product).to_string(), "6 J");
    // The way from one to the other is said aloud.
    let work = Energy::of(Torque::of(product).unnamed() * (0.5 * REVOLUTION));
    assert!(work.is_close(6.0 * std::f64::consts::PI * JOULE, 1e-15));
}

#[test]
fn gauge_and_absolute_pressure() {
    let ctx = Context::new();
    let gauge = ctx.int(200) * KILOPASCAL;
    let air = AbsolutePressure::above_zero(ctx.int(1) * ATMOSPHERE);
    let inside: AbsolutePressure = &air + &gauge;
    assert_eq!(inside.to_string(), "301325 [Pa]");
    let back: Pressure = &inside - &air;
    assert!(back.equals(&gauge).is_true());
}

/// The escape speed of the earth, √(2·G·M/r) = 11186.165197346223 m/s, from
/// the integral of the attraction to infinity.
#[test]
fn an_integral_to_infinity() -> R {
    let ctx = Context::new();
    quantities!(ctx; r: Length [Positive], r0: Length [Positive], m: Mass [Positive]);
    let mass = ctx.int(59_722) * ctx.int(10).powi(20) * KILOGRAM;
    let gm = &(ctx.int(1) * GRAVITATIONAL_CONSTANT) * &mass;
    let pull = Force::of(&gm * &m / &r.pow::<2>());
    let energy = Energy::of(pull.try_integrate_definite(&r, &r0, &Length::infinity(&ctx))?);
    let speed = Velocity::of((2 * &energy / &m).sqrt());
    let v = speed.subs(&r0, &(ctx.int(6371) * KILOMETER)).simplify();
    let v = v.si().eval_f64()? * (METER / SECOND);
    assert!(
        v.is_close(11_186.165_197_346_223 * (METER / SECOND), 1e-14),
        "{v}"
    );
    Ok(())
}

/// 13.12 + 0.6215·T − 11.37·v^0.16 + 0.3965·T·v^0.16 with °C and km/h.
#[test]
fn a_rule_of_thumb_with_fixed_units() {
    let (air, wind) = (-10.0 * CELSIUS, 30.0 * KMH);
    let (t, v) = (air.in_unit(CELSIUS), wind.in_unit(KMH).powf(0.16));
    let felt = (13.12 + 0.6215 * t - 11.37 * v + 0.3965 * t * v) * CELSIUS;
    let felt = felt.in_unit(CELSIUS);
    assert!((felt - -19.520_498_033_387_73).abs() < 1e-10, "{felt}");
}

#[test]
fn an_impedance_keeps_its_unit() {
    let ctx = Context::new();
    let i = Ratio::from_si(ctx.i_unit());
    let reactance = Resistance::of(ctx.int(4) * OHM * i);
    let z = ctx.int(3) * OHM + reactance;
    assert_eq!(z.abs().simplify().to_string(), "5 [Ω]");
}

/// 1.12·σ·√(π·a) for 250 MPa and 2 mm: 22.194633 MPa·√m.
#[test]
fn a_fracture_toughness_in_mpa_root_m() {
    const MPA_ROOT_M: Unit<kind::FractureToughness> = MEGAPASCAL.times(METER.sqrt()).named();
    let crack = std::f64::consts::PI * (2.0 * MILLIMETER);
    let k = FractureToughness::of(1.12 * (250.0 * MEGAPASCAL) * crack.sqrt());
    assert_eq!(
        format!("{:.6} {MPA_ROOT_M}", k.in_unit(MPA_ROOT_M)),
        "22.194633 MPa·√m"
    );
    let ctx = Context::new();
    assert_eq!(
        (ctx.int(1) * KILOMETER.sqrt()).si(),
        &(ctx.int(10).sqrt() * 10)
    );
}

#[test]
fn a_noise_density_in_volts_per_root_hertz() {
    const NV_PER_ROOT_HZ: Unit<kind::VoltageNoise> = NANOVOLT.per(HERTZ.sqrt()).named();
    let noise = 4.0 * NV_PER_ROOT_HZ;
    let over_10_khz = Voltage::of(noise * (10.0 * KILOHERTZ).sqrt());
    assert!(over_10_khz.is_close(400.0 * NANOVOLT, 1e-15));
}

/// pint: `Quantity(0.51099895069, "MeV/c^2").to("kg")` = 9.109383713868747e-31.
#[test]
fn a_mass_in_mev_per_c2() -> R {
    const MEV_PER_C2: Unit<kind::Mass> = MEGAELECTRONVOLT.per(SPEED_OF_LIGHT.pow::<2>()).named();
    let electron = 0.510_998_950_69 * MEV_PER_C2;
    assert!(electron.is_close(9.109_383_713_868_747e-31 * KILOGRAM, 1e-15));
    let ctx = Context::new();
    let exact = ctx.rational(51_099_895_069, 100_000_000_000) * MEV_PER_C2;
    assert_eq!(exact.show(KILOGRAM, 9)?, "9.10938371e-31 kg");
    Ok(())
}

#[test]
fn doses_and_activities_are_chosen_by_a_word() {
    let absorbed = AbsorbedDose::choose(0.2 * JOULE / (4.0 * KILOGRAM));
    assert_eq!(absorbed.to_string(), "0.05 Gy");
    let source = Activity::decays(3.7e10 / (1.0 * SECOND));
    assert_eq!(source.in_unit(CURIE), 1.0);
    let spin = AngularAcceleration::radians(6.0 * RADIAN_PER_SECOND / (2.0 * SECOND));
    assert_eq!(spin.to_string(), "3 rad/s²");
}

/// Documented as a limit: radians count as a pure number, so ω passes for f.
#[test]
fn planck_times_an_angular_velocity_is_not_caught() {
    let f = 5e14 * HERTZ;
    let right = Energy::of(1.0 * PLANCK * f);
    let wrong = Energy::of(1.0 * PLANCK * f.to_angular_velocity());
    let factor = Ratio::of(wrong / right).number();
    assert!((factor - std::f64::consts::TAU).abs() < 1e-14, "{factor}");
    let also_right = Energy::of(1.0 * REDUCED_PLANCK * f.to_angular_velocity());
    assert!(also_right.is_close(right, 1e-15));
}

#[test]
fn a_step_of_a_simulation() {
    let (mut x, mut v) = (Length::<f64>::ZERO, Velocity::<f64>::ZERO);
    let dt = 1.0 * MILLISECOND;
    for _ in 0..1000 {
        v += 1.0 * STANDARD_GRAVITY * dt;
        x += v * dt;
    }
    // g·dt²·(1 + … + 1000) = 9.80665·1e-6·500500
    assert!(x.is_close(4.908_228_325 * METER, 1e-12), "{x}");
    x -= 1.0 * METER;
    x *= 2.0;
    x /= 4.0;
    assert!(x.is_close(1.954_114_162_5 * METER, 1e-12), "{x}");
}
