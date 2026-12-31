//! Property-based tests for dimension invariants.

use proptest::prelude::*;
use symplex::prelude::*;
use symplex::quantities::*;

/// A context in which common physics variables have their dimensions.
fn physics() -> Context {
    let ctx = Context::new();
    for (name, dimension) in [
        ("m", Mass::dimension()),
        ("a", Acceleration::dimension()),
        ("v", Velocity::dimension()),
        ("t", Time::dimension()),
        ("x", Length::dimension()),
        ("k", Stiffness::dimension()),
        ("g", Acceleration::dimension()),
        ("F", Force::dimension()),
        ("R", Resistance::dimension()),
        ("I", Current::dimension()),
    ] {
        ctx.declare_dimension(name, dimension).expect("a new name");
    }
    ctx
}

proptest! {
    #[test]
    fn simplify_preserves_force_dimension(coeff_a in 1..50i64, coeff_b in 1..50i64) {
        let ctx = physics();
        symplex::syms!(ctx; m, a);
        // Build a Force expression: (coeff_a*m*a + coeff_b*m*a) = (coeff_a+coeff_b)*m*a
        let f = Force::from_si(((ctx.int(coeff_a) * &m * &a) + &(ctx.int(coeff_b) * &m * &a)).clone());
        let simplified = f.simplify();
        let dim = dimension_of(simplified.si()).unwrap();
        prop_assert!(
            dim == Force::dimension(),
            "simplify should preserve Force dimension, got {}", dim
        );
    }

    #[test]
    fn expand_preserves_energy_dimension(n in 2..6i64) {
        let ctx = physics();
        symplex::syms!(ctx; m, v);
        // Build Energy: n * m * v * v  (has dimension M·L²·T⁻² = Energy)
        let e = Energy::from_si(ctx.int(n) * &m * &v * &v);
        let expanded = e.rewrite(|e| e.expand());
        let dim = dimension_of(expanded.si()).unwrap();
        prop_assert!(
            dim == Energy::dimension(),
            "expand should preserve Energy dimension, got {}", dim
        );
    }

    #[test]
    fn eval_preserves_force_dimension(c in 1..100i64) {
        let ctx = physics();
        symplex::syms!(ctx; m, a);
        let f = Force::from_si(ctx.int(c) * &m * &a);
        let evaluated = f.rewrite(|e| e.eval());
        let dim = dimension_of(evaluated.si()).unwrap();
        prop_assert!(
            dim == Force::dimension(),
            "eval should preserve Force dimension, got {}", dim
        );
    }

    #[test]
    fn subs_preserves_dimension_when_value_matches(val in 1..50i64) {
        let ctx = physics();
        symplex::syms!(ctx; m, a, g);
        // F = m * a, substitute a → val * g (both Acceleration)
        let f = Force::from_si((m * &a).clone());
        let f2 = f.rewrite(|e| e.subs(&a, &(ctx.int(val) * &g)));
        let dim = dimension_of(f2.si()).unwrap();
        prop_assert!(
            dim == Force::dimension(),
            "subs with matching dimension should preserve Force, got {}", dim
        );
    }

    #[test]
    fn try_from_ex_catches_mismatch(coeff in 1..50i64) {
        let ctx = physics();
        symplex::syms!(ctx; m, v);
        // m*v has dimension Momentum (L·M·T⁻¹), not Force (L·M·T⁻²)
        let momentum_expr = &m * &v * ctx.int(coeff);
        let result = Force::try_from_ex(&momentum_expr);
        prop_assert!(
            result.is_err(),
            "try_from_ex should reject Momentum as Force"
        );
    }

    #[test]
    fn try_from_ex_accepts_correct_dimension(coeff in 1..50i64) {
        let ctx = physics();
        symplex::syms!(ctx; m, a);
        // m*a has dimension Force — should be accepted
        let force_expr = ctx.int(coeff) * &m * &a;
        let result = Force::try_from_ex(&force_expr);
        prop_assert!(
            result.is_ok(),
            "try_from_ex should accept valid Force expression, got {:?}", result.err()
        );
    }

    #[test]
    fn scalar_mul_preserves_dimension(coeff in 1..100i64) {
        let ctx = physics();
        symplex::syms!(ctx; m, a);
        let f = Force::from_si((m * &a).clone());
        let scaled = f * coeff;
        let dim = dimension_of(scaled.si()).unwrap();
        prop_assert!(
            dim == Force::dimension(),
            "scalar multiplication should preserve Force dimension, got {}", dim
        );
    }

    #[test]
    fn add_preserves_dimension(coeff_a in 1..50i64, coeff_b in 1..50i64) {
        let ctx = physics();
        symplex::syms!(ctx; m, a);
        let f1 = Force::from_si(ctx.int(coeff_a) * &m * &a);
        let f2 = Force::from_si(ctx.int(coeff_b) * &m * &a);
        let sum = &f1 + &f2;
        let dim = dimension_of(sum.si()).unwrap();
        prop_assert!(
            dim == Force::dimension(),
            "addition of Forces should preserve Force dimension, got {}", dim
        );
    }

    #[test]
    fn simplify_preserves_velocity_dimension(a in 1..50i64, b in 1..50i64) {
        let ctx = physics();
        symplex::syms!(ctx; v, t);
        let vel = Velocity::from_si(((ctx.int(a) * &v) + &(ctx.int(b) * &v)).clone());
        let simplified = vel.simplify();
        let dim = dimension_of(simplified.si()).unwrap();
        prop_assert!(dim == Velocity::dimension(),
            "simplify should preserve Velocity dimension, got {}", dim);
    }

    #[allow(non_snake_case)]
    #[test]
    fn simplify_preserves_voltage_dimension(a in 1..50i64, b in 1..50i64) {
        let ctx = physics();
        symplex::syms!(ctx; I, R);
        let v = Voltage::from_si(((ctx.int(a) * &I * &R) + &(ctx.int(b) * &I * &R)).clone());
        let simplified = v.simplify();
        let dim = dimension_of(simplified.si()).unwrap();
        prop_assert!(dim == Voltage::dimension(),
            "simplify should preserve Voltage dimension, got {}", dim);
    }

    #[test]
    fn simplify_preserves_power_dimension(coeff in 1..50i64) {
        let ctx = physics();
        symplex::syms!(ctx; m, a, v);
        let p = Power::from_si(ctx.int(coeff) * &m * &a * &v);
        let simplified = p.simplify();
        let dim = dimension_of(simplified.si()).unwrap();
        prop_assert!(dim == Power::dimension(),
            "simplify should preserve Power dimension, got {}", dim);
    }

    #[test]
    fn simplify_preserves_momentum_dimension(a in 1..50i64) {
        let ctx = physics();
        symplex::syms!(ctx; m, v);
        let p = Momentum::from_si(ctx.int(a) * &m * &v);
        let simplified = p.simplify();
        let dim = dimension_of(simplified.si()).unwrap();
        prop_assert!(dim == Momentum::dimension(),
            "simplify should preserve Momentum dimension, got {}", dim);
    }
}
