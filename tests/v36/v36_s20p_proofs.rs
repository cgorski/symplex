//! Tests of session 20, 0.62.0, lanes P1 and P2: proved error bounds of evaluation routes.
//! Every test says what was wrong before and names its oracle.
//!
//! "Before" is 0.61.0, release build.
//!
//! No printed digit was wrong before: the error bounds of these routes were
//! estimates (a margin of guard bits, checked by tests), and are now derived
//! from a cited theorem and the rounding of what is summed.  The tests here
//! hold the printed digits where such a bound would show if it were wrong: the
//! last digits of long values, and what is left after 50 to 70 leading bits
//! cancel.  The bounds themselves, and that a wrong term count lies outside
//! them, are tested beside the routes (`src/transforms/evalf/{constants, gamma,
//! elliptic}.rs`), which are not reachable from here.
//!
//! The oracle everywhere is mpmath 1.3.0 at `mp.prec = 6000` and `9000` (equal
//! to 5,000 bits), printed with `nstr(x, digits, strip_zeros=False)`.

use symplex::prelude::*;

fn digits(ctx: &Context, text: &str, n: u32) -> String {
    ctx.parse(text).unwrap().eval_decimal(n).unwrap()
}

/// `γ` (`+euler`) and `G` (`+catalan`): the last 40 digits of 100, 308, 617
/// and 1,000.  Before: the same digits, from a stopping rule without a proof
/// (Brent and McMillan's `e^(−4n)` was assumed, and 30 and 32 guard bits).
#[test]
fn the_last_digits_of_the_two_constants() {
    let ctx = Context::new();
    for (name, n, tail) in [
        (
            "EulerGamma",
            100,
            "2348848677267776646709369470632917467495",
        ),
        (
            "EulerGamma",
            308,
            "2992135478614669402960432542151905877554",
        ),
        (
            "EulerGamma",
            617,
            "3949576389065729679296010090151251959509",
        ),
        (
            "EulerGamma",
            1000,
            "7364288253954925873629596133298574739302",
        ),
        ("Catalan", 100, "1196217630197762547694793565129261151062"),
        ("Catalan", 308, "4488380787337048990086477511322599713434"),
        ("Catalan", 617, "9365977194096872684444166804621624339865"),
        ("Catalan", 1000, "8709792455479119092126201854803963934243"),
    ] {
        let v = digits(&ctx, name, n);
        assert!(
            v.ends_with(tail),
            "{name} at {n} digits ends in {}",
            &v[v.len() - 40..]
        );
    }
}

/// `γ` and `G` less their first 50, 60 and 70 bits, `floor(x·2^k)/2^k`: what
/// is left shows the error of the constant itself.  Before: the same digits,
/// which rested on the estimate.
#[test]
fn what_is_left_of_a_constant_after_a_cancellation() {
    let ctx = Context::new();
    for (name, k, leading, want) in [
        (
            "EulerGamma",
            50,
            "649887063340739",
            "1.060793873100850089421581871679711735988e-16",
        ),
        (
            "EulerGamma",
            60,
            "665484352860916858",
            "2.612552754997761830307938030648625636495e-19",
        ),
        (
            "EulerGamma",
            70,
            "681455977329578862900",
            "3.691277454516785977504728555328393376886e-22",
        ),
        (
            "Catalan",
            50,
            "1031285577155179",
            "5.588590707340932538283721108000629221343e-16",
        ),
        (
            "Catalan",
            60,
            "1056036431006903940",
            "2.78111469561369427732427791868952407704e-19",
        ),
        (
            "Catalan",
            70,
            "1081381305351069634888",
            "2.846628619589165180180116460298441511417e-22",
        ),
    ] {
        let v = digits(&ctx, &format!("{name} - {leading}/2^{k}"), 40);
        assert_eq!(v, want, "{name}, {k} bits");
    }
}

/// `ln Γ` and `Γ` at arguments where Stirling's sum changes its shift (`73⅓`,
/// `74 − 10⁻³⁰`), next to the zeros of `ln Γ` and next to poles of `Γ`
/// (`loggamma(…)`, `gamma(…)`).  Before: the same digits; the bound of the
/// remainder was stated and its hypotheses were not checked.
#[test]
fn log_gamma_at_a_switch_and_next_to_zeros_and_poles() {
    let ctx = Context::new();
    for (text, want) in [
        (
            "loggamma(73+1/3)",
            "240.40701949113417707458211140768535685081138826208",
        ),
        (
            "loggamma(74-1/10^30)",
            "243.26884900298271418285726294861702230853795601584",
        ),
        (
            "loggamma(1+1/10^25)",
            "-5.7721566490153286060651200783569908863083751231917e-26",
        ),
        (
            "loggamma(2-1/10^25)",
            "-4.2278433509846713939348787767089422654651884043932e-26",
        ),
        (
            "gamma(-7+1/10^30)",
            "-198412698412698412698412698.41309834156308643055487",
        ),
        (
            "gamma(1/10^40)",
            "9999999999999999999999999999999999999999.4227843351",
        ),
    ] {
        assert_eq!(digits(&ctx, text, 50), want, "{text}");
    }
}

/// The complete and incomplete elliptic integrals end in Carlson's series
/// (`ellipk(mpf(999)/1000)`, `ellipe(mpf(1)/3)`, `ellipf(1, mpf(1)/2)`,
/// `ellippi(mpf(1)/3, mpf(1)/2)`, `ellipk(1 + 2j)`).  Before: the same digits;
/// the truncation was bounded and the rounding of the series was not.
#[test]
fn elliptic_integrals_by_carlsons_series() {
    let ctx = Context::new();
    for (text, want) in [
        (
            "elliptic_k(999/1000)",
            "4.84113256055029703033910406460712322145527027349711663711802",
        ),
        (
            "elliptic_e(1/3)",
            "1.43031525717221972392252841453228373029445090740888660933456",
        ),
        (
            "elliptic_f(1, 1/2)",
            "1.08321677284516875044413245156531468784894664140531165679782",
        ),
        (
            "elliptic_pi(1/3, 1/2)",
            "2.31079499075428181544231468427818392624408195484211458793454",
        ),
    ] {
        assert_eq!(digits(&ctx, text, 60), want, "{text}");
    }
    let v = digits(&ctx, "elliptic_k(1 + 2*I)", 50);
    for part in [
        "1.2396974481062428009980125825657313280967655140315",
        "0.56499309875753760465472833796113161631059413224439",
    ] {
        assert!(v.contains(part), "{v}");
    }
}
