//! Tests of block 22 (0.64.0), lane P: five more evaluation routes with a proved error bound.
//! Every test says what was wrong before and names its oracle.
//!
//! "Before" is 0.63.0, release build.
//!
//! The bounds themselves, and that a wrong term count lies outside them, are
//! tested beside the routes (`src/transforms/evalf/{incgamma, expint, erf,
//! cspecial, bessel}.rs`), which are not reachable from here.
//!
//! The oracle everywhere is mpmath 1.3.0 at `mp.prec = 6000` and `9000` (equal
//! digits), printed with `nstr(x, digits)`.

use symplex::prelude::*;

fn check(rows: &[(&str, u32, &str)]) {
    let ctx = Context::new();
    for &(text, digits, want) in rows {
        let got = ctx.parse(text).unwrap().eval_decimal(digits).unwrap();
        assert_eq!(got, want, "{text} at {digits} digits");
    }
}

/// `J_ν`, `I_ν` at an order next to a negative integer `−n`: the terms of the
/// ascending series fall, and rise again at the pole of `Γ` (`1/(ν + n)`).
/// Before, the series stopped at the first negligible term:
/// `besselj(-75+1/2^350,6)` was `2.678…4044676615…e-34` (wrong from the 41st
/// digit of 100), `besselj(-90+1/2^350,10)` wrong from the 44th,
/// `besseli(-90+1/2^350,12)` was `-4.4495269316571201244953491555…e-40` (from
/// the 29th), `besseli(-30+1/2^350,1/8)` wrong from the 31st, and
/// `besselk(-50+1/2^350,1)`, a difference of two such series, from the 51st.
/// The other rows were right and stay.
///
/// Oracle: mpmath, `besselj(-75 + mpf(2)**-350, 6)`, `besseli(…)`,
/// `besselk(…)`; `besselj(-75+1/2^350,6)` and `besseli(-30+1/2^350,1/8)` also
/// from the series in exact rational arithmetic.
#[test]
fn bessel_functions_next_to_a_negative_integer_order() {
    check(&[
        (
            "besselj(-75+1/2^350,6)",
            100,
            "2.67806783190423812204220593545748940446744376231908250841315921335464683692968904449811159505142129e-34",
        ),
        (
            "besselj(-90+1/2^350,10)",
            100,
            "-1.180545651497053000111116035688266724432578789338561445462200856446770492911918569155177790100369322e-32",
        ),
        (
            "besselj(-50+1/2^200,1)",
            50,
            "-428372343765206619.87481610489806841527142928896251",
        ),
        (
            "besseli(-90+1/2^350,12)",
            100,
            "-4.449526931657120124495349155454914697298942233153122484236839039401329617142734119793933389207739309e-40",
        ),
        (
            "besseli(-30+1/2^350,1/8)",
            100,
            "-5.123671988221393791807055075532277495657801860390233739080879274675062151267818975330542826644494452e-39",
        ),
        (
            "besselk(-50+1/2^350,1)",
            100,
            "340689685416170204458284028318033982656766854078891982621031161594479149686449.9800080095960482911871",
        ),
        (
            "besseli(-40+1/2^150,1/2)",
            30,
            "-17250012347564184239124384.1702",
        ),
        (
            "besselj(-20-1/2^60,3)",
            40,
            "3.573304938327493585115159215278368511852e-5",
        ),
    ]);
}

/// The last digits of `Γ(s, x)` at the edge of the fraction's domain (`x = s +
/// 1`), of `Si`, `Ci` on both sides of the switch to the asymptotic expansion
/// (`x ≈ 486` at 200 digits) and of `erf` likewise (`x ≈ 12` at 100 digits).
/// Before: the same digits, from estimated bounds.
///
/// Oracle: mpmath, `gammainc(s, x)`, `si(x)`, `ci(x)`, `erf(x)`.
#[test]
fn the_last_digits_of_the_proved_routes() {
    check(&[
        (
            "uppergamma(1/2,3/2)",
            100,
            "0.147582513204096418780879118045110079945997725582779334872824730309290369725213954425034718475654696",
        ),
        (
            "uppergamma(-1/4,1)",
            300,
            "0.196986510434943018098652764691919474393057741513213804002649551808253725915318157537307710847234435571694422881803472653944374525033340082874756681470892326787702484678220619576388070801247499563073988405033960014324829955141767873291995309679794074717971534724637476709184017595143643196043412105317",
        ),
        (
            "uppergamma(1001/2,1003/2)",
            60,
            "2.59806557192257748457354522351030584423310137633775792751794e1132",
        ),
        (
            "Si(485)",
            200,
            "1.5700351352722351204900273692558072223994915154176854759303565394991352170867614589088827759343542341498024153268155697106927152702758871563375224655737106448941245906966116181088457568058192063210766",
        ),
        (
            "Si(487)",
            200,
            "1.5728470231226116647814923245533469085081930160862013115556322079929017690327812145262537377898793447296820847707693367209733944066280977559834569186145973118225684901842999100675917275275600654900001",
        ),
        (
            "Ci(485)",
            200,
            "0.0019161894618978246622572860991017241610680702349327374039694195418002360987736895669757356299809895943207035908964115314897405718907780551714654158376924848155307270679010413021475584364508930013116389",
        ),
        (
            "Ci(487)",
            200,
            "-0.00010485175214329957931985468597915060965213751785808912493610897513814430365008434872135087189278224918915923664944692800501142514270350276868248650080541280786127655549249820831817753631729993631928332",
        ),
        (
            "erf(47/4)",
            100,
            "0.999999999999999999999999999999999999999999999999999999999999947513639029914583288420168160282652507",
        ),
        (
            "erf(1/10^40)",
            100,
            "1.128379167095512573896158903121545171688101258657997713688171443421284936882986825212223430085839481e-40",
        ),
        (
            "erf(49/4)",
            100,
            "0.9999999999999999999999999999999999999999999999999999999999999999996905873259459790145762970385531687",
        ),
    ]);
}

/// The imaginary parts on the cut, far below the modulus (`10^231` beside
/// `10^(−54)` in the first row).  Before: the same digits; that the closed forms
/// keep their bits was assumed.
///
/// Oracle: mpmath at 6,000 bits (`im(expint(-63/2, -535))` is 0 there at 600
/// bits), `-pi*x**39/factorial(39)`, `-pi/factorial(30)`.
#[test]
fn imaginary_parts_on_the_cut() {
    check(&[
        (
            "im(expint(-63/2,-535))",
            30,
            "-9.87193866549036573089752768216e-55",
        ),
        (
            "im(expint(40,-1/3))",
            30,
            "-3.80045733863377524628395738934e-65",
        ),
        (
            "im(uppergamma(-30,-200))",
            30,
            "-1.18437654388124534728330078047e-32",
        ),
    ]);
}

// ── Block 23 (0.65.0), lane P2: Lambert W, `I_ν`, quotients of Γ, `K` and `E`,
// `1 − 2^t` and `sin(πs/2)`.  "Before" is 0.64.0, release build. ──────────────

/// `W₋₁` just below its cut `(−∞, 0]`, left of `−1/e`.  Before, the starting
/// value forgot the side and the iteration ended on another branch:
/// `lambertw(-1/2-I/10^350,-1)` was `-0.79402… + 0.77011…*i`, which is `W₁` there,
/// `lambertw(-2/5-I/10^400,-1)` `-0.94408… + 0.40726…*i`.  The last row was right.
///
/// Oracle: Newton's iteration on `w*exp(w) - z` in mpmath from
/// `lambertw(-1/2 - 1e-9j, -1)`, the branch by `w + ln w = ln z + 2πik`.
#[test]
fn lambert_w_keeps_its_branch_next_to_the_cut() {
    check(&[
        (
            "lambertw(-1/2-I/10^350,-1)",
            20,
            "-2.7720690151530819682 - 7.499943028341875789*i",
        ),
        (
            "lambertw(-2/5-I/10^400,-1)",
            20,
            "-3.0022768960069249623 - 7.4719175329639607019*i",
        ),
        (
            "lambertw(-1/2+I/10^400,1)",
            20,
            "-2.7720690151530819682 + 7.499943028341875789*i",
        ),
    ]);
}

/// Quotients of Γ at huge arguments.  Before: `binomial(2^1000,1/3)` was
/// `1.11984…`, `binomial(2^1000,1/2^90)` `1.000000000000000000000000466…` (`n − k`
/// was rounded), `binomial(2^1000,70)` `8.3482…e-101`,
/// `rising_factorial(-10^60+sqrt(2),1/2)` an exact 0 (its argument
/// rounds to a pole of Γ), and `rising_factorial(10^400,1/2)` was refused.
///
/// Oracle: mpmath, `exp(loggamma(n+1) - loggamma(k+1) - loggamma(n-k+1))` at
/// 8,000 and 11,000 bits, `gammaprod([x+0.5], [x])`; `binomial(2^1000,70)` in
/// exact integers.
#[test]
fn gamma_quotients_of_huge_arguments() {
    check(&[
        (
            "binomial(2^1000,1/3)",
            40,
            "2.468825493842904938142900386704523664595e100",
        ),
        (
            "binomial(2^1000,1/2^90)",
            40,
            "1.000000000000000000000000560386104504149",
        ),
        (
            "rising_factorial(-10^60+sqrt(2),1/2)",
            20,
            "3.620218567107450597e30",
        ),
        ("rising_factorial(10^400,1/2)", 20, "1e200"),
        ("binomial(2^1000,70)", 20, "1.050246983897711771e20972"),
    ]);
}

/// An argument of Γ that is rounded onto a pole, or may be, is refused.  Before:
/// `rising_factorial(-5,1/10^100000)` was 1 (truly 0: a pole in the denominator
/// alone), `falling_factorial(-1/10^100000,1)` 0 (truly `-1/10^100000`, by
/// definition), and `rising_factorial(-10^400+1/3,1/2)` 0 (truly `1.732…e200`,
/// mpmath `gammaprod` at 6,000 and 9,000 bits).
#[test]
fn a_gamma_quotient_rounded_onto_a_pole_is_refused() {
    let ctx = Context::new();
    for text in [
        "rising_factorial(-5,1/10^100000)",
        "binomial(-7,1/10^100000)",
        "falling_factorial(-1/10^100000,1)",
        "rising_factorial(-10^400+1/3,1/2)",
    ] {
        let got = ctx.parse(text).unwrap().eval_decimal(20);
        assert!(got.is_err(), "{text}: {got:?}");
    }
}

/// `K` and `E` next to `m = 1`, and `I_ν(x)` where `(x/2)^ν` has an exponent of
/// 31 bits.  Before: the same digits; the bounds were assumed.
///
/// Oracle: mpmath at 6,000 and 9,000 bits, `ellipk(1 - mpf(2)**-100)`,
/// `ellipe(…)`, `besseli(mpf(19999)/2, 3*mpf(2)**-190000)`.
#[test]
fn values_with_a_bound_derived_in_block_23() {
    check(&[
        (
            "elliptic_k(1-1/2^100)",
            60,
            "36.0436533891171560896960703158320926819597045712351970958654",
        ),
        (
            "elliptic_e(1-1/2^100)",
            60,
            "1.00000000000000000000000000001401949929370042195520069532148",
        ),
        (
            "besseli(19999/2,3*2^(-190000))",
            60,
            "2.87276196724071799816793638891039193683596277505753200461382e-571962291",
        ),
    ]);
}
