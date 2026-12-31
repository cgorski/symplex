//! Tests of block 24 (0.66.0), lane AUDIT-LP: exact linear programs, certificates and their Lean text.
//! Every test says what was wrong before and names its oracle.
//!
//! "Before" is 0.65.0, release build.
//!
//! Oracle of the forged certificates: exact arithmetic with Python's `fractions` over ℚ(i) by a checker of its own,
//! written from the documentation (`attack.py` of the lane): 282,536 changed certificates, of which 0.65.0 accepted
//! 8,890 without a proof and this version none.  Where a statement is false, a point is named.

use symplex::certificates::{
    BoxBound, BoxCertificate, HalfLineCertificate, HalfLineOutcome, PolyhedronCertificate,
    PolyhedronOpts, Ray, RealLineCertificate, SosCertificate, SosOpts, prove_nonnegative_on_box,
    prove_nonnegative_on_halfline, prove_nonnegative_on_polyhedron, prove_nonnegative_on_reals,
    prove_sos,
};
use symplex::lean::lean_ident;
use symplex::linprog::{LpProblem, LpStatus, q, qi};
use symplex::num::Rational;
use symplex::polytope::Polytope;
use symplex::prelude::*;

const X: &str = r#"{"type":"Symbol","name":"x"}"#;
const I: &str = r#"{"type":"ImaginaryUnit"}"#;

fn num(n: i64) -> String {
    format!(r#"{{"type":"Num","numer":"{n}","denom":"1"}}"#)
}

fn sum(a: &str, b: &str) -> String {
    format!(r#"{{"type":"Add","terms":[{a},{b}]}}"#)
}

fn product(a: &str, b: &str) -> String {
    format!(r#"{{"type":"Mul","factors":[{a},{b}]}}"#)
}

fn square(a: &str) -> String {
    format!(r#"{{"type":"Pow","base":{a},"exp":{}}}"#, num(2))
}

fn minus(a: &str) -> String {
    product(&num(-1), a)
}

/// A box certificate in `x` with one term `(x − lo)^a·(hi − x)^b` of weight 1.
fn box_json(goal: &str, lo: &str, hi: &str, (a, b): (u32, u32), g: &str) -> String {
    format!(
        r#"{{"goal":{goal},"bounds":[{{"var":{X},"lo":{lo},"hi":{hi}}}],"terms":[{{"lower_powers":[{a}],"upper_powers":[{b}],"weight":"1/1"}}],"square":{g}}}"#
    )
}

fn half_json(goal: &str, endpoint: &str, ray: &str, coefficients: &str, g: &str) -> String {
    format!(
        r#"{{"goal":{goal},"var":{X},"endpoint":{endpoint},"ray":"{ray}","polya_power":0,"coefficients":{coefficients},"square":{g}}}"#
    )
}

fn poly_json(goal: &str, hyp: &str, param: &str, lambda: &str, term: &str) -> String {
    format!(
        r#"{{"gens":[{X}],"goal":{goal},"hyps":[{hyp}],"param":{param},"lambda":{lambda},"terms":[{term}]}}"#
    )
}

fn box_ok(json: &str) -> bool {
    BoxCertificate::from_json(&Context::new(), json).is_ok()
}

fn half_ok(json: &str) -> bool {
    HalfLineCertificate::from_json(&Context::new(), json).is_ok()
}

fn poly_ok(json: &str) -> bool {
    PolyhedronCertificate::from_json(&Context::new(), json).is_ok()
}

/// 0.65.0 accepted all of these.  `−x² = (i·x)²` is right and `−x² ≥ 0` is false at x = 1; `−1 = i²`; the box
/// `−i ≤ x ≤ i` is no set of real numbers.  Only the provers asked for rational coefficients.
#[test]
fn a_certificate_with_imaginary_coefficients_is_refused() {
    let minus_x2 = minus(&square(X));
    assert!(box_ok(&box_json(&square(X), &num(0), &num(1), (0, 0), X)));
    assert!(!box_ok(&box_json(
        &minus_x2,
        &num(0),
        &num(1),
        (0, 0),
        &product(I, X)
    )));
    let (lo, goal) = (minus(I), sum(&num(-1), &minus_x2));
    assert!(!box_ok(&box_json(&goal, &lo, I, (1, 1), "null")));

    // True, and about nothing: there is no x with 1 ≤ x ≤ 0.  `BoxBound` asks for lo < hi.
    let arch = sum(X, &minus(&square(X)));
    assert!(box_ok(&box_json(&arch, &num(0), &num(1), (1, 1), "null")));
    assert!(!box_ok(&box_json(&arch, &num(1), &num(0), (1, 1), "null")));

    let one = r#"["1/1"]"#;
    assert!(half_ok(&half_json(
        &num(1),
        &num(0),
        "at_least",
        one,
        "null"
    )));
    assert!(!half_ok(&half_json(&num(-1), &num(0), "at_least", one, I)));
    // k = x − (x − i) = i, and k² = −1.
    let end = sum(X, &minus(I));
    let squares = r#"["0/1","0/1","1/1"]"#;
    assert!(!half_ok(&half_json(
        &num(-1),
        &end,
        "at_least",
        squares,
        "null"
    )));
    let halves = |g: &str| {
        let half = |ray: &str| half_json(&num(-1), &num(0), ray, one, g);
        format!(
            r#"{{"upper":{},"lower":{}}}"#,
            half("at_least"),
            half("at_most")
        )
    };
    assert!(RealLineCertificate::from_json(&Context::new(), &halves(I)).is_err());

    let pair = r#"{"hyps":[0,0],"var_power":0,"shift_power":0,"weight":"1/1"}"#;
    assert!(poly_ok(&poly_json(&square(X), X, "null", one, pair)));
    assert!(!poly_ok(&poly_json(
        &minus_x2,
        &product(I, X),
        "null",
        one,
        pair
    )));
}

/// `s² ≥ 0` for an `s` declared imaginary was accepted as a statement about `x`: only the variables were asked
/// whether they are real, not the symbols in the coefficients.
#[test]
fn another_symbol_in_a_coefficient_is_refused() {
    let s = r#"{"type":"Symbol","name":"s"}"#;
    let json = box_json(&square(s), &num(0), &num(1), (0, 0), s);
    assert!(!box_ok(&json));
    let declared = json.replacen(
        '{',
        r#"{"declarations":[{"name":"s","facts":["imaginary"]}],"#,
        1,
    );
    assert!(!box_ok(&declared));
}

/// `j ≥ −1` proves nothing about the sign of `j`: 0.65.0 accepted `j ≥ 0` for all `j ≥ −1`, false at j = −1/2.
/// One changed number in a certificate of the library's own (the bound of the parameter) was enough.
#[test]
fn powers_of_a_parameter_that_may_be_negative_are_refused() {
    let term = r#"{"hyps":[],"var_power":1,"shift_power":0,"weight":"1/1"}"#;
    let from = |lo: i64| format!(r#"{{"var":{X},"lower":{}}}"#, num(lo));
    let one = r#"["1/1"]"#;
    assert!(poly_ok(&poly_json(X, &num(1), &from(0), one, term)));
    assert!(!poly_ok(&poly_json(X, &num(1), &from(-1), one, term)));

    let ctx = Context::new();
    let (j, x) = (ctx.symbol("j"), ctx.symbol("x"));
    let param = symplex::certificates::ParamBound {
        var: j.clone(),
        lower: ctx.int(1),
    };
    let opts = PolyhedronOpts::default();
    let goal = &j.powi(2) * &x;
    let proved = prove_nonnegative_on_polyhedron(&goal, &[x], Some(&param), &opts).unwrap();
    let mut data = proved.certificate().unwrap().to_data();
    assert!(PolyhedronCertificate::from_data(&ctx, &data).is_ok());
    data.param.as_mut().unwrap().lower = ctx.int(-5).to_tree().unwrap();
    assert!(PolyhedronCertificate::from_data(&ctx, &data).is_err());
}

/// Accepted by 0.65.0 and ignored: `λ = 1 + 5j` and `j³` where there is no `j`.  The statement was true, the printed
/// identity and the Lean proof were about something else.
#[test]
fn a_multiplier_without_a_parameter_is_refused() {
    let term = |a: u32, b: u32| {
        format!(r#"{{"hyps":[0],"var_power":{a},"shift_power":{b},"weight":"1/1"}}"#)
    };
    let one = r#"["1/1"]"#;
    assert!(poly_ok(&poly_json(X, X, "null", one, &term(0, 0))));
    assert!(!poly_ok(&poly_json(X, X, "null", one, &term(3, 0))));
    assert!(!poly_ok(&poly_json(X, X, "null", one, &term(0, 2))));
    assert!(!poly_ok(&poly_json(
        X,
        X,
        "null",
        r#"["1/1","5/1"]"#,
        &term(0, 0)
    )));
}

/// Sums of squares were safe (the squares are built from a rational matrix); a monomial with too many exponents was
/// accepted and cut.
#[test]
fn the_monomials_of_a_sum_of_squares_have_one_exponent_per_variable() {
    let json = |m: &str| {
        format!(
            r#"{{"vars":[{X}],"goal":{},"basis":[{m}],"gram":["1/1"]}}"#,
            square(X)
        )
    };
    let read = |m: &str| SosCertificate::from_json(&Context::new(), &json(m));
    assert!(read("[1]").unwrap().verify());
    assert!(read("[1,4]").is_err());
}

/// The two boxes were not answered within 30 s (release build): the powers were multiplied out one at a time.  A
/// product of 200 hypotheses in six variables neither; a term has two at most.
#[test]
fn a_certificate_with_huge_powers_is_refused_at_once() {
    let clock = crate::perf_assert::CpuTimer::start();
    let third = r#"{"type":"Num","numer":"1","denom":"3"}"#;
    for power in [2_000, 4_000_000_000] {
        assert!(!box_ok(&box_json(X, third, &num(1), (power, 0), "null")));
    }
    let many = format!("[{}0]", "0,".repeat(200));
    let term = format!(r#"{{"hyps":{many},"var_power":0,"shift_power":0,"weight":"1/1"}}"#);
    let hyp = sum(&num(1), X);
    assert!(!poly_ok(&poly_json(X, &hyp, "null", r#"["1/1"]"#, &term)));
    clock.assert_within(
        std::time::Duration::from_secs(5),
        "three forged certificates",
    );
}

/// `(x − 10)(2x − 21)` is −1/8 at x = 41/4.  0.65.0: "non-negative by Sturm's theorem, but no certificate".
/// The points it tried never lay between two roots less than 1 apart (16 of 164 such answers in the hunt).
#[test]
fn a_goal_that_is_negative_between_two_close_roots_is_refuted() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let close = |gap: Rational| (&x - 10) * (&x - 10 - ctx.from_rational(gap));
    let goals = [
        (&x - 10) * (2 * &x - 21),
        x.powi(2) - 2 * &x + ctx.rational(999, 1000),
        close(q(1, 5_000)),
        close(q(1, 1 << 40)),
        -(&x - 3) * (&x - 4),
    ];
    for goal in goals {
        let out = prove_nonnegative_on_halfline(&goal, &x, &ctx.int(0), Ray::AtLeast, 4).unwrap();
        let HalfLineOutcome::Refuted { point, value, .. } = &out else {
            panic!("{goal}: {out}");
        };
        let at = &point[0].1;
        assert!(*at >= qi(0) && *value < qi(0), "{goal} at {at}: {value}");
        let exact = goal.subs(&x, &ctx.from_rational(at.clone())).eval();
        assert_eq!(exact.as_rational().as_ref(), Some(value));
    }
}

/// The unit square with `x + y ≥ 0`, which touches it in one corner, and a facet twice: 0.65.0 kept all six.
/// The strip `y ≥ 0, y ≤ 1, x ≥ 0, x + y ≥ −1` (unbounded) has three facets, as before.  The slab without a vertex
/// was an error.  Oracle: facets by exact enumeration (`hunt.py`, 6,000 polyhedra; 0.65.0 kept too many in 1,957).
#[test]
fn irredundant_keeps_the_facets_only() {
    let rows = [
        (vec![qi(1), qi(0)], qi(0)),
        (vec![qi(-1), qi(0)], qi(1)),
        (vec![qi(0), qi(1)], qi(0)),
        (vec![qi(0), qi(-1)], qi(1)),
        (vec![qi(1), qi(1)], qi(0)),
        (vec![qi(2), qi(0)], qi(0)),
    ];
    let square = Polytope::from_rows(&rows).unwrap();
    let facets = Polytope::from_rows(&rows[..4]).unwrap();
    assert_eq!(square.irredundant().unwrap(), facets);
    let strip = Polytope::from_rows(&[
        rows[2].clone(),
        rows[3].clone(),
        rows[0].clone(),
        (vec![qi(1), qi(1)], qi(1)),
    ]);
    assert_eq!(strip.unwrap().irredundant().unwrap().num_halfspaces(), 3);
    let slab = Polytope::from_rows(&[rows[2].clone(), rows[3].clone(), rows[2].clone()]).unwrap();
    assert_eq!(slab.irredundant().unwrap().num_halfspaces(), 2);
}

/// `λ` is Lean's `fun`, and `for` a word of its own; both were written bare.  Oracle: the token table of Lean 4.
#[test]
fn lean_words_are_quoted() {
    for word in ["λ", "Π", "Σ", "for", "prefix", "Type", "mut", "é", "_"] {
        assert_eq!(lean_ident(word), format!("«{word}»"));
    }
    for plain in ["x", "alpha", "α", "h₁", "x_1", "x'"] {
        assert_eq!(lean_ident(plain), plain);
    }
}

/// `(h0 : ℝ) (h0 : 0 ≤ h0) : 0 ≤ h0 + 1`: the hypothesis hid the variable.  Now the variable has another name.
#[test]
fn a_hypothesis_does_not_hide_a_variable_in_lean() {
    let ctx = Context::new();
    let (h0, x, hidden) = (ctx.symbol("h0"), ctx.symbol("x"), ctx.symbol("h_x_lo"));
    let opts = PolyhedronOpts::default();
    let out = prove_nonnegative_on_polyhedron(&(&h0 + 1), &[h0], None, &opts).unwrap();
    let lean = out.certificate().unwrap().to_lean("t").unwrap();
    assert!(
        lean.starts_with("theorem t (h0' : ℝ) (h0 : 0 ≤ h0') :\n    0 ≤ h0' + 1 := by\n"),
        "{lean}"
    );

    let unit = |v: &Ex| BoxBound {
        var: v.clone(),
        lo: ctx.int(0),
        hi: ctx.int(1),
    };
    let out = prove_nonnegative_on_box(&(&x + &hidden), &[unit(&x), unit(&hidden)], 1).unwrap();
    let lean = out.certificate().unwrap().to_lean("t").unwrap();
    assert!(
        lean.contains("(x h_x_lo' : ℝ) (h_x_lo : (0 : ℝ) ≤ x)"),
        "{lean}"
    );
    assert!(lean.contains("0 ≤ h_x_lo' + x"), "{lean}");

    // A name with a space: `h_a b_lo` was no name.
    let a_b = ctx.symbol("a b");
    let out = prove_nonnegative_on_box(&a_b, &[unit(&a_b)], 1).unwrap();
    let lean = out.certificate().unwrap().to_lean("t").unwrap();
    assert!(lean.contains("(«h_a b_lo» : (0 : ℝ) ≤ «a b»)"), "{lean}");
}

/// A symbol with a `»` in its name put `(h : False)` into the theorem: the text said something else than the
/// certificate.  Lean has no spelling for such a name.
#[test]
fn a_name_cannot_add_a_hypothesis_to_a_theorem() {
    let ctx = Context::new();
    let x = ctx.symbol("x» : ℝ) (h : False) («y");
    let out = prove_sos(
        &(x.powi(2) + 1),
        std::slice::from_ref(&x),
        &SosOpts::default(),
    )
    .unwrap();
    assert!(out.certificate().unwrap().to_lean("t").is_err());
    let one = prove_sos(&ctx.int(1), std::slice::from_ref(&x), &SosOpts::default()).unwrap();
    assert!(one.certificate().unwrap().to_lean("t").is_err());
    assert!(x.to_lean().is_err());
}

/// The comment `-- a ≤ x` was wrapped when `a` has a hundred digits, and its second line was code.
#[test]
fn a_long_comment_in_a_lean_proof_stays_one_line() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let a = ctx.int(1) / ctx.parse(&"7".repeat(120)).unwrap();
    let cert = prove_nonnegative_on_reals(&(x.powi(2) + 1), &x, &a, 4)
        .unwrap()
        .unwrap();
    let lean = cert.to_lean("t").unwrap();
    let comments: Vec<&str> = lean.lines().filter(|l| l.contains("--")).collect();
    assert_eq!(comments.len(), 2);
    assert!(
        comments[0].ends_with("≤ x") && comments[1].contains("-- x ≤ (1 / 777"),
        "{lean}"
    );
}

/// `Σ_k λ_k·x^a·(1−x)^b·y^c·(1−y)^e = 1 − x·y` with `λ ≥ 0` and all products up to `degree`: the program behind
/// `prove_nonnegative_on_box(1 − x·y, unit square)`.  Two right-hand sides of 28 are not zero.
fn handelman_program(degree: u32) -> LpProblem {
    let binomial =
        |n: u32, k: u32| (0..k).fold(1i64, |b, i| b * i64::from(n - i) / i64::from(i + 1));
    // The coefficient of x^m in x^a·(1 − x)^b.
    let coefficient = |m: u32, a: u32, b: u32| match m.checked_sub(a) {
        Some(k) if k <= b => binomial(b, k) * if k % 2 == 0 { 1 } else { -1 },
        _ => 0,
    };
    let d = degree;
    let products: Vec<[u32; 4]> = (0..=d)
        .flat_map(|a| (0..=d - a).flat_map(move |c| (0..=d - a - c).map(move |b| (a, c, b))))
        .flat_map(|(a, c, b)| (0..=d - a - c - b).map(move |e| [a, c, b, e]))
        .collect();
    let cost = products
        .iter()
        .map(|p| qi(1 + i64::from(p.iter().sum::<u32>())));
    let mut lp = LpProblem::minimize(cost.collect());
    for (i, j) in (0..=d).flat_map(|i| (0..=d - i).map(move |j| (i, j))) {
        let row = products
            .iter()
            .map(|&[a, c, b, e]| qi(coefficient(i, a, b) * coefficient(j, c, e)));
        let goal = match (i, j) {
            (0, 0) => 1,
            (1, 1) => -1,
            _ => 0,
        };
        lp = lp.eq(row.collect(), qi(goal));
    }
    lp
}

/// 0.65.0 needed 1,205 pivots for degree 6 and failed for degree 8 ("pivot cap of 37000 exceeded", 45 rows): after
/// twelve steps of length zero Bland's rule took over.  Now 128 and 802.  The value 5 = 1·2 + 1·3 is that of
/// `(1 − x) + x·(1 − y)`, and the same in HiGHS (`scipy.optimize.linprog`).
#[test]
fn a_degenerate_program_does_not_stall() {
    let budget = symplex::Budget::unlimited().with_max_pivots(600);
    let solution = handelman_program(6).with_budget(budget).solve().unwrap();
    assert_eq!(solution.status, LpStatus::Optimal);
    assert_eq!(solution.objective, Some(qi(5)));
}

/// The same from outside: an error in 0.65.0, although the documentation offers more (degree 6 in three variables).
#[test]
fn a_box_certificate_of_degree_8_is_found() {
    let ctx = Context::new();
    let (x, y) = (ctx.symbol("x"), ctx.symbol("y"));
    let unit = |v: &Ex| BoxBound {
        var: v.clone(),
        lo: ctx.int(0),
        hi: ctx.int(1),
    };
    let out = prove_nonnegative_on_box(&(1 - &x * &y), &[unit(&x), unit(&y)], 8).unwrap();
    assert!(out.certificate().unwrap().verify());
}

/// Not changed, now written down: a statement is about all real values, whatever is declared about the symbol; and at
/// a degenerate optimum a shadow price lies between the rates for raising and for lowering the bound.
#[test]
fn what_the_documentation_says_about_declared_symbols_and_shadow_prices() {
    let ctx = Context::new();
    let x = ctx.symbol_with("x", &[Assumption::Positive]).unwrap();
    let out = prove_sos(&x, std::slice::from_ref(&x), &SosOpts::default()).unwrap();
    assert!(out.refutation().unwrap().0[0].1 < qi(0));

    // max x with x ≤ 1 twice: raising one bound changes nothing, lowering it by t costs t.
    let twice = |b: Rational| {
        LpProblem::maximize(vec![qi(1)])
            .le(vec![qi(1)], b)
            .le(vec![qi(1)], qi(1))
    };
    let best = |b: Rational| twice(b).solve().unwrap().objective.unwrap();
    assert_eq!(
        (best(q(1, 2)), best(qi(1)), best(qi(2))),
        (q(1, 2), qi(1), qi(1))
    );
    let price = twice(qi(1)).solve().unwrap().duals[0].clone();
    assert!(qi(0) <= price && price <= qi(1));
}

/// `x²·y·(5/3 + 5·y)` is −5/36 at (1, −1/6), a point the search does not find.  0.65.0 called the goal an invalid
/// argument ("the goal monomial with exponents [2, 1] is not a product of two basis monomials").
#[test]
fn a_goal_that_is_no_sum_of_squares_is_no_invalid_argument() {
    let ctx = Context::new();
    let (x, y) = (ctx.symbol("x"), ctx.symbol("y"));
    let goal = &x.powi(2) * &y * ctx.rational(5, 3) + 5 * &x.powi(2) * &y.powi(2);
    let vars = [x, y];
    let out = prove_sos(&goal, &vars, &SosOpts::default()).unwrap();
    assert!(!out.is_proved());
    // The same with a goal that has no negative value: x²·y² + x² + 1 is one, Motzkin's polynomial is not.
    let [x, y] = &vars;
    let (x2, y2) = (x.powi(2), y.powi(2));
    let sum = prove_sos(&(&x2 * &y2 + &x2 + 1), &vars, &SosOpts::default()).unwrap();
    assert!(sum.is_proved());
    let motzkin = &x2 * &x2 * &y2 + &x2 * &y2 * &y2 - 3 * &x2 * &y2 + 1;
    assert!(
        prove_sos(&motzkin, &vars, &SosOpts::default())
            .unwrap()
            .is_unknown()
    );
}

/// A symbol named like a constant prints as `'i'` since 0.66.0; the theorem has its bare name, in the binder, in the
/// names of the hypotheses and in the goal.  Oracle: by eye.
#[test]
fn a_variable_named_like_a_constant_has_its_bare_name_in_lean() {
    let ctx = Context::new();
    let (i, e) = (ctx.symbol("i"), ctx.symbol("e"));
    let unit = |v: &Ex| BoxBound {
        var: v.clone(),
        lo: ctx.int(0),
        hi: ctx.int(1),
    };
    let half = prove_nonnegative_on_halfline(&(&i - 1), &i, &ctx.int(1), Ray::AtLeast, 2).unwrap();
    let on_box = prove_nonnegative_on_box(&(&i + &e), &[unit(&i), unit(&e)], 1).unwrap();
    let square = prove_sos(&e.powi(2), std::slice::from_ref(&e), &SosOpts::default()).unwrap();
    for (lean, binder) in [
        (half.certificate().unwrap().to_lean("t").unwrap(), "(i : ℝ)"),
        (
            on_box.certificate().unwrap().to_lean("t").unwrap(),
            "(i e : ℝ)",
        ),
        (
            square.certificate().unwrap().to_lean("t").unwrap(),
            "(e : ℝ)",
        ),
    ] {
        assert!(lean.contains(binder), "{lean}");
        assert!(!lean.contains("'i'") && !lean.contains("'e'"), "{lean}");
        assert!(!lean.contains("«"), "{lean}");
    }
}
