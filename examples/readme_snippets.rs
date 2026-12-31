//! Every code block in `README.md`, compiled and executed.
//!
//! This example exists so that the README can never drift from the API: each
//! function below mirrors one README section verbatim (plus `println!`s and
//! assertions for the values quoted in the README comments).
//!
//! Run with: `cargo run --example readme_snippets`

use symplex::num::Integer;
use symplex::prelude::*;
use symplex::syms;

fn quick_example() {
    println!("--- Quick Example ---");
    let ctx = Context::new();
    let x = ctx.symbol("x");

    let f = expr!(ctx, x ^ 3 - 2 * x + 1);
    let df = f.diff(&x);
    println!("f'(x) = {df}");
    assert_eq!(df.to_string(), "3*x^2 - 2");

    let roots = expr!(ctx, x ^ 2 - 5 * x + 6).solve(&x).unwrap();
    println!("roots: {roots:?}");
    assert_eq!(roots.len(), 2);

    let gauss =
        expr!(ctx, exp(-x ^ 2)).integrate_definite(&x, &ctx.neg_infinity(), &ctx.infinity());
    println!("∫ e^(-x²) dx = {gauss}");
    assert_eq!(gauss.to_string(), "sqrt(pi)");

    let one = expr!(ctx, sin(x) ^ 2 + cos(x) ^ 2).simplify();
    println!("{one}");
    assert_eq!(one.to_string(), "1");

    let code = df.to_rust_fn("gradient", &["x"]).unwrap();
    println!("{code}");
    assert!(code.contains("pub fn gradient(x: f64) -> f64"));

    let grad = df.compile(&["x"]).unwrap();
    println!("f'(2) = {}", grad(&[2.0]));
    assert_eq!(grad(&[2.0]), 10.0);
}

fn calculus() {
    println!("\n--- Calculus ---");
    let ctx = Context::new();
    syms!(ctx; x);

    let d = expr!(ctx, sin(x ^ 2)).diff(&x);
    println!("{d}");
    assert_eq!(d.to_string(), "2*x*cos(x^2)");
    let i = expr!(ctx, x * exp(x)).integrate(&x);
    println!("{i}");
    assert_eq!(i.to_string(), "x*exp(x) - exp(x)");
    let l = expr!(ctx, sin(x) / x).limit(&x, &ctx.int(0));
    println!("{l}");
    assert_eq!(l.to_string(), "1");
    let s = expr!(ctx, exp(x)).series(&x, &ctx.int(0), 5);
    println!("{s}");
    assert!(s.to_string().contains("1/24*x^4"));

    let r = (1 / &x).limit_right(&x, &ctx.int(0));
    let left = (1 / &x).limit_left(&x, &ctx.int(0));
    println!("{r}  {left}");
    assert_eq!(r.to_string(), "oo");
    assert_eq!(left.to_string(), "-oo");
}

fn definite_integration() {
    println!("\n--- Definite, Improper and Numeric Integration ---");
    let ctx = Context::new();
    syms!(ctx; x);
    let (zero, one, inf) = (ctx.int(0), ctx.int(1), ctx.infinity());

    let a = x.powi(2).integrate_definite(&x, &zero, &one);
    let b = (-&x).exp().integrate_definite(&x, &zero, &inf);
    let c = (&x.sin() / &x).integrate_definite(&x, &zero, &inf);
    let d = x.ln().integrate_definite(&x, &zero, &one);
    let e = x.abs().integrate_definite(&x, &ctx.int(-2), &ctx.int(3));
    println!("{a}  {b}  {c}  {d}  {e}");
    assert_eq!(a.to_string(), "1/3");
    assert_eq!(b.to_string(), "1");
    assert_eq!(c.to_string(), "1/2*pi");
    assert_eq!(d.to_string(), "-1");
    assert_eq!(e.to_string(), "13/2");

    let r = x.powi(-2).try_integrate_definite(&x, &ctx.int(-1), &one);
    assert!(matches!(r, Err(SymplexError::Divergent { .. })));
    println!("∫₋₁¹ dx/x² → Divergent");

    let v = x.powi(2).exp().integrate_numeric(&x, &zero, &one).unwrap();
    println!("∫₀¹ e^(x²) dx ≈ {v}");
    assert!((v - 1.4626517459071816).abs() < 1e-9);

    let z = ctx.symbol("z");
    let res = (&z.exp() / &z.powi(3)).residue(&z, &zero);
    let res_inf = (1 / (&z.powi(2) + 1)).residue_at_infinity(&z);
    println!("{res}  {res_inf}");
    assert_eq!(res.to_string(), "1/2");
    assert_eq!(res_inf.to_string(), "0");
}

fn summation() {
    println!("\n--- Summation, Products and Series ---");
    let ctx = Context::new();
    syms!(ctx; k, x);
    let n = ctx
        .symbol_with("n", &[Assumption::Integer, Assumption::Positive])
        .unwrap();
    let (zero, one, inf) = (ctx.int(0), ctx.int(1), ctx.infinity());

    let faul = k.powi(5).summation(&k, &one, &n);
    let gosper = (&k * &ctx.int(2).pow(&k)).summation(&k, &zero, &n);
    let binom = n.binomial(&k).summation(&k, &zero, &n);
    let basel = k.powi(-2).summation(&k, &one, &inf);
    let z3 = k.powi(-3).summation(&k, &one, &inf);
    let expx = (&x.pow(&k) / &k.factorial()).summation(&k, &zero, &inf);
    let prod = (1 - k.powi(-2)).product_over(&k, &ctx.int(2), &inf);
    println!("{faul}\n{gosper}\n{binom}\n{basel}\n{z3}\n{expx}\n{prod}");
    assert_eq!(faul.to_string(), "1/6*n^6 + 1/2*n^5 + 5/12*n^4 - 1/12*n^2");
    assert_eq!(gosper.to_string(), "2^(n + 1)*(n - 1) + 2");
    assert_eq!(binom.to_string(), "2^n");
    assert_eq!(basel.to_string(), "1/6*pi^2");
    assert_eq!(z3.to_string(), "zeta(3)");
    assert_eq!(expx.to_string(), "exp(x)");
    assert_eq!(prod.to_string(), "1/2");

    assert_eq!((1 / &k).is_convergent(&k), Some(false));

    let s = x.sin().fps_maclaurin(&x);
    let c51 = s.coefficient(51);
    let gt = s.general_term(&k).unwrap();
    let asin: Vec<String> = s
        .reversion()
        .unwrap()
        .coefficients(6)
        .iter()
        .map(|e| e.to_string())
        .collect();
    println!("a_51 = {c51}\ngeneral term {gt}\nasin {asin:?}");
    assert_eq!(
        c51.to_string(),
        "-1/1551118753287382280224243016469303211063259720016986112000000000000"
    );
    assert_eq!(gt.to_string(), "sin(1/2*k*pi)/k!");
    assert_eq!(asin, ["0", "1", "0", "1/6", "0", "3/40"]);
}

fn complex_analysis() {
    println!("\n--- Complex Analysis and Special Functions ---");
    let ctx = Context::new();
    let z = ctx.symbol("z");
    let x = ctx.symbol_with("x", &[Assumption::Real]).unwrap();
    let y = ctx.symbol_with("y", &[Assumption::Real]).unwrap();
    let i = ctx.i_unit();

    let w = &x + &i * &y;
    assert_eq!(w.conjugate().to_string(), "x - y*I");
    assert_eq!(w.abs_squared().to_string(), "x^2 + y^2");
    let (re, im) = w.exp().as_real_imag();
    assert_eq!(re.to_string(), "cos(y)*exp(x)");
    assert_eq!(im.to_string(), "sin(y)*exp(x)");
    assert_eq!(z.re().to_string(), "re(z)");
    assert_eq!(z.exp().re().to_string(), "cos(im(z))*exp(re(z))");
    assert_eq!((1 / &ctx.int(0)).eval().to_string(), "zoo");
    println!(
        "conj(w) = {}, |w|² = {}, re(z) = {}, 1/0 = {}",
        w.conjugate(),
        w.abs_squared(),
        z.re(),
        (1 / &ctx.int(0)).eval()
    );

    assert_eq!(ctx.int(1).digamma().eval().to_string(), "-EulerGamma");
    assert_eq!(ctx.int(4).zeta().eval().to_string(), "1/90*pi^4");
    assert_eq!(
        ctx.int(1).polygamma(&ctx.int(1)).eval().to_string(),
        "1/6*pi^2"
    );
    assert_eq!(ctx.infinity().si().eval().to_string(), "1/2*pi");
    let g = ctx.catalan().eval_decimal(30).unwrap();
    println!(
        "ψ(1) = {}, ζ(4) = {}, G = {g}",
        ctx.int(1).digamma().eval(),
        ctx.int(4).zeta().eval()
    );
    assert_eq!(g, "0.915965594177219015054603514932");
}

fn algebra() {
    println!("\n--- Algebra and Factoring ---");
    let ctx = Context::new();
    syms!(ctx; x, y);

    let f12 = expr!(ctx, x ^ 12 - 1).factor(&x);
    let mv = expr!(ctx, x ^ 3 - x * y ^ 2 + x ^ 2 - y ^ 2).factor_all();
    let ex = expr!(ctx, (x + 1) ^ 3).expand();
    let ca = expr!(ctx, (x ^ 2 - 1) / (x - 1)).cancel(&x);
    println!("{f12}\n{mv}\n{ex}\n{ca}");
    assert_eq!(
        f12.to_string(),
        "(x - 1)*(x + 1)*(x^2 + x + 1)*(x^2 + 1)*(x^2 - x + 1)*(x^4 - x^2 + 1)"
    );
    assert_eq!(mv.to_string(), "(x + 1)*(x + y)*(x - y)");
    assert_eq!(ex.to_string(), "x^3 + 3*x^2 + 3*x + 1");
    assert_eq!(ca.to_string(), "x + 1");

    assert_eq!(
        expr!(ctx, x ^ 3 - x).discriminant(&x).unwrap().to_string(),
        "4"
    );
    assert_eq!(expr!(ctx, x ^ 5 - x - 1).count_real_roots(&x), Some(1));
    assert_eq!(expr!(ctx, x ^ 4 + 1).is_irreducible(&x), Some(true));
}

fn polynomials() {
    println!("\n--- Polynomials as Data and Rational Normal Forms ---");
    let ctx = Context::new();
    syms!(ctx; x, y, a, j, r);

    // Polynomial introspection on Ex with symbolic (var-free) coefficients
    let e = &a * &x.powi(2) + &x * (&a + 1) + 3;
    assert_eq!(e.degree(&x), Some(2));
    let cs: Vec<String> = e
        .coeffs(&x)
        .unwrap()
        .iter()
        .map(|c| c.to_string())
        .collect();
    println!("coeffs of {e} in x: {cs:?}");
    assert_eq!(cs, ["3", "a + 1", "a"]);
    assert_eq!(e.leading_coeff(&x).unwrap(), a);

    // Poly: sparse terms over explicit generators, exact evaluation, calculus
    let p = (&a * &x.powi(2) + &x * &y * 3 - &y + 1)
        .as_poly(&[&x, &y])
        .unwrap();
    println!("{p}");
    let terms: Vec<(Vec<u32>, String)> = p
        .terms()
        .into_iter()
        .map(|(m, c)| (m, c.to_string()))
        .collect();
    println!("terms: {terms:?}");
    assert_eq!(
        terms,
        [
            (vec![2, 0], "a".to_string()),
            (vec![1, 1], "3".to_string()),
            (vec![0, 1], "-1".to_string()),
            (vec![0, 0], "1".to_string()),
        ]
    );
    assert_eq!(p.coeff_monomial(&[1, 1]).unwrap(), ctx.int(3));
    assert_eq!(p.total_degree(), Some(2));
    let at2 = p.eval_gen(&x, &ctx.int(2)).unwrap();
    println!("p(x = 2) = {at2}");
    assert_eq!(at2.to_string(), "Poly(5*y + 4*a + 1, y)");
    let dp = p.derivative(&x).unwrap().to_ex();
    assert_eq!(dp.to_string(), "2*a*x + 3*y");

    // Rational normal form: nested fractions collapse to one cancelled fraction
    let nested = (1 / (&x + 1 / &y) + 1 / (1 / &x + &y)).ratsimp();
    println!("ratsimp: {nested}");
    assert_eq!(nested.to_string(), "(x + y)/(x*y + 1)");
    let sols = ((&r * 3 - 1) / (&j + 1) - (&r + 1) / (&j * 2))
        .solve(&r)
        .unwrap();
    println!("solve: {}", sols[0]);
    assert_eq!(sols[0].to_string(), "(3*j + 1)/(5*j - 1)");

    // Exact sign of a rational-coefficient polynomial on an interval
    assert_eq!(
        (&x.powi(3) - &x).poly_is_nonnegative_on(&x, &ctx.int(2), &ctx.infinity()),
        Some(true)
    );
    assert_eq!(
        (&x.powi(2) - &x * 2 + 1).poly_is_positive_on(&x, &ctx.neg_infinity(), &ctx.infinity()),
        Some(false)
    );

    // Linear certificates: (x + 1)² = λ₁·(x + 1) + λ₂·(x² − 1) as an exact linear system
    let (h1, h2) = (
        (&x + 1).as_poly(&[&x]).unwrap(),
        (&x.powi(2) - 1).as_poly(&[&x]).unwrap(),
    );
    let goal = (&x + 1).powi(2).as_poly(&[&x]).unwrap();
    let basis = Poly::monomial_basis(&[&h1, &h2, &goal]).unwrap();
    assert_eq!(basis, vec![vec![2], vec![1], vec![0]]);
    let m = Poly::coefficient_matrix(&[&h1, &h2], &basis).unwrap();
    assert_eq!(m, matrix![ctx, [0, 1], [1, 0], [1, -1]]);
    let b = Poly::coefficient_matrix(&[&goal], &basis).unwrap();
    assert_eq!(b, matrix![ctx, [1], [2], [1]]);
    match linsolve_matrix(&m, &b).unwrap() {
        LinearSolution::Unique(pairs) => {
            let lam: Vec<String> = pairs.iter().map(|(_, v)| v.to_string()).collect();
            println!("(x + 1)² = {}·(x + 1) + {}·(x² − 1)", lam[0], lam[1]);
            assert_eq!(lam, ["2", "1"]);
        }
        other => panic!("expected a unique certificate, got {other:?}"),
    }
}

fn rule_engine() {
    println!("\n--- Simplification and the Rule Engine ---");
    let ctx = Context::new();
    syms!(ctx; x, y);
    let (a, b) = (ctx.symbol("a_"), ctx.symbol("b_"));

    let rules = RuleSet::from_rules(vec![
        Rule::new("sin_sq", &a.sin().powi(2), &(1 - &a.cos().powi(2))),
        Rule::new("ln_add", &(&a.ln() + &b.ln()), &(&a * &b).ln()),
    ]);
    let r1 = (&x.sin().powi(2) + 3).rewrite(&rules);
    let r2 = (&x.ln() + &y.ln()).rewrite(&rules);
    println!("{r1}\n{r2}");
    assert_eq!(r1.to_string(), "-cos(x)^2 + 4");
    assert_eq!(r2.to_string(), "ln(x*y)");

    let (result, steps) =
        (&x.sin().powi(2) + &x.cos().powi(2)).simplify_traced(&SimplifyOpts::default());
    println!("{result} via {} steps", steps.len());
    assert_eq!(result.to_string(), "1");
    assert!(!steps.is_empty());

    let sa = x.powi(4).subs_algebraic(&x.powi(2), &y);
    let dn = (ctx.int(5) + ctx.int(24).sqrt()).sqrt().sqrtdenest();
    println!("{sa}\n{dn}");
    assert_eq!(sa.to_string(), "y^2");
    assert_eq!(dn.to_string(), "sqrt(2) + sqrt(3)");
}

// `x - x` is deliberate: it demonstrates the identity outcome of `solve`.
#[allow(clippy::eq_op)]
fn solving() {
    println!("\n--- Equation Solving ---");
    let ctx = Context::new();
    syms!(ctx; x, y, z);

    let r = expr!(ctx, x ^ 2 - 5 * x + 6).solve(&x).unwrap();
    assert_eq!(
        r.iter().map(|e| e.to_string()).collect::<Vec<_>>(),
        ["3", "2"]
    );
    let r = (&x.sin() - &ctx.rational(1, 2)).solve(&x).unwrap();
    assert_eq!(
        r.iter().map(|e| e.to_string()).collect::<Vec<_>>(),
        ["1/6*pi", "5/6*pi"]
    );
    // A plain `x` is complex: `eˣ = −1` has the principal root `iπ`.
    let r = (&x.exp() + 1).solve(&x).unwrap();
    assert_eq!(
        r.iter().map(|e| e.to_string()).collect::<Vec<_>>(),
        ["pi*I"]
    );
    assert!(matches!(
        (&x.abs() + 1).solve(&x),
        Err(SymplexError::NoSolution { .. })
    ));
    assert!(matches!(
        (&x - &x).solve(&x),
        Err(SymplexError::InfiniteSolutions { .. })
    ));
    println!("solve semantics OK");

    let fam = (&x.sin() - &ctx.rational(1, 2)).solve_general(&x).unwrap();
    println!("{:?} with {:?}", fam.solutions, fam.parameters);
    assert_eq!(fam.solutions.len(), 2);
    assert_eq!(fam.parameters.len(), 1);

    let sol = linsolve(
        &[&x + &y + &z - 6, &x - &y - 2],
        &[x.clone(), y.clone(), z.clone()],
    )
    .unwrap();
    println!("{sol:?}");
    assert!(matches!(sol, LinearSolution::Parametric { .. }));
    assert_eq!(sol.get(&x).unwrap().to_string(), "-1/2*z + 4");

    let sols = symplex::polysys::solve_system_ex(
        &[&x.powi(2) + &y.powi(2) - 1, &x - &y],
        &[x.clone(), y.clone()],
    )
    .unwrap();
    println!("{sols:?}");
    assert_eq!(sols.len(), 2);
    assert_eq!(sols[0][0].to_string(), "1/2*sqrt(2)");

    let gt = expr!(ctx, x ^ 2 - 4).solve_gt(&x);
    let lt = (&(&x - 1).abs() - 2).solve_lt(&x);
    println!("{gt}\n{lt}");
    assert_eq!(gt.to_string(), "(-oo, -2) ∪ (2, oo)");
    assert_eq!(lt.to_string(), "(-1, 3)");
}

fn odes() {
    println!("\n--- Differential Equations and Recurrences ---");
    let ctx = Context::new();
    syms!(ctx; x, n);
    let y = ctx.symbol("y");
    let (d1, d2) = (y.formal_diff(&x), y.formal_diff(&x).formal_diff(&x));

    let general = (&d2 + &y).solve_ode(&y, &x);
    println!("{general}");
    assert!(general.contains(&ctx.symbol("C1")) && general.contains(&ctx.symbol("C2")));
    let ivp = (&d2 + &y)
        .solve_ode_ivp(
            &y,
            &x,
            &[
                InitialCondition {
                    order: 0,
                    x: ctx.int(0),
                    value: ctx.int(0),
                },
                InitialCondition {
                    order: 1,
                    x: ctx.int(0),
                    value: ctx.int(1),
                },
            ],
        )
        .unwrap();
    println!("{}", ivp.simplify());
    assert_eq!(ivp.simplify().to_string(), "sin(x)");
    let kind = (&d1 * &x - &y - &d1.powi(2)).classify_ode(&y, &x);
    println!("{kind:?}");
    assert_eq!(kind, symplex::ode::OdeType::Clairaut);

    let fib = symplex::rsolve::rsolve_linear(
        &[ctx.int(-1), ctx.int(-1), ctx.int(1)],
        None,
        &n,
        &[ctx.int(0), ctx.int(1)],
    )
    .unwrap();
    println!("{fib}");
    assert_eq!(fib.subs_i64(&n, 10).eval().simplify().to_string(), "55");
}

fn sets_and_logic() {
    println!("\n--- Sets and Logic ---");
    let ctx = Context::new();
    syms!(ctx; x, p, q);

    let a = ctx.interval(&ctx.int(0), &ctx.int(5), IntervalKind::Closed);
    let b = ctx.interval(&ctx.int(3), &ctx.int(10), IntervalKind::LeftOpen);
    assert_eq!(a.intersection(&b).simplify().to_string(), "(3, 5]");
    assert_eq!(a.symmetric_difference(&b).to_string(), "[0, 3] ∪ (5, 10]");
    assert_eq!(a.contains(&ctx.int(7)), Some(false));
    assert_eq!(a.contains(&x), None);
    assert_eq!(a.union(&b).measure().unwrap().to_string(), "10");
    println!(
        "A ∩ B = {}, A Δ B = {}",
        a.intersection(&b).simplify(),
        a.symmetric_difference(&b)
    );

    let conds = [
        x.gt(&ctx.int(0)),
        x.le(&ctx.int(5)),
        (&x.powi(2) - 4).gt(&ctx.int(0)),
    ];
    let red = reduce_inequalities(&conds, &x).unwrap();
    println!("{red}");
    assert_eq!(red.to_string(), "(2, 5]");

    let (pp, qq) = (p.gt(&ctx.int(0)), q.gt(&ctx.int(0)));
    assert_eq!(pp.and(&qq).or(&pp).simplify().to_string(), "p > 0");
    assert_eq!(pp.and(&qq).not().to_nnf().to_string(), "0 >= p | 0 >= q");
    assert_eq!(pp.or(&pp.not()).is_tautology(), Some(true));
    println!("logic OK");
}

fn linear_algebra() {
    println!("\n--- Linear Algebra ---");
    use symplex::linprog::q;

    let ctx = Context::new();
    syms!(ctx; t, n);
    let m = matrix![ctx, [2, 1], [1, 2]];

    assert_eq!(m.det().unwrap().to_string(), "3");
    let ev: Vec<String> = m
        .eigenvals()
        .unwrap()
        .iter()
        .map(|e| e.to_string())
        .collect();
    assert_eq!(ev, ["3", "1"]);
    let lam = ctx.symbol("λ");
    println!("char poly: {}", m.char_poly(&lam).unwrap());
    let d = m.diagonalize().unwrap().d;
    assert_eq!(d.get(0, 0).to_string(), "3");
    let et = m.matrix_exp_t(&t).unwrap();
    println!("exp(tM) = {et}");
    let pn = m.matrix_pow_symbolic(&n).unwrap();
    assert_eq!(pn.get(0, 0).to_string(), "1/2*3^n + 1/2");
    let _sq = m.matrix_sqrt().unwrap();

    let spd = matrix![ctx, [4, 12, -16], [12, 37, -43], [-16, -43, 98]];
    let l = spd.cholesky().unwrap();
    assert_eq!(l.get(2, 0).to_string(), "-8");
    assert_eq!(spd.is_positive_definite(), Some(true));
    let Qr { q: qm, r: rm } = matrix![ctx, [1, 1, 0], [1, 0, 1], [0, 1, 1]].qr().unwrap();
    assert_eq!(qm.is_orthogonal(), Some(true));
    println!("R = {rm}");

    let cubic = matrix![ctx, [0, 1, 0], [0, 0, 1], [1, 1, 0]]
        .eigenvals()
        .unwrap();
    println!("{}", cubic[0]);
    assert!(cubic[0].to_string().starts_with("RootOf("));

    // 0.3: index-list extraction, exact rationals in and out, three-valued structure tests
    assert_eq!(m.extract(&[1, 0], &[0]).unwrap(), matrix![ctx, [1], [2]]);
    let fr = Matrix::from_rational_rows(&ctx, &[vec![q(1, 2), q(3, 1)]]).unwrap();
    println!("{fr}");
    assert_eq!(fr.get(0, 0), &ctx.rational(1, 2));
    assert_eq!((&m - &m.transpose()).is_zero(), Some(true));

    // 0.3.5: QMatrix / ZMatrix — plain exact matrices over ℚ / ℤ
    let h = QMatrix::from_fn(4, 4, |i, j| q(1, (i + j + 1) as i64)).unwrap();
    assert_eq!(h.det().unwrap(), q(1, 6_048_000));
    assert_eq!(h.inv().unwrap()[(3, 3)], q(2800, 1));
    let (r, pivots) = QMatrix::from_i64(&[&[1, 2, 3], &[4, 5, 6]]).unwrap().rref();
    println!("rref = {r:?}, pivots = {pivots:?}");
    assert_eq!(r, QMatrix::from_i64(&[&[1, 0, -1], &[0, 1, 2]]).unwrap());
    assert_eq!(pivots, vec![0, 1]);
    let s = ZMatrix::from_i64(&[&[2, 4, 4], &[-6, 6, 12], &[10, -4, -16]])
        .unwrap()
        .smith_normal_form();
    assert_eq!(
        s,
        ZMatrix::from_i64(&[&[2, 0, 0], &[0, 6, 0], &[0, 0, 12]]).unwrap()
    );

    // 0.9: singular values, rank-deficient pinv, rank decomposition, permanent, inv_mod, exact LLL
    let sv = matrix![ctx, [1, 2], [3, 4]].singular_values().unwrap();
    println!(
        "singular values: {:?}",
        sv.iter().map(|s| s.to_string()).collect::<Vec<_>>()
    );
    let pinv = matrix![ctx, [1, 2], [2, 4]].pinv().unwrap();
    println!("pinv of a rank-1 matrix:\n{pinv}");
    assert_eq!(pinv, matrix![ctx, [1 / 25, 2 / 25], [2 / 25, 4 / 25]]);
    let RankDecomposition { c, f } = matrix![ctx, [1, 2, 3], [4, 5, 6], [7, 8, 9]]
        .rank_decomposition()
        .unwrap();
    assert_eq!(
        c.matmul(&f).unwrap().eval(),
        matrix![ctx, [1, 2, 3], [4, 5, 6], [7, 8, 9]]
    );
    println!(
        "permanent = {}",
        matrix![ctx, [1, 2], [3, 4]].permanent().unwrap()
    );
    println!(
        "inv_mod 5 = {}",
        matrix![ctx, [1, 2], [3, 4]].inv_mod(5).unwrap()
    );
    let reduced = ZMatrix::from_i64(&[&[1, 1, 1], &[-1, 0, 2], &[3, 5, 6]])
        .unwrap()
        .lll_default()
        .unwrap();
    println!("LLL = {reduced:?}");
}

fn certified_inequalities() {
    println!("\n--- Certified Inequalities and Lean Export ---");
    use symplex::certificates::{BoxBound, BoxOutcome, prove_nonnegative_on_box};
    let ctx = Context::new();
    syms!(ctx; x, y);
    let square = [
        BoxBound {
            var: x.clone(),
            lo: ctx.int(0),
            hi: ctx.int(1),
        },
        BoxBound {
            var: y.clone(),
            lo: ctx.int(0),
            hi: ctx.int(1),
        },
    ];

    let cert = match prove_nonnegative_on_box(&(1 - &x * &y), &square, 2).unwrap() {
        BoxOutcome::Proved(c) => c,
        other => panic!("{other:?}"),
    };
    println!("{cert}");
    assert_eq!(
        cert.to_string(),
        "-x*y + 1 = -y + y*(-x + 1) + 1, 0 ≤ x ≤ 1, 0 ≤ y ≤ 1"
    );
    assert!(cert.verify());
    let lean = cert.to_lean("one_minus_xy").unwrap();
    print!("{lean}");
    assert_eq!(
        lean,
        "theorem one_minus_xy (x y : ℝ) (_h_x_lo : (0 : ℝ) ≤ x) (h_x_hi : x ≤ (1 : ℝ)) (h_y_lo : (0 : ℝ) ≤ y)\n    (h_y_hi : y ≤ (1 : ℝ)) :\n    0 ≤ -(x * y) + 1 := by\n  nlinarith [sub_nonneg.mpr h_y_hi, mul_nonneg (sub_nonneg.mpr h_x_hi) (sub_nonneg.mpr h_y_lo)]\n"
    );

    match prove_nonnegative_on_box(&(&x * &y - ctx.rational(1, 2)), &square, 2).unwrap() {
        BoxOutcome::Refuted { point, value, .. } => {
            println!("refuted at {point:?}: {value}");
            assert_eq!(value.to_string(), "-1/2");
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(
        ((&x - 1) / (2 * &x)).to_lean().unwrap(),
        "(x - 1) / (2 * x)"
    );
    assert_eq!(
        x.sqrt().gt(&ctx.int(0)).to_lean().unwrap(),
        "0 < Real.sqrt x"
    );

    // 0.4: a polyhedron whose facets depend on a parameter j ≥ j₀.
    use symplex::certificates::{ParamBound, PolyhedronOpts, prove_nonnegative_on_polyhedron};
    syms!(ctx; j, r, t);
    let hyps = [&t - &r, &t + &j * &r - &j - 1];
    let j_bound = ParamBound {
        var: j.clone(),
        lower: ctx.int(0),
    };
    let out = prove_nonnegative_on_polyhedron(
        &(&t - 1),
        &hyps,
        Some(&j_bound),
        &PolyhedronOpts::default(),
    )
    .unwrap();
    let cert = out.certificate().unwrap();
    assert_eq!(
        cert.to_string(),
        "(j + 1)*(t - 1) = j*h0 + h1; h0 = -r + t, h1 = j*r - j + t - 1; j ≥ 0"
    );
    let lean = cert.to_lean("needs_lambda").unwrap();
    print!("{lean}");
    assert!(lean.contains("have h0J := mul_nonneg hJ0 h0\n"));
    assert!(lean.contains("have hg' := nonneg_of_mul_nonneg_right hg (by linarith only [hJ0])\n"));
    assert!(lean.ends_with("  linarith only [hg']\n"));

    // 0.6: sums of squares.
    use symplex::certificates::{SosOpts, prove_sos};
    let z = ctx.symbol("z");
    let amgm = x.powi(4) + y.powi(4) + z.powi(4) - &x * &y * &z * 4 + 1;
    let out = prove_sos(
        &amgm,
        &[x.clone(), y.clone(), z.clone()],
        &SosOpts::default(),
    )
    .unwrap();
    let sos = out.certificate().expect("AM-GM is a sum of squares");
    assert!(sos.verify());
    println!("{sos}");
    assert!(
        sos.to_string()
            .starts_with("x^4 + y^4 + z^4 - 4*x*y*z + 1 = ")
    );
    let lean = sos.to_lean("amgm3").unwrap();
    assert!(lean.contains(":= by ring\n") && lean.ends_with("  rw [h]\n  positivity\n"));
}

fn exact_optimization() {
    println!("\n--- Exact Optimization and Integer Lattices ---");
    use symplex::linprog::{feasible_nonneg, q, qi};
    use symplex::normalforms::hermite_normal_form_with_transform;
    let ctx = Context::new();

    // max 5x + 4y  s.t.  6x + 4y ≤ 24,  x + 2y ≤ 6,  x, y ≥ 0
    let sol = LpProblem::maximize(vec![qi(5), qi(4)])
        .le(vec![qi(6), qi(4)], qi(24))
        .le(vec![qi(1), qi(2)], qi(6))
        .solve()
        .unwrap();
    println!(
        "status = {:?}, x = {:?}, objective = {:?}, duals = {:?}",
        sol.status,
        sol.x_ex(&ctx),
        sol.objective,
        sol.duals
    );
    assert_eq!(sol.status, LpStatus::Optimal);
    assert_eq!(sol.x, vec![qi(3), q(3, 2)]);
    assert_eq!(sol.objective, Some(qi(21)));
    assert_eq!(sol.duals, vec![q(3, 4), q(1, 2)]);

    // x + y ≤ 1 and x + y ≥ 2 cannot both hold — here is the proof
    let bad = LpProblem::minimize(vec![qi(0), qi(0)])
        .le(vec![qi(1), qi(1)], qi(1))
        .ge(vec![qi(1), qi(1)], qi(2))
        .solve()
        .unwrap();
    println!("status = {:?}, farkas = {:?}", bad.status, bad.farkas);
    assert_eq!(bad.status, LpStatus::Infeasible);
    assert_eq!(bad.farkas, Some(vec![qi(1), qi(-1)]));

    // "Is there μ ≥ 0 with Aμ = b?", exactly
    let mu = feasible_nonneg(
        &[vec![q(1, 3), q(1, 7)], vec![qi(1), qi(-1)]],
        &[qi(1), qi(0)],
    )
    .unwrap();
    assert_eq!(mu, Some(vec![q(21, 10), q(21, 10)]));

    // Integer normal forms: H = U·A (row style), S = U·A·V, ℤ-basis of the kernel
    let a = matrix![ctx, [2, 4, 4], [-6, 6, 12], [10, -4, -16]];
    let HermiteNormalForm { h, u } = hermite_normal_form_with_transform(&a).unwrap();
    println!("H = {h}");
    assert_eq!(h, matrix![ctx, [2, 4, 4], [0, 6, 0], [0, 0, 12]]);
    assert_eq!((&u * &a).eval(), h);
    assert_eq!(u.det().unwrap(), ctx.int(-1));
    assert_eq!(
        a.smith_normal_form().unwrap(),
        matrix![ctx, [2, 0, 0], [0, 6, 0], [0, 0, 12]]
    );
    let kernel = matrix![ctx, [2, 1, 1]].integer_nullspace().unwrap();
    println!("integer kernel of [2 1 1]: {kernel:?}");
    assert_eq!(
        kernel,
        vec![matrix![ctx, [1], [0], [-2]], matrix![ctx, [0], [1], [-1]]]
    );
}

fn transforms() {
    println!("\n--- Transforms ---");
    let ctx = Context::new();
    syms!(ctx; t, w, s, x);
    let a = ctx.symbol_with("a", &[Assumption::Positive]).unwrap();

    assert_eq!(
        (-&a * t.abs())
            .exp()
            .fourier_transform(&t, &w)
            .unwrap()
            .to_string(),
        "2*a/(a^2 + w^2)"
    );
    assert_eq!(
        (-t.powi(2))
            .exp()
            .fourier_transform(&t, &w)
            .unwrap()
            .to_string(),
        "sqrt(pi)*exp(-1/4*w^2)"
    );
    let (mf, strip) = (1 / (1 + &x)).mellin_transform(&x, &s).unwrap();
    assert_eq!(mf.to_string(), "pi/sin(s*pi)");
    assert_eq!(strip.to_string(), "re(s) > 0 & 1 > re(s)");
    assert_eq!(t.sin().laplace(&t, &s).to_string(), "1/(s^2 + 1)");
    assert_eq!(
        ((&s * -2).exp() / &s).inverse_laplace(&s, &t).to_string(),
        "H(t - 2)"
    );
    let sq = x
        .sign()
        .fourier_series_on(&x, &(-ctx.pi()), &ctx.pi(), 5)
        .unwrap()
        .truncate(5);
    println!("{mf} on {strip}\n{sq}");
    assert_eq!(
        sq.to_string(),
        "4*sin(x)/pi + 4*sin(3*x)/(3*pi) + 4*sin(5*x)/(5*pi)"
    );
}

fn number_theory() {
    println!("\n--- Number Theory and Combinatorics ---");
    use symplex::combinatorics::*;
    use symplex::diophantine;
    use symplex::ntheory::*;

    assert!(!isprime(561));
    let f = factorint(1_099_532_599_387u64);
    println!("{f:?}");
    assert_eq!(
        f,
        vec![(Integer::from(1_048_583), 1), (Integer::from(1_048_589), 1)]
    );
    assert_eq!(sqrt_mod(2, 7), Some(Integer::from(3)));
    assert_eq!(discrete_log(3, 13, 17), Some(Integer::from(4)));
    assert_eq!(primepi(1_000_000), Some(78498));
    let cf = continued_fraction_periodic(23).unwrap();
    assert_eq!(cf.pre_period, vec![Integer::from(4)]);
    assert_eq!(cf.period.len(), 4);
    assert_eq!(
        diophantine::pell(61),
        Some((Integer::from(1766319049u64), Integer::from(226153980u64)))
    );
    assert_eq!(
        diophantine::sum_of_two_squares(65),
        Some((Integer::from(4), Integer::from(7)))
    );
    assert_eq!(stirling2(10, 4), Some(Integer::from(34105)));
    assert_eq!(partition_count(100), Some(Integer::from(190569292)));
    assert_eq!(crt_i64(&[2, 3, 2], &[3, 5, 7]), Some(23));
    assert_eq!(igcd(&[12i64, 18, 30]), Integer::from(6));
    assert_eq!(ilcm(&[4i64, 6, 10]), Integer::from(60));
    // 0.10
    use symplex::linprog::qi;
    println!(
        "nthroot_mod(11, 4, 19) = {:?}",
        nthroot_mod(11, 4, 19, true)
    );
    let roots = polynomial_congruence(&[1, 0, -3, 5].map(Integer::from), 1000003);
    println!("x³ − 3x + 5 ≡ 0 mod 1000003: {roots:?}");
    println!("is_carmichael(561) = {}", is_carmichael(561));
    let conv = symplex::discrete::convolution(&[qi(1), qi(2), qi(3)], &[qi(4), qi(5), qi(6)]);
    println!(
        "convolution = {:?}",
        conv.iter().map(|q| q.to_string()).collect::<Vec<_>>()
    );
    let ntt =
        symplex::discrete::ntt(&[1, 2, 3, 4].map(Integer::from), Integer::from(998244353)).unwrap();
    println!("ntt = {ntt:?}");
    println!("number theory OK");
}

fn numerical_toolbox() {
    println!("\n--- Numerical Toolbox ---");
    use symplex::optimize::{DeOpts, brent_root, nelder_mead, poly_fit};

    let ctx = Context::new();
    syms!(ctx; x, y);

    // Bracketed roots (Brent–Dekker), on a closure or on a compiled expression
    let root = brent_root(|t| t * t - 2.0, 0.0, 2.0, &RootOpts::default()).unwrap();
    println!("√2 ≈ {root}");
    assert!((root - 2f64.sqrt()).abs() < 1e-12);
    let dottie = (x.cos() - &x).find_root_bracket(&x, 0.0, 1.0).unwrap();
    println!("cos x = x at {dottie}");
    assert!((dottie - 0.739_085_133_215_160_6).abs() < 1e-12);

    // Nelder–Mead: local minimum from a starting point
    let bowl = nelder_mead(
        |p| (p[0] - 1.0).powi(2) + (p[1] + 2.0).powi(2),
        &[0.0, 0.0],
        &MinimizeOpts::default(),
    )
    .unwrap();
    assert!(bowl.converged);
    assert!((bowl.x[0] - 1.0).abs() < 1e-6 && (bowl.x[1] + 2.0).abs() < 1e-6);
    let rosen = (1 - &x).powi(2) + 100 * (&y - &x.powi(2)).powi(2);
    let r = rosen.minimize_numeric(&[&x, &y], &[-1.2, 1.0]).unwrap();
    println!(
        "Rosenbrock: x = {:?}, f = {:e}, converged = {}",
        r.x, r.fun, r.converged
    );
    assert!(r.converged);
    assert!((r.x[0] - 1.0).abs() < 1e-6 && (r.x[1] - 1.0).abs() < 1e-6);
    assert!(r.fun < 1e-12);

    // Differential evolution: global minimum in a closed box, deterministic for a given seed
    let himmelblau = (&x.powi(2) + &y - 11).powi(2) + (&x + &y.powi(2) - 7).powi(2);
    let square = [Interval::closed(-5.0, 5.0), Interval::closed(-5.0, 5.0)];
    let g = himmelblau
        .minimize_global_numeric(&[&x, &y], &square, &DeOpts::default())
        .unwrap();
    println!("Himmelblau: x = {:?}, f = {:e}", g.x, g.fun);
    assert!(g.fun < 1e-8);

    // Brent scalar minimisation, and least-squares fits (f64 via Householder QR, or exact rational)
    let m = (&x * x.ln()).minimize_scalar_numeric(&x, 0.1, 2.0).unwrap();
    println!("x ln x: min at {} with value {}", m.x, m.value);
    assert!((m.x - (-1.0f64).exp()).abs() < 1e-6);
    assert!((m.value + (-1.0f64).exp()).abs() < 1e-12);
    let c = poly_fit(&[0.0, 1.0, 2.0, 3.0], &[1.0, 3.0, 9.0, 19.0], 2).unwrap();
    println!("poly_fit: {c:?}");
    assert!((c[0] - 1.0).abs() < 1e-9 && c[1].abs() < 1e-9 && (c[2] - 2.0).abs() < 1e-9);
    let pts = [
        (ctx.int(0), ctx.int(1)),
        (ctx.int(1), ctx.int(0)),
        (ctx.int(2), ctx.int(4)),
        (ctx.int(3), ctx.int(2)),
    ];
    let line = Ex::poly_fit_points(&ctx, &pts, &x, 1).unwrap();
    println!("exact least-squares line: {line}");
    assert_eq!(line.to_string(), "7/10*x + 7/10");
}

fn codegen() {
    println!("\n--- Code Generation ---");
    let ctx = Context::new();
    syms!(ctx; x, y);
    let f = &x.sin().powi(2) + &(&x * 2 + &y).exp() * 3;

    let rust = f.to_rust_fn("f", &["x", "y"]).unwrap();
    println!("{rust}");
    assert!(rust.contains("3_f64.mul_add(2_f64.mul_add(x, y).exp(), x.sin().powi(2))"));
    let c = f.to_c_fn("f", &["x", "y"]).unwrap();
    println!("{c}");
    assert!(c.contains("#include <math.h>"));
    assert!(c.contains("fma(3.0, exp(fma(2.0, x, y)), pow(sin(x), 2.0))"));
    assert!(
        x.lambertw()
            .to_c_fn("w0", &["x"])
            .unwrap()
            .contains("symplex_lambert_w0")
    );

    let opts = CodegenOptions {
        precision: Precision::F32,
        checked_domain: true,
        ..Default::default()
    };
    let g = x.ln().to_c_fn_with_options("g", &["x"], &opts).unwrap();
    println!("{g}");
    assert!(g.contains("assert(x > 0.0f), logf(x)"));

    let cf = f.compile(&["x", "y"]).unwrap();
    let v = cf(&[0.5, 0.25]);
    let grad = Ex::compile_many(&[&f.diff(&x), &f.diff(&y)], &["x", "y"]).unwrap();
    let gv = grad.call_vec(&[0.5, 0.25]);
    println!("f = {v}, ∇f = {gv:?}");
    assert!((v - (0.5f64.sin().powi(2) + 3.0 * (1.25f64).exp())).abs() < 1e-12);

    let tex = f.to_latex();
    println!("{tex}");
    assert_eq!(tex, r"\sin^{2}\left(x\right) + 3\exp\left(2x + y\right)");
}

fn units() {
    println!("\n--- Compile-Time Dimensional Analysis ---");
    use symplex::quantities::*;

    let ctx = Context::new();
    let formulas = || -> Result<(), SymplexError> {
        quantities!(ctx; m: Mass, a: Acceleration, g: Acceleration, t: Time);
        let force = dim!(ctx, Force: m * a);
        println!("F = {force}");

        let position = dim!(ctx, Length: 1 / 2 * g * t ^ 2);
        let velocity = Velocity::of(position.diff(&t));
        println!("v = {velocity}");
        assert_eq!(velocity.to_string(), "g*t [m/s]");
        Ok(())
    };
    formulas().unwrap();
}

fn algebraic_numbers_and_analysis() {
    println!("\n--- Algebraic Numbers, Gröbner Bases and Function Analysis (0.9) ---");
    let ctx = Context::new();
    syms!(ctx; x, y, a, b, c);
    let alpha = ctx.int(2).sqrt() + ctx.int(3).sqrt();
    let mp = alpha.minimal_polynomial(&x).unwrap();
    println!("minpoly(√2 + √3) = {mp}");
    assert_eq!(mp, &x.powi(4) - 10 * &x.powi(2) + 1);
    let g = (&x.powi(2) - &y.powi(2)).gcd_all(&(&x - &y)).unwrap();
    println!("gcd(x² − y², x − y) = {g}");
    let basis = Ex::groebner(
        &[&x.powi(2) + &y.powi(2) - 1, &x - &y],
        &[x.clone(), y.clone()],
        MonomialOrder::Lex,
    )
    .unwrap();
    println!(
        "groebner = {:?}",
        basis.iter().map(|e| e.to_string()).collect::<Vec<_>>()
    );
    let roots = (&x.powi(3) - 2 * &x).real_roots(&x).unwrap();
    println!(
        "real roots of x³ − 2x: {:?}",
        roots.iter().map(|r| r.to_string()).collect::<Vec<_>>()
    );
    assert_eq!(roots.len(), 3);
    let (_, factors) = (&x.powi(2) + 1).factor_mod(&x, 5).unwrap();
    println!(
        "x² + 1 mod 5 = {:?}",
        factors
            .iter()
            .map(|(f, m)| format!("({f})^{m}"))
            .collect::<Vec<_>>()
    );
    let disc = (&a * &x.powi(2) + &b * &x + &c)
        .discriminant_symbolic(&x)
        .unwrap();
    println!("disc(ax² + bx + c) = {disc}");
    assert_eq!(disc, (&b.powi(2) - 4 * &a * &c).expand());

    // SymPy's calculus.util on Ex
    let f = &x.powi(3) - 3 * &x;
    let interval = ctx.interval(&ctx.int(-2), &ctx.int(2), IntervalKind::Closed);
    println!(
        "stationary points: {}",
        f.stationary_points(&x, None).unwrap()
    );
    println!("max on [-2, 2] = {}", f.maximum(&x, &interval).unwrap());
    assert_eq!(f.maximum(&x, &interval).unwrap(), ctx.int(2));
    println!(
        "singularities(1/(x² − 1)) = {}",
        (1 / (&x.powi(2) - 1)).singularities(&x, None).unwrap()
    );
    println!(
        "x³ increasing on ℝ: {:?}",
        x.powi(3).is_increasing(&x, &ctx.reals())
    );
    let period = ((2 * &x).sin() + (3 * &x).cos()).periodicity(&x).unwrap();
    println!("periodicity(sin 2x + cos 3x) = {period}");
    assert_eq!(period, 2 * ctx.pi());
}

fn more_special_functions() {
    println!("\n--- More Special Functions (0.9) ---");
    let ctx = Context::new();
    syms!(ctx; x);
    let anti = x.powi(2).exp().integrate(&x);
    println!("∫ e^(x²) dx = {anti}");
    assert!(!anti.has_unevaluated());
    println!("∫ sinh(x)/x dx = {}", (x.sinh() / &x).integrate(&x));
    println!(
        "erfi(0.7) = {}",
        x.erfi()
            .subs(&x, &ctx.rational(7, 10))
            .eval_decimal(15)
            .unwrap()
    );
    println!(
        "Li₂(1/2) = {}",
        ctx.rational(1, 2).polylog(&ctx.int(2)).eval()
    );
    println!("K(0) = {}", ctx.int(0).elliptic_k().eval());
    println!("d/dx Ai(x) = {}", x.airyai().diff(&x));
    println!(
        "P₂^1(x) = {}",
        x.assoc_legendre(&ctx.int(2), &ctx.int(1)).eval()
    );
    let e = expr!(ctx, airyai(x) + polylog(2, x));
    println!("{e}");
}

fn statistics() {
    println!("\n--- Probability and Statistics (0.11) ---");
    use symplex::stats::{self, Distribution, RandomVariable, Rng};
    let ctx = Context::new();
    let x = RandomVariable::new(&ctx, "X", Distribution::normal(ctx.int(0), ctx.int(1)));
    let y = RandomVariable::new(&ctx, "Y", Distribution::exponential(ctx.int(3)));
    let b = RandomVariable::new(
        &ctx,
        "B",
        Distribution::binomial(ctx.int(5), ctx.rational(1, 3)),
    );

    let e = x.expectation(&(x.symbol().powi(2) + 3 * x.symbol()));
    println!("E[X² + 3X] = {e}");
    assert_eq!(e, ctx.int(1));
    let p = y.probability(&y.symbol().gt(&ctx.int(1))).unwrap();
    println!("P(Y > 1) = {p}");
    let pb = b.probability(&b.symbol().gt(&ctx.int(2))).unwrap();
    println!("P(B > 2) = {pb}");
    assert_eq!(pb, ctx.rational(17, 81));
    println!("skew(Y) = {}, kurt(B) = {}", y.skewness(), b.kurtosis());
    println!("cdf_X(t) = {}", x.cdf(&ctx.symbol("t")));
    println!("quantile_Y(p) = {}", y.quantile(&ctx.symbol("p")).unwrap());
    println!(
        "E[X | X > 0] = {}",
        stats::conditional_expectation(&x, x.symbol(), &x.symbol().gt(&ctx.int(0))).unwrap()
    );
    println!(
        "cov(X, 2X) = {}",
        stats::covariance(&[&x], x.symbol(), &(2 * x.symbol())).unwrap()
    );
    let z = RandomVariable::new(&ctx, "Z", Distribution::normal(ctx.int(1), ctx.int(2)));
    println!("X + Z ~ {}", stats::sum_distribution(&x, &z).unwrap());
    println!(
        "P(X < Z) = {}",
        stats::probability(&[&x, &z], &x.symbol().lt(z.symbol())).unwrap()
    );
    println!("H(X) = {}", x.entropy());
    let coin = Distribution::try_finite(
        &ctx,
        vec![
            (ctx.int(1), ctx.rational(2, 3)),
            (ctx.int(0), ctx.rational(1, 3)),
        ],
    )
    .unwrap();
    let c = RandomVariable::new(&ctx, "C", coin);
    println!("E[C] = {}, Var[C] = {}", c.mean(), c.variance());
    let samples = y.sample(20_000, &mut Rng::new(1)).unwrap();
    let mean = samples.iter().sum::<f64>() / samples.len() as f64;
    println!("sample mean of Exp(3) ≈ {mean:.3}  (exact 1/3)");
    assert!((mean - 1.0 / 3.0).abs() < 0.01);
}

fn parsing_and_interchange() {
    println!("\n--- Parsing, Interchange and More Code Targets (0.10) ---");
    let ctx = Context::new();
    syms!(ctx; x);
    let cond = ctx.parse_bool("x > 0 and x < 1").unwrap();
    println!("{cond}  →  {}", cond.to_lean().unwrap());
    let e = ctx.parse_implicit("2x + 3(x - 1)").unwrap();
    println!("{e}  (= {})", e.expand());
    assert_eq!(e.expand(), 5 * &x - 3);
    let f = &x.powi(2) + 1;
    println!("{}", f.to_mathml().unwrap());
    println!("{}", (2 * &x + 1).to_srepr());
    println!("{}", (x.sin().powi(2) + x.exp()).to_python().unwrap());
    println!("{}", x.sin().to_numpy().unwrap());
    println!("{}", (x.exp() + x.sin().powi(2)).to_julia().unwrap());
    let dot = f.to_dot();
    assert!(dot.starts_with("digraph"));
}

fn api_model() {
    println!("\n--- The API Model ---");
    let ctx = Context::new();
    syms!(ctx; x);
    // ∫ x^x dx has no elementary antiderivative (exp(x²) integrates to erfi
    // since 0.9, exp(exp(x)) to Ei(exp(x)) since 0.44).
    let hard_expr = x.pow(&x);
    let anti = hard_expr.integrate(&x);
    if anti.has_unevaluated() {
        println!("integration produced formal result: {anti}");
    }
    assert!(anti.has_unevaluated());
    // RootOf is not "unevaluated".
    let quintic_root = &(&x.powi(5) - &x - 1).solve(&x).unwrap()[0];
    assert!(!quintic_root.has_unevaluated());
    println!("{quintic_root} is a complete answer");
}

fn main() {
    println!("=== README snippets ===\n");
    quick_example();
    calculus();
    definite_integration();
    summation();
    complex_analysis();
    algebra();
    polynomials();
    rule_engine();
    solving();
    odes();
    sets_and_logic();
    linear_algebra();
    exact_optimization();
    certified_inequalities();
    transforms();
    number_theory();
    numerical_toolbox();
    codegen();
    units();
    algebraic_numbers_and_analysis();
    more_special_functions();
    statistics();
    parsing_and_interchange();
    api_model();
    println!("\n✓ Every README snippet ran.");
}
