// Written by `tests/quantities/code.rs`; `SYMPLEX_BLESS=1` writes it anew.

#[allow(unused_parens)]
#[must_use]
pub fn energy(
    m: ::symplex::quantities::Mass<f64>,
    g: ::symplex::quantities::Acceleration<f64>,
    h: ::symplex::quantities::Length<f64>,
    v: ::symplex::quantities::Velocity<f64>,
) -> ::symplex::quantities::Energy<f64> {
    let m = *m.si();
    let g = *g.si();
    let h = *h.si();
    let v = *v.si();
    ::symplex::quantities::Quantity::from_si((0.5_f64 * m * v.powi(2)) + (g * h * m))
}
#[must_use]
pub fn momentum(
    m: ::symplex::quantities::Mass<f64>,
    v: ::symplex::quantities::Velocity<f64>,
) -> ::symplex::quantities::Quantity<::symplex::quantities::Dim<::symplex::quantities::exponent::P1, ::symplex::quantities::exponent::P1, ::symplex::quantities::exponent::N1, ::symplex::quantities::exponent::Z0, ::symplex::quantities::exponent::Z0, ::symplex::quantities::exponent::Z0, ::symplex::quantities::exponent::Z0>, f64> /* kg*m/s */ {
    let m = *m.si();
    let v = *v.si();
    ::symplex::quantities::Quantity::from_si(m * v)
}
#[allow(unused_parens)]
#[must_use]
pub fn place(
    v: ::symplex::quantities::Velocity<f64>,
    h: ::symplex::quantities::Length<f64>,
    omega: ::symplex::quantities::AngularVelocity<f64>,
    t0: ::symplex::quantities::Time<f64>,
) -> ::symplex::quantities::Length<f64> {
    let v = *v.si();
    let h = *h.si();
    let omega = *omega.si();
    let t0 = *t0.si();
    let t_0 = (omega * t0);
    ::symplex::quantities::Quantity::from_si((3_f64 * t0 * v) + (h * (t_0.sin() + t_0.exp())))
}
#[allow(unused_parens)]
#[must_use]
pub fn root(
    m: ::symplex::quantities::Mass<f64>,
    h: ::symplex::quantities::Length<f64>,
) -> ::symplex::quantities::Quantity<::symplex::quantities::Dim<::symplex::quantities::exponent::N1_2, ::symplex::quantities::exponent::P1_2, ::symplex::quantities::exponent::Z0, ::symplex::quantities::exponent::Z0, ::symplex::quantities::exponent::Z0, ::symplex::quantities::exponent::Z0, ::symplex::quantities::exponent::Z0>, f64> /* kg^(1/2)/m^(1/2) */ {
    let m = *m.si();
    let h = *h.si();
    ::symplex::quantities::Quantity::from_si((m * h.powi(-1)).sqrt())
}
#[allow(unused_parens)]
#[must_use]
pub fn both(
    m: ::symplex::quantities::Mass<f64>,
    g: ::symplex::quantities::Acceleration<f64>,
    h: ::symplex::quantities::Length<f64>,
    v: ::symplex::quantities::Velocity<f64>,
) -> (::symplex::quantities::Energy<f64>, ::symplex::quantities::Quantity<::symplex::quantities::Dim<::symplex::quantities::exponent::P1, ::symplex::quantities::exponent::P1, ::symplex::quantities::exponent::N1, ::symplex::quantities::exponent::Z0, ::symplex::quantities::exponent::Z0, ::symplex::quantities::exponent::Z0, ::symplex::quantities::exponent::Z0>, f64> /* kg*m/s */) {
    let m = *m.si();
    let g = *g.si();
    let h = *h.si();
    let v = *v.si();
    (::symplex::quantities::Quantity::from_si(((0.5_f64 * m * v.powi(2)) + (g * h * m))),
     ::symplex::quantities::Quantity::from_si((m * v)))
}
