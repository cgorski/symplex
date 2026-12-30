// PORTED SNIPPET — README.md:595-608 (integral transforms), verbatim except
// `symbol_with` → `symbol_typed_with` and the typed `syms!`.
use symplex::prelude::*;

include!("../support/syms.rs");

fn main() {
    let ctx = Context::new();
    syms!(ctx; t, w, s, x);
    let a = ctx.symbol_typed_with("a", &[Assumption::Positive]).unwrap();

    (-&a * t.abs()).exp().fourier_transform(&t, &w);      // Ok(2*a/(a^2 + w^2))
    (-t.powi(2)).exp().fourier_transform(&t, &w);         // Ok(sqrt(pi)*exp(-1/4*w^2))
    (1 / (1 + &x)).mellin_transform(&x, &s);              // Ok((pi/sin(s*pi), re(s) > 0 & 1 > re(s)))
    t.sin().laplace(&t, &s);                              // 1/(s^2 + 1)
    ((&s * -2).exp() / &s).inverse_laplace(&s, &t);       // H(t - 2)
    x.sign().fourier_series_on(&x, &(-ctx.pi()), &ctx.pi(), 5).unwrap().truncate(5);
                                                          // 4*sin(x)/pi + 4*sin(3*x)/(3*pi) + 4*sin(5*x)/(5*pi)
}
