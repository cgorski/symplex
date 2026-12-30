// MUST COMPILE — suffixed literals and integer variables: every `Scalar`
// integer on the right, `i64` on the left.
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let x = ctx.symbol_typed("x");
    let ex = ctx.symbol("x");

    assert_eq!(&x + 2_u64, &ex + 2);
    assert_eq!(&x * 3_i32, &ex * 3);
    assert_eq!(&x - 5_i128, &ex - 5);
    assert_eq!(&x * 7_u32, &ex * 7);
    assert_eq!(&x / 4_i64, &ex / 4);
    assert_eq!(2_i64 * &x, 2 * &ex);
    let n: i64 = 4;
    assert_eq!(n * &x, 4 * &ex);
    assert_eq!(&x * n, &ex * 4);
    let k: i32 = 3;
    assert_eq!(&x * k, &ex * 3);
    for i in 1..=3 {
        // `i` is inferred as `i64` from the operator on the left.
        assert_eq!(i * &x, &ex * i);
    }
}
