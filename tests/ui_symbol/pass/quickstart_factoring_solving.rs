// PORTED SNIPPET — examples/quickstart.rs:127-147 (sections 7 and 8),
// verbatim except the typed `syms!`.
use symplex::prelude::*;

include!("../support/syms.rs");

fn main() {
    let ctx = Context::new();
    syms!(ctx; x);

    println!("--- Factoring ---");
    println!("x² - 1 = {}", expr!(ctx, x ^ 2 - 1).factor(&x));
    println!("x² - 5x + 6 = {}", expr!(ctx, x ^ 2 - 5 * x + 6).factor(&x));
    println!("x⁴ - 1 = {}", expr!(ctx, x ^ 4 - 1).factor(&x));

    println!("\n--- Equation Solving ---");
    let roots = expr!(ctx, x ^ 2 - 5 * x + 6).solve_or_empty(&x);
    println!(
        "x² - 5x + 6 = 0 → {:?}",
        roots.iter().map(|r| format!("{r}")).collect::<Vec<_>>()
    );

    let cubic_roots = expr!(ctx, x ^ 3 - 6 * x ^ 2 + 11 * x - 6).solve_or_empty(&x);
    println!(
        "x³ - 6x² + 11x - 6 = 0 → {:?}",
        cubic_roots
            .iter()
            .map(|r| format!("{r}"))
            .collect::<Vec<_>>()
    );
}
