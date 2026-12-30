// MUST COMPILE — a symbol moved into a thread and shared between threads
// (`Send + Sync`, as `Ex`); book/src/getting-started/key-concepts.md:44.
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let ctx2 = ctx.clone();
    let x = ctx.symbol_typed("x");

    let moved = x.clone();
    let printed = std::thread::spawn(move || format!("{}", moved.powi(2)))
        .join()
        .unwrap();
    assert_eq!(printed, "x^2");
    std::thread::spawn(move || {
        let y = ctx2.symbol_typed("y");
        println!("{}", y.powi(2));
    })
    .join()
    .unwrap();
    std::thread::scope(|s| {
        s.spawn(|| assert_eq!(x.name(), "x"));
        s.spawn(|| assert_eq!((&x + 1).to_string(), "x + 1"));
    });
}
