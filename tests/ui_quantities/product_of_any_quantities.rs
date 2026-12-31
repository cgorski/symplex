//! What can fail at run time is a method that returns a `Result`.

use symplex::quantities::AnyQuantity;

fn work(force: &AnyQuantity<f64>, way: &AnyQuantity<f64>) {
    let _ = force * way;
}

fn main() {}
