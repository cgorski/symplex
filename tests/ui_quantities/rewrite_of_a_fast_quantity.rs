//! A fast quantity is a number: there is nothing to rewrite.

use symplex::quantities::unit::*;

fn main() {
    let _ = (2.0 * METER).rewrite(|e| e.expand());
}
