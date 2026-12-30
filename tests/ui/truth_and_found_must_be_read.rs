#![deny(unused_must_use)]
use symplex::{Found, Truth};

fn is_it() -> Truth {
    Truth::Unknown
}

fn some_roots() -> Found<i32> {
    Found::complete(vec![1])
}

fn main() {
    is_it();
    some_roots();
}
