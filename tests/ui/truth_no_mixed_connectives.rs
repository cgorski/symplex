use symplex::Truth;

// The connectives take two `Truth`s; a `bool` is lifted by `Truth::from`.
fn main() {
    let t = Truth::Unknown;
    let _ = t & true;
    let _ = t | false;
}
