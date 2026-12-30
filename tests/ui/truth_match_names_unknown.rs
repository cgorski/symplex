use symplex::Truth;

// The undecided case is a variant that every `match` names.
fn main() {
    let t = Truth::Unknown;
    match t {
        Truth::True => {}
        Truth::False => {}
    }
}
