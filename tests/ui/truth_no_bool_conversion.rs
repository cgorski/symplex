use symplex::Truth;

// An undecided answer is neither yes nor no: there is no way to a `bool`
// that does not name the reading.
fn main() {
    let t = Truth::Unknown;
    let _: bool = t.into();
    let _ = bool::from(t);
    let _ = t as bool;
}
