use symplex::Found;

fn needs_default<T: Default>() {}

// Each of these would read a part as the whole.
fn main() {
    let f = Found::complete(vec![1, 2]);
    for _ in f.clone() {}
    let _ = f.len();
    let _ = f.is_empty();
    let _ = f[0];
    let _: &[i32] = &*f;
    let _: Found<i32> = vec![1].into();
    needs_default::<Found<i32>>();
}
