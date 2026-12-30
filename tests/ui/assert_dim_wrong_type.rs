// The reason of the `compile_fail` example of `assert_dim!`: the wrong type.
#![allow(unused)]
use symplex::prelude::*;
use symplex::units::*;

fn main() {
    let ctx = Context::new();
    let v = Velocity::symbol(&ctx, "v");
    let t = Time::symbol(&ctx, "t");
    let _ = symplex::assert_dim!(v.diff_wrt(&t), Force);
}
