//! The programs of `tests/ui_quantities/` must not compile: one mistake with
//! `symplex::quantities` each, and the message of the compiler as a snapshot
//! beside it.  The messages are part of the interface: a user meets them
//! before the documentation.
//!
//! The numbers in `Dim<…>` have long paths here, `symplex::quantities::exponent::P1`,
//! and short names in a user's crate, `Dim<P1, P1, N2, Z0, Z0, Z0, Z0>`: the
//! compiler shortens a name that it knows only once, and `trybuild` gives the
//! programs the dependencies of this crate, among them `typenum` with a `P1`
//! of its own.
//!
//! As in `tests/ui_symbol_tests.rs` the snapshots are tied to the wording of
//! one rustc.  Run them on the pinned toolchain; on another one the test
//! compares nothing and says so.
//!
//! ```bash
//! cargo +1.95.0 test --test ui_quantities_tests
//! TRYBUILD=overwrite cargo +1.95.0 test --test ui_quantities_tests   # refresh
//! ```

use std::path::Path;
use std::process::Command;

/// The toolchain of the `*.stderr` files: `UI_TOOLCHAIN` in
/// `.github/workflows/ci.yml`.
const SNAPSHOT_TOOLCHAIN: &str = "1.95.0";

/// The version of the cargo that runs this test, which `trybuild` calls.
fn toolchain_version() -> Option<String> {
    let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let out = Command::new(cargo).arg("--version").output().ok()?;
    let text = String::from_utf8(out.stdout).ok()?;
    text.split_whitespace().nth(1).map(str::to_owned)
}

#[test]
fn quantities_compile_fail() {
    let version = toolchain_version();
    if version.as_deref() != Some(SNAPSHOT_TOOLCHAIN) {
        eprintln!(
            "quantities_compile_fail: NOT RUN — the snapshots are worded by rustc \
             {SNAPSHOT_TOOLCHAIN}, this is {version:?}.  Run \
             `cargo +{SNAPSHOT_TOOLCHAIN} test --test ui_quantities_tests`."
        );
        return;
    }
    trybuild::TestCases::new().compile_fail("tests/ui_quantities/*.rs");
}

/// If CI's pin moved and the constant here did not, the job would pass
/// without comparing.
#[test]
fn snapshot_toolchain_is_the_ci_pin() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(".github/workflows/ci.yml");
    // The published crate has no `.github/`: there is no pin to compare with.
    let Ok(ci) = std::fs::read_to_string(&path) else {
        return;
    };
    let pin = format!("UI_TOOLCHAIN: \"{SNAPSHOT_TOOLCHAIN}\"");
    assert!(
        ci.contains(&pin),
        "{} does not contain `{pin}`: update SNAPSHOT_TOOLCHAIN here and refresh the snapshots",
        path.display()
    );
}
