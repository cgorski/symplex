//! `symplex::quantities`: typed physical quantities.
//!
//! The programs that must not compile are `tests/ui_quantities/`, driven by
//! `tests/ui_quantities_tests.rs`.  The factors of the units are compared
//! with pint through `tests/quantities/pint_factors.tsv`, which
//! `scripts/gen_pint_factors.py` writes.

#[path = "quantities/any.rs"]
mod any;
#[path = "quantities/check.rs"]
mod check;
#[path = "quantities/code.rs"]
mod code;
#[path = "quantities/conveniences.rs"]
mod conveniences;
#[path = "quantities/doors.rs"]
mod doors;
#[path = "quantities/files.rs"]
mod files;
#[path = "quantities/first_programs.rs"]
mod first_programs;
#[path = "quantities/fit_plot.rs"]
mod fit_plot;
#[path = "quantities/formulas.rs"]
mod formulas;
#[path = "quantities/own_kinds.rs"]
mod own_kinds;
#[path = "quantities/printing.rs"]
mod printing;
#[path = "quantities/rules.rs"]
mod rules;
#[path = "quantities/solving.rs"]
mod solving;
#[path = "quantities/space.rs"]
mod space;
#[path = "quantities/stories_common.rs"]
mod stories_common;
#[path = "quantities/stories_uncommon.rs"]
mod stories_uncommon;
#[path = "quantities/symbols.rs"]
mod symbols;
#[path = "quantities/together.rs"]
mod together;
#[path = "quantities/unit_factors.rs"]
mod unit_factors;
