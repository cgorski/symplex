//! Text, files and formulas in one program: what one part of the run-time
//! layer gives is what the next one takes.  Each test is a small program of a
//! user; the numbers are worked out by hand in its comment.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use symplex::prelude::*;
use symplex::quantities::{unit::*, *};

type Anything<T> = Result<T, Box<dyn std::error::Error>>;

/// A calculator: the formula, its inputs and the unit of the answer come from
/// a file.
#[derive(Deserialize)]
struct Job {
    formula: String,
    answer_in: AnyUnit,
    given: BTreeMap<String, AnyQuantity>,
}

fn calculate(file: &str) -> Anything<String> {
    let job: Job = serde_json::from_str(file)?;
    let ctx = Context::new();
    let (name, right) = job.formula.split_once('=').ok_or("no equation")?;
    ctx.declare_dimension(name.trim(), job.answer_in.dimension())?;
    for (name, q) in &job.given {
        ctx.declare_dimension(name, q.dimension())?;
    }
    check_formulas(&ctx, &[&job.formula]).remove(0)?;
    let mut value = ctx.parse(right)?;
    for (name, q) in &job.given {
        value = value.subs(&ctx.symbol(name), &ctx.from_f64(*q.si())?);
    }
    let answer = AnyQuantity::from_si(value.eval_f64()?, job.answer_in.dimension());
    Ok(answer.show(&job.answer_in, 6)?)
}

/// 998·9.80665·(1.2/60)·15 = 2936.11 W; 10·2² = 40 W, where a parser that takes
/// `i` for the imaginary unit gives −40; 5 V times the elementary charge is
/// 5 eV.
#[test]
fn a_calculator_from_a_file() -> Anything<()> {
    let pump = r#"{"formula": "P = rho*g*q*h", "answer_in": "kW", "given":
        {"rho": "998 kg/m^3", "g": "9.80665 m/s^2", "q": "1.2 m^3/min", "h": "15 m"}}"#;
    assert_eq!(calculate(pump)?, "2.93611 kW");
    let heat = r#"{"formula": "P = R*i^2", "answer_in": "W", "given": {"R": "10 Ω", "i": "2 A"}}"#;
    assert_eq!(calculate(heat)?, "40 W");
    let charge = r#"{"formula": "E = e*U", "answer_in": "eV", "given": {"e": "1 e", "U": "5 V"}}"#;
    assert_eq!(calculate(charge)?, "5 eV");
    let wrong = r#"{"formula": "P = R*i", "answer_in": "W", "given": {"R": "10 Ω", "i": "2 A"}}"#;
    let e = calculate(wrong).unwrap_err().to_string();
    assert!(
        e.contains("the left side P is a power (W), the right side R*i is a voltage (V)"),
        "{e}"
    );
    Ok(())
}

/// Columns whose kinds the program does not know, each in a unit that the
/// reader of the report chose.  (1.5 + 2.5)/2 kN = 2000 N; 20 °C is 68 °F.
#[test]
fn a_table_of_unknown_columns() -> Result<(), SymplexError> {
    let file = "probe,load [kN],room [°C],count\na,1.5,20,3\nb,2.5,20,4\n";
    let table = Table::from_rows(file.lines().map(|line| line.split(',')))?;
    let wanted = BTreeMap::from([("load", "N"), ("room", "°F"), ("count", "1")]);
    let mut report = Vec::new();
    for (title, unit) in &wanted {
        for q in table.quantities(title)? {
            report.push(q.show(unit, 6)?);
        }
    }
    assert_eq!(report, ["3", "4", "1500 N", "2500 N", "68 °F", "68 °F"]);

    let load = table.quantities("load")?;
    let mean = load[0].try_add(&load[1])?.try_scaled(&0.5)?;
    assert_eq!(mean.in_unit("N")?, 2000.0);
    // The names in the first column are no numbers, and the kind is checked
    // where one is asked for.
    let e = table.quantities("probe").unwrap_err().to_string();
    assert!(
        e.ends_with("row 1 below the header `probe`: `a` is not a number"),
        "{e}"
    );
    assert!(table.column::<kind::Length>("load").is_err());
    Ok(())
}

/// The dimensions of the symbols come from the headers of a table, and the
/// formula is checked before a row is computed.  2·3² /2 = 9 J.
#[test]
fn a_formula_over_the_rows_of_a_table() -> Anything<()> {
    let table = Table::from_rows([["m [kg]", "v [km/h]"], ["2", "10.8"], ["4", "18"]])?;
    let ctx = Context::new();
    for name in ["m", "v"] {
        ctx.declare_dimension(name, table.quantities(name)?[0].dimension())?;
    }
    let energy = ctx.parse("m*v^2/2")?;
    let dimension = dimension_of(&energy)?;
    assert_eq!(dimension, Energy::dimension());
    let mut rows = Vec::new();
    for (m, v) in table.quantities("m")?.iter().zip(table.quantities("v")?) {
        let value = energy
            .subs(&ctx.symbol("m"), &ctx.from_f64(*m.si())?)
            .subs(&ctx.symbol("v"), &ctx.from_f64(*v.si())?);
        let q = AnyQuantity::from_si(value.eval_f64()?, dimension);
        rows.push(q.try_into_kind::<kind::Energy>()?);
    }
    let column = Column::from_quantities("energy", JOULE, rows);
    assert_eq!(
        (column.header(), column.values()),
        ("energy [J]".into(), &[9.0, 50.0][..])
    );
    Ok(())
}

/// Quantities of any kind become a column if they are of one kind, and a
/// column gives them back.
#[test]
fn a_column_from_quantities_of_any_kind() -> Result<(), SymplexError> {
    let list: Vec<AnyQuantity> = vec!["5 km".parse()?, "3 mi".parse()?, (200.0 * METER).into()];
    let ways: Vec<Length<f64>> = list
        .iter()
        .map(|q| q.try_into())
        .collect::<Result<_, _>>()?;
    let column = Column::from_quantities("way", KILOMETER, ways);
    assert_eq!(column.values(), [5.0, 4.828032, 0.2]);
    let back: Vec<AnyQuantity> = column.iter().map(AnyQuantity::from).collect();
    assert_eq!(back[0], list[0]);

    let mixed: Vec<AnyQuantity> = vec!["5 km".parse()?, "3 kg".parse()?];
    let e = mixed
        .iter()
        .map(Length::try_from)
        .collect::<Result<Vec<Length<f64>>, _>>();
    assert!(
        e.unwrap_err()
            .to_string()
            .contains("is a Mass (kg), expected a Length (m)")
    );
    Ok(())
}

/// One set of names for the settings, the table and single texts: a ton is
/// 907.18474 kg here.
#[test]
fn one_set_of_names_for_all_readers() -> Result<(), SymplexError> {
    let names = UnitNames::standard().with("ton", SHORT_TON);
    let table = Table::from_rows([["load [ton]"], ["2"]])?.with_names(names.clone());
    let load = &table.quantities("load")?[0];
    assert_eq!(*load, names.quantity("2 ton")?);
    assert_eq!(load.in_unit(names.unit("ton")?)?, 2.0);
    assert_eq!(
        table.column::<kind::Mass>("load")?.get(0),
        Some(2.0 * SHORT_TON)
    );
    // Where a text alone is read, nobody has said what a ton is.
    assert!(load.in_unit("ton").is_err());
    Ok(())
}

/// The unit is a text, everything else is typed: 8.04672 km are 5 mi.
#[test]
fn a_unit_from_a_text_for_the_types() -> Result<(), SymplexError> {
    let run = Column::<kind::Length>::with_header("run [km]", vec![8.04672, 16.09344])?;
    let chosen: Unit<kind::Length> = "mi".parse()?;
    assert_eq!(run.in_unit(chosen), [5.0, 10.0]);
    assert_eq!(
        Column::from_quantities("run", chosen, run.iter()).header(),
        "run [mi]"
    );
    assert_eq!((8.04672 * KILOMETER).show(chosen, 3)?, "5 mi");
    // The target says what a degree is, as it does for a quantity.
    assert_eq!(
        (20.0 * "°C".parse::<Unit<kind::Temperature>>()?).to_string(),
        "293.15 K"
    );
    let step: Unit<kind::TemperatureDifference> = "°C".parse()?;
    assert_eq!((20.0 * step).to_string(), "20 K");
    let e = "kg".parse::<Unit<kind::Length>>().unwrap_err().to_string();
    assert!(
        e.ends_with("`kg` is a unit of a Mass (kg), expected a unit of a Length (m)"),
        "{e}"
    );
    let any: AnyUnit = "ft".parse()?;
    assert_eq!(Unit::<kind::Length>::try_from(&any)?.to_string(), "ft");
    Ok(())
}

/// Where a unit is wanted a text will do, and so will a unit of either layer.
#[test]
fn a_text_where_a_unit_is_wanted() -> Result<(), SymplexError> {
    let speed: AnyQuantity = "25 m/s".parse()?;
    let name = String::from("km/h");
    assert_eq!(speed.in_unit("km/h")?, 90.0);
    assert_eq!(speed.in_unit(&name)?, 90.0);
    assert_eq!(speed.in_unit(KILOMETER / HOUR)?, 90.0);
    let kmh = AnyUnit::parse(&name)?;
    assert_eq!((speed.in_unit(&kmh)?, speed.in_unit(kmh)?), (90.0, 90.0));
    let shown = ["km/h", "kn"].iter().map(|unit| speed.show(unit, 3));
    assert_eq!(
        shown.collect::<Result<Vec<_>, _>>()?,
        ["90 km/h", "48.6 kn"]
    );
    let ctx = Context::new();
    let g = AnyQuantity::parse_in(&ctx, "9.81 m/s^2")?;
    assert_eq!(g.in_unit("cm/s^2")?, ctx.int(981));
    assert_eq!(g.show("ft/s^2", 5)?, "32.185 ft/s²");
    // The error of the reader comes through, with its kind.
    let e = speed.in_unit("km/hh").unwrap_err();
    assert_eq!(e.kind(), symplex::errors::ErrorKind::Syntax, "{e}");
    Ok(())
}

/// `dimension_of` a formula, and the units it can be shown in.
#[test]
fn a_menu_for_the_result_of_a_formula() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; m: Mass, a: Acceleration);
    let force = m.si() * a.si();
    let menu = UnitNames::standard();
    let units: Vec<AnyUnit> = menu.of_dimension(dimension_of(&force)?).collect();
    let value = AnyQuantity::from_si(9.80665, dimension_of(&force)?);
    let shown: Vec<String> = units
        .iter()
        .map(|u| value.show(u, 6))
        .collect::<Result<_, _>>()?;
    assert!(shown.contains(&"9.80665 N".to_owned()), "{shown:?}");
    assert!(shown.contains(&"2.20462 lbf".to_owned()), "{shown:?}");
    Ok(())
}

/// A list of any kind goes into a file and comes back; energies in three units
/// add: 3000 + 1046 + 3600 = 7646 J.
#[test]
fn a_saved_list_is_added() -> Anything<()> {
    #[derive(Serialize, Deserialize)]
    struct Bill {
        items: Vec<AnyQuantity>,
        shown_in: AnyUnit,
    }
    let items = vec![
        (3.0 * KILOJOULE).into(),
        "250 cal_th".parse()?,
        "0.001 kWh".parse()?,
    ];
    let shown_in = AnyUnit::parse("kJ")?;
    let text = serde_json::to_string(&Bill { items, shown_in })?;
    let bill: Bill = serde_json::from_str(&text)?;
    let zero = AnyQuantity::from(0.0 * JOULE);
    let sum = bill.items.iter().try_fold(zero, |sum, q| sum.try_add(q))?;
    assert_eq!(sum.show(&bill.shown_in, 6)?, "7.646 kJ");
    Ok(())
}

/// Exponents and groups for symbols whose units are texts: the drag of a ball
/// is ρ·v²·d² times a function of Reynolds' number.
#[test]
fn groups_of_symbols_with_units_from_text() -> Result<(), SymplexError> {
    let ctx = Context::new();
    for (name, unit) in [
        ("F", "N"),
        ("rho", "kg/m^3"),
        ("v", "m/s"),
        ("d", "m"),
        ("mu", "Pa·s"),
    ] {
        ctx.declare_dimension(name, AnyUnit::parse(unit)?.dimension())?;
    }
    let of = |name: &str| ctx.symbol(name);
    let (a, b, c) = (of("a"), of("b"), of("c"));
    let drag = of("rho").pow(&a) * of("v").pow(&b) * of("d").pow(&c);
    match find_exponents(&of("F"), &drag, &[&a, &b, &c])? {
        Exponents::Unique(found) => assert_eq!(found, [ctx.int(1), ctx.int(2), ctx.int(2)]),
        other => panic!("{other:?}"),
    }
    let groups = dimensionless_groups(&[&of("rho"), &of("v"), &of("d"), &of("mu")])?;
    assert_eq!(groups.len(), 1);
    assert_eq!(dimension_of(&groups[0])?, Ratio::dimension());
    Ok(())
}
