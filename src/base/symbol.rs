use rustc_hash::FxHashMap;

use crate::base::assumptions::Assumption;
use crate::base::dimension::DimValue;
use crate::base::node::SymbolId;

/// One declaration of a symbol: its facts, as `Context::symbol_with` takes
/// them, and its physical dimension.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Declaration {
    pub(crate) name: String,
    pub(crate) facts: Vec<Assumption>,
    pub(crate) dimension: Option<DimValue>,
}

/// A base quantity of the SI: its key in a JSON document, its name in a
/// sentence and its unit.
pub(crate) struct BaseQuantity {
    pub(crate) key: &'static str,
    phrase: &'static str,
    unit: &'static str,
}

/// The base quantities in the order of the exponents of a [`DimValue`].
pub(crate) const BASE_QUANTITIES: [BaseQuantity; 7] = {
    const fn base(key: &'static str, phrase: &'static str, unit: &'static str) -> BaseQuantity {
        BaseQuantity { key, phrase, unit }
    }
    [
        base("length", "a length", "m"),
        base("mass", "a mass", "kg"),
        base("time", "a time", "s"),
        base("current", "an electric current", "A"),
        base("temperature", "a temperature", "K"),
        base("amount", "an amount of substance", "mol"),
        base("luminous_intensity", "a luminous intensity", "cd"),
    ]
};

/// A dimension in the words of an error message: `a time (s)`, `a pure
/// number`, `a quantity in kg·m·s^-2`, `a quantity in m^(1/2)`.
pub(crate) fn describe_dimension(dimension: DimValue) -> String {
    let powers: Vec<(&BaseQuantity, i8)> = BASE_QUANTITIES
        .iter()
        .zip(dimension.0)
        .filter(|&(_, halves)| halves != 0)
        .collect();
    match powers[..] {
        [] => return "a pure number".to_owned(),
        [(base, 2)] => return format!("{} ({})", base.phrase, base.unit),
        _ => {}
    }
    let mut factors: Vec<String> = powers
        .iter()
        .map(|&(base, halves)| match halves {
            2 => base.unit.to_owned(),
            h if h % 2 == 0 => format!("{}^{}", base.unit, h / 2),
            h => format!("{}^({h}/2)", base.unit),
        })
        .collect();
    // The SI writes the kilogram before the metre.
    if dimension.0[0] != 0 && dimension.0[1] != 0 {
        factors.swap(0, 1);
    }
    format!("a quantity in {}", factors.join("·"))
}

/// A table that interns symbol names and maps them to unique [`SymbolId`]s.
///
/// Each distinct name is stored exactly once. Subsequent calls to [`intern`](SymbolTable::intern)
/// with the same name return the previously assigned [`SymbolId`], guaranteeing
/// identity-based equality for symbols throughout the system.
pub struct SymbolTable {
    /// Symbol names indexed by [`SymbolId`].
    names: Vec<String>,
    /// Per-symbol mathematical assumptions, parallel to `names`.
    assumptions: Vec<crate::base::assumptions::Assumptions>,
    /// The physical dimension of the symbols declared with one.  A map, not
    /// a third parallel list: few symbols have a dimension, and neither
    /// interning a name nor reading the assumptions pays for them.
    dimensions: FxHashMap<SymbolId, DimValue>,
    /// Reverse lookup from name to [`SymbolId`] for deduplication.
    lookup: FxHashMap<String, SymbolId>,
    /// The library's own dummy symbols, by name: a second name space,
    /// which [`intern`](Self::intern) and [`get`](Self::get) do not read.
    /// See [`intern_reserved`](Self::intern_reserved).
    reserved: FxHashMap<String, SymbolId>,
}

impl Default for SymbolTable {
    fn default() -> Self {
        Self::new()
    }
}

impl SymbolTable {
    /// Creates an empty symbol table.
    pub fn new() -> Self {
        Self {
            names: Vec::new(),
            assumptions: Vec::new(),
            dimensions: FxHashMap::default(),
            lookup: FxHashMap::default(),
            reserved: FxHashMap::default(),
        }
    }

    /// Interns a symbol name, returning its [`SymbolId`].
    ///
    /// If `name` has already been interned, the existing [`SymbolId`] is returned.
    /// Otherwise a new [`SymbolId`] is allocated and associated with `name`.
    pub fn intern(&mut self, name: &str) -> SymbolId {
        if let Some(&id) = self.lookup.get(name) {
            return id;
        }

        let id = self.push_name(name);
        self.lookup.insert(name.to_owned(), id);
        id
    }

    /// A new entry named `name`, in neither name space yet.
    fn push_name(&mut self, name: &str) -> SymbolId {
        let id = SymbolId(
            u32::try_from(self.names.len())
                .expect("symbol table overflow: more than 4 billion symbols"),
        );
        self.names.push(name.to_owned());
        self.assumptions
            .push(crate::base::assumptions::Assumptions {
                known_true: crate::base::assumptions::Props::empty(),
                known_false: crate::base::assumptions::Props::empty(),
            });
        id
    }

    /// Returns the name associated with the given [`SymbolId`].
    ///
    /// # Panics
    ///
    /// Panics if `id` was not produced by this table.
    pub fn name(&self, id: SymbolId) -> &str {
        &self.names[id.0 as usize]
    }

    /// The [`SymbolId`] of `name` if it has been interned, without
    /// interning it.
    pub fn get(&self, name: &str) -> Option<SymbolId> {
        self.lookup.get(name).copied()
    }

    /// Interns `name` in the name space of the library's own dummy symbols
    /// (the variable of a substitution inside the limit engine, a symbol
    /// declared positive for one computation).  No name given to
    /// [`intern`](Self::intern) or [`get`](Self::get) — the entry points of
    /// `Context::symbol`, of the parser and of the JSON reader — ever
    /// returns such a symbol, so declaring an assumption on it cannot touch
    /// a symbol of the user's, and a user's symbol cannot be captured by
    /// it.  The symbol prints as `name`.
    ///
    /// Two symbols with one name have one sort key, so the caller chooses a
    /// name that [`get`](Self::get) does not know at that moment
    /// (`Arena::internal_symbol` does).
    pub(crate) fn intern_reserved(&mut self, name: &str) -> SymbolId {
        if let Some(&id) = self.reserved.get(name) {
            return id;
        }
        let id = self.push_name(name);
        self.reserved.insert(name.to_owned(), id);
        id
    }

    /// The symbol of the library's own name space named `name`, if there is
    /// one ([`intern_reserved`](Self::intern_reserved)), without making it.
    pub(crate) fn get_reserved(&self, name: &str) -> Option<SymbolId> {
        self.reserved.get(name).copied()
    }

    /// Is `id` a symbol of the library's own name space
    /// ([`intern_reserved`](Self::intern_reserved))?
    pub(crate) fn is_reserved(&self, id: SymbolId) -> bool {
        self.names
            .get(id.0 as usize)
            .is_some_and(|name| self.reserved.get(name) == Some(&id))
    }

    /// Returns the number of interned symbols.
    pub fn len(&self) -> usize {
        self.names.len()
    }

    /// Set mathematical assumptions for a symbol.
    pub fn set_assumptions(&mut self, id: SymbolId, a: crate::base::assumptions::Assumptions) {
        self.assumptions[id.0 as usize] = a;
    }

    /// Get the stored assumptions for a symbol.
    pub fn get_assumptions(&self, id: SymbolId) -> crate::base::assumptions::Assumptions {
        self.assumptions[id.0 as usize]
    }

    /// The dimension the symbol was declared with, if it was.
    pub(crate) fn dimension(&self, id: SymbolId) -> Option<DimValue> {
        self.dimensions.get(&id).copied()
    }

    /// Give the symbol `dimension` unless it has one: a dimension is added,
    /// never changed.  Returns the dimension the symbol has afterwards, so
    /// the caller sees a conflict as another value than the one it passed.
    pub(crate) fn add_dimension(&mut self, id: SymbolId, dimension: DimValue) -> DimValue {
        *self.dimensions.entry(id).or_insert(dimension)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dimensions_in_words() {
        let words = |d: [i8; 7]| describe_dimension(DimValue(d));
        assert_eq!(words([0; 7]), "a pure number");
        assert_eq!(words([0, 0, 2, 0, 0, 0, 0]), "a time (s)");
        assert_eq!(words([0, 0, 0, 2, 0, 0, 0]), "an electric current (A)");
        assert_eq!(words([2, 2, -4, 0, 0, 0, 0]), "a quantity in kg·m·s^-2");
        assert_eq!(words([1, 0, 0, 0, 0, 0, 0]), "a quantity in m^(1/2)");
        assert_eq!(words([0, 0, -3, 0, 0, 0, 0]), "a quantity in s^(-3/2)");
        assert_eq!(words([4, 0, 0, 0, 0, 0, 0]), "a quantity in m^2");
    }

    /// The first dimension stays, and a name in one name space says nothing
    /// about the same name in the other.
    #[test]
    fn a_dimension_belongs_to_one_symbol() {
        let mut table = SymbolTable::new();
        let (length, time) = (
            DimValue([2, 0, 0, 0, 0, 0, 0]),
            DimValue([0, 0, 2, 0, 0, 0, 0]),
        );
        let x = table.intern("x");
        let dummy = table.intern_reserved("x");
        assert_eq!(table.add_dimension(x, length), length);
        assert_eq!(table.add_dimension(x, time), length);
        assert_eq!(table.dimension(x), Some(length));
        assert_eq!(table.dimension(dummy), None);
    }

    /// A symbol costs what it did before it could have a dimension: its name
    /// and its assumptions.
    #[test]
    fn a_symbol_without_a_dimension_takes_no_more_memory() {
        assert_eq!(size_of::<String>(), 24);
        assert_eq!(size_of::<crate::base::assumptions::Assumptions>(), 8);
        let mut table = SymbolTable::new();
        table.intern("x");
        assert_eq!(table.dimensions.capacity(), 0);
    }
}
