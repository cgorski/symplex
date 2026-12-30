//! A list together with the claim it makes: every item, or a part of them
//! ([`Found`], [`Missing`]).

use std::fmt;

use crate::base::errors::SymplexError;

/// A finite list of mathematical objects (roots, eigenvalues, poles,
/// factors) together with the claim it makes: every one of them, or some of
/// them.
///
/// There is no iteration, no `len`, no indexing and no conversion from a
/// `Vec` on purpose: each would silently read a part as the whole.  Take
/// [`all`](Self::all) (every item, or an error) or [`found`](Self::found) /
/// [`into_found`](Self::into_found) (a part is enough, and the call site
/// says so).
///
/// An empty complete list is a proof that there is no such object
/// ([`is_proved_empty`](Self::is_proved_empty)).
///
/// This type is new in 0.62 and no function of the library returns it yet.
///
/// ```
/// use symplex::{Found, Missing};
///
/// let every = Found::complete(vec![2, 3]);
/// assert_eq!(every.to_string(), "[2, 3]");
/// assert_eq!(every.all().unwrap(), [2, 3]);
///
/// let some = Found::partial(vec![1], Missing::Count(5));
/// assert_eq!(some.to_string(), "[1] (5 more exist and were not found)");
/// assert_eq!(some.found(), [1]);
/// assert!(some.all().is_err());
/// ```
#[must_use = "this list may be incomplete: take `.all()` (every item, or an error) or `.found()` (a part is enough)"]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Found<T> {
    items: Vec<T>,
    /// `None`: nothing is missing.  Never `Some(Missing::Count(0))`.
    missing: Option<Missing>,
}

/// What a [`Found`] list leaves out.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Missing {
    /// Exactly this many further items exist, counted as the list counts its
    /// items (with multiplicity where an item carries one).
    Count(usize),
    /// Further items may exist; whether any does is not known.
    Unknown,
    /// Infinitely many further items exist: the list holds representatives
    /// (the roots of a periodic equation on its principal branches).
    Infinite,
}

impl<T> Found<T> {
    /// Every item: nothing else exists.  An empty list is the claim that
    /// there is none.
    pub fn complete(items: Vec<T>) -> Self {
        Found {
            items,
            missing: None,
        }
    }

    /// Some items; `missing` says what else there is.
    ///
    /// `Missing::Count(0)` says that nothing else exists: the list is then
    /// [`complete`](Self::complete).
    ///
    /// ```
    /// use symplex::{Found, Missing};
    ///
    /// assert!(!Found::partial(vec![0], Missing::Unknown).is_complete());
    /// assert_eq!(Found::partial(vec![0], Missing::Count(0)), Found::complete(vec![0]));
    /// ```
    pub fn partial(items: Vec<T>, missing: Missing) -> Self {
        Found {
            items,
            missing: (missing != Missing::Count(0)).then_some(missing),
        }
    }

    /// Is this every item?
    #[must_use]
    pub fn is_complete(&self) -> bool {
        self.missing.is_none()
    }

    /// What is left out; `None` for a complete list.
    #[must_use]
    pub fn missing(&self) -> Option<Missing> {
        self.missing
    }

    /// Complete and empty: there is none.  An empty list that is not
    /// complete (nothing was found) answers `false`.
    #[must_use]
    pub fn is_proved_empty(&self) -> bool {
        self.is_complete() && self.items.is_empty()
    }

    /// Every item, or an error.
    ///
    /// # Errors
    ///
    /// For a partial list, an error that names the items found (the first
    /// few of a long list) and says what is missing.
    ///
    /// ```
    /// use symplex::{Found, Missing};
    ///
    /// assert_eq!(Found::complete(vec![2, 3]).all().unwrap(), [2, 3]);
    /// let e = Found::partial(vec![7], Missing::Unknown).all().unwrap_err();
    /// assert!(e.to_string().contains("[7] (others may exist)"));
    /// ```
    pub fn all(self) -> Result<Vec<T>, SymplexError>
    where
        T: fmt::Display,
    {
        if self.is_complete() {
            Ok(self.items)
        } else {
            Err(self.incomplete())
        }
    }

    /// The items found, whether or not they are all.
    #[must_use]
    pub fn found(&self) -> &[T] {
        &self.items
    }

    /// The items found, by value, whether or not they are all.
    #[must_use]
    pub fn into_found(self) -> Vec<T> {
        self.items
    }

    /// The same claim about `f(item)` for each item.
    ///
    /// ```
    /// use symplex::{Found, Missing};
    ///
    /// let twice = Found::partial(vec![1, 2], Missing::Infinite).map(|r| 2 * r);
    /// assert_eq!(twice, Found::partial(vec![2, 4], Missing::Infinite));
    /// ```
    pub fn map<U>(self, f: impl FnMut(T) -> U) -> Found<U> {
        Found {
            items: self.items.into_iter().map(f).collect(),
            missing: self.missing,
        }
    }

    /// The error of [`all`](Self::all) for a partial list.
    ///
    /// The one place that chooses its kind: `ComputationFailed` until the
    /// error type has a kind of its own for an incomplete list
    /// (`Incomplete`).
    fn incomplete(&self) -> SymplexError
    where
        T: fmt::Display,
    {
        /// Items named in the message: enough to recognise the list, and the
        /// message of a list of thousands stays one line.
        const NAMED: usize = 8;
        let mut reason = String::from("the list is not complete: ");
        // Writing to a `String` does not fail.
        let _ = self.write_items(&mut reason, NAMED);
        SymplexError::computation_failed("Found::all", reason)
    }

    /// `[a, b, …]` with at most `limit` items, then what is missing.
    fn write_items(&self, out: &mut dyn fmt::Write, limit: usize) -> fmt::Result
    where
        T: fmt::Display,
    {
        out.write_char('[')?;
        for (i, item) in self.items.iter().take(limit).enumerate() {
            if i > 0 {
                out.write_str(", ")?;
            }
            write!(out, "{item}")?;
        }
        match self.items.len().checked_sub(limit) {
            None | Some(0) => out.write_char(']')?,
            Some(more) => write!(out, ", and {more} more]")?,
        }
        match self.missing {
            None => Ok(()),
            Some(Missing::Count(1)) => out.write_str(" (1 more exists and was not found)"),
            Some(Missing::Count(n)) => write!(out, " ({n} more exist and were not found)"),
            Some(Missing::Unknown) => out.write_str(" (others may exist)"),
            Some(Missing::Infinite) => out.write_str(" (and infinitely many more)"),
        }
    }
}

/// `[2, 3]`, `[1] (5 more exist and were not found)`, `[0] (others may
/// exist)`, `[1/2] (and infinitely many more)`.
impl<T: fmt::Display> fmt::Display for Found<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.write_items(f, usize::MAX)
    }
}
