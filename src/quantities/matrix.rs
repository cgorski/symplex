//! Matrices with a dimension for each row and each column.

use std::fmt;

use super::any::{AnyQuantity, Label};
use super::fast::reason;
use super::kinds::QuantityKind;
use super::quantity::Quantity;
use super::tuple::{Quantities, formulas, in_one_context, names};
use super::vector::StandsFor;
use crate::api::expr::Ex;
use crate::base::dimension::DimValue;
use crate::base::errors::SymplexError;
use crate::domains::matrix::{self, Matrix};

/// A matrix of exact quantities, with a dimension for each row and each column:
/// a stiffness matrix with N/m, N and N·m in it, the Jacobian of a robot, the
/// matrix of a system of linear equations.
///
/// The entry in row `i` and column `j` is measured in `rows[i] / columns[j]`.
/// That is what a matrix needs to have products: a vector goes in whose
/// components are measured in the units of the columns, and one comes out in
/// the units of the rows.  Four numbers with any four units are a table and no
/// matrix, and are refused.  It is checked when the program runs, and an error
/// names the entry.  Rows and columns are counted from 0.
///
/// ```
/// use symplex::prelude::*;
/// use symplex::quantities::{unit::*, *};
///
/// // The end of a beam: a force and a moment for a deflection and an angle.
/// quantity!(Rigidity(RigidityKind) = Force * Length^2);
/// let ctx = Context::new();
/// quantities!(ctx; EI: Rigidity [Positive], L: Length [Positive], F: Force);
/// let stiffness = QuantityMatrix::new(vec![
///     vec![(12 * &EI / L.pow::<3>()).into(), (-6 * &EI / L.pow::<2>()).into()],
///     vec![(-6 * &EI / L.pow::<2>()).into(), (4 * &EI / &L).into()],
/// ])?;
///
/// // How far does it bend under a force at its end, without a moment?
/// let moment = Torque::zero(&ctx);
/// let bent = stiffness.solve(&[F.clone().into(), moment.into()])?;
/// let deflection: Length = bent[0].try_into_kind()?;
/// let expected = Length::of(&F * &L.pow::<3>() / (3 * &EI));
/// assert!(deflection.equals(&expected).is_true());
/// assert_eq!(bent[1].dimension(), Angle::dimension());
/// # Ok::<(), SymplexError>(())
/// ```
///
/// An entry with another unit than its row and its column give it:
///
/// ```
/// use symplex::prelude::*;
/// use symplex::quantities::*;
///
/// let ctx = Context::new();
/// quantities!(ctx; k: Stiffness, F: Force, v: Velocity);
/// let e = QuantityMatrix::new(vec![
///     vec![k.into(), F.clone().into()],
///     vec![F.into(), v.into()],
/// ]).unwrap_err();
/// assert!(e.to_string().ends_with(
///     "entry (1, 1) is a Velocity (m/s), but the entries (0, 0), (0, 1) and (1, 0) \
///      make it a quantity in kg·m²/s²"
/// ));
/// # Ok::<(), SymplexError>(())
/// ```
///
/// A zero has a dimension too, `Force::zero(&ctx)`.  The operations are those of
/// [`Matrix`], and there are no operators, because each of them can fail.
#[derive(Clone)]
pub struct QuantityMatrix {
    si: Matrix,
    /// As many as `si` has rows and columns.  Each quotient of a row and a
    /// column exists, and so does the reciprocal of each.
    rows: Vec<DimValue>,
    columns: Vec<DimValue>,
    /// What is known of each entry besides its dimension.
    labels: Vec<Vec<Label>>,
}

const TOO_HIGH: &str = "a power in the dimension of a result is beyond ±63";

fn refused(operation: &'static str, why: impl Into<String>) -> SymplexError {
    SymplexError::invalid_argument(operation, why)
}

fn times(a: DimValue, b: DimValue, operation: &'static str) -> Result<DimValue, SymplexError> {
    a.checked_mul(b).ok_or_else(|| refused(operation, TOO_HIGH))
}

fn over(a: DimValue, b: DimValue, operation: &'static str) -> Result<DimValue, SymplexError> {
    a.checked_div(b).ok_or_else(|| refused(operation, TOO_HIGH))
}

/// `a Force (N)` or `a quantity in kg/s`, of a dimension alone.
fn describe(dim: DimValue) -> String {
    Label::Bare.describe(dim)
}

impl QuantityMatrix {
    /// A matrix from its entries, row by row.
    ///
    /// Any quantity becomes an entry with `into()`; the zeros have a dimension
    /// as well.
    ///
    /// # Errors
    ///
    /// [`SymplexError::InvalidArgument`]
    /// - if the entries have no common units of rows and columns; the message
    ///   names the first entry that does not fit those of the first row and the
    ///   first column,
    /// - for a place on a scale, such as a [`Temperature`](super::Temperature),
    ///   which enters no product,
    /// - for no entries, or rows of different lengths, and for entries from two
    ///   contexts.
    pub fn new(entries: Vec<Vec<AnyQuantity<Ex>>>) -> Result<Self, SymplexError> {
        const OP: &str = "QuantityMatrix::new";
        in_one_context(entries.iter().flatten().map(AnyQuantity::si), OP)?;
        let numbers = |row: &Vec<AnyQuantity<Ex>>| row.iter().map(|q| q.si().clone()).collect();
        let si = Matrix::new(entries.iter().map(numbers).collect())
            .map_err(|e| refused(OP, reason(e)))?;
        for (i, row) in entries.iter().enumerate() {
            for (j, q) in row.iter().enumerate() {
                q.factor_of(OP)
                    .map_err(|e| refused(OP, format!("entry ({i}, {j}): {}", reason(e))))?;
            }
        }
        // The first column has no unit of its own: the rows have it.
        let rows: Vec<DimValue> = entries
            .iter()
            .filter_map(|row| row.first().map(AnyQuantity::dimension))
            .collect();
        let first = rows.first().copied().unwrap_or_default();
        let columns = entries
            .iter()
            .take(1)
            .flatten()
            .map(|q| over(first, q.dimension(), OP))
            .collect::<Result<Vec<_>, _>>()?;
        for ((i, row), &r) in entries.iter().enumerate().zip(&rows) {
            for ((j, q), &c) in row.iter().enumerate().zip(&columns) {
                let wanted = over(r, c, OP)?;
                if q.dimension() != wanted {
                    return Err(refused(
                        OP,
                        format!(
                            "entry ({i}, {j}) is {}, but the entries (0, 0), (0, {j}) and \
                             ({i}, 0) make it {}",
                            q.label.describe(q.dim),
                            describe(wanted),
                        ),
                    ));
                }
            }
        }
        let labels = entries
            .iter()
            .map(|row| row.iter().map(|q| q.label).collect())
            .collect();
        Self::made(si, rows, columns, labels, OP)
    }

    /// The one place where a matrix is put together.
    fn made(
        si: Matrix,
        rows: Vec<DimValue>,
        columns: Vec<DimValue>,
        labels: Vec<Vec<Label>>,
        operation: &'static str,
    ) -> Result<Self, SymplexError> {
        debug_assert_eq!(si.shape(), (rows.len(), columns.len()));
        for &d in rows.iter().chain(&columns) {
            over(DimValue::default(), d, operation)?;
        }
        for &r in &rows {
            for &c in &columns {
                over(r, c, operation)?;
            }
        }
        Ok(QuantityMatrix {
            si,
            rows,
            columns,
            labels,
        })
    }

    /// A matrix that was computed: its entries have no names, as products of
    /// quantities have none.
    fn unnamed(
        si: Matrix,
        rows: Vec<DimValue>,
        columns: Vec<DimValue>,
        operation: &'static str,
    ) -> Result<Self, SymplexError> {
        let labels = vec![vec![Label::Bare; columns.len()]; rows.len()];
        Self::made(si, rows, columns, labels, operation)
    }

    /// The matrix of the derivatives of formulas with respect to symbols: a row
    /// for each formula, a column for each symbol.  Both are one reference or a
    /// tuple of up to eight, and a [`Vector3`](super::Vector3) stands for three.
    ///
    /// ```
    /// use symplex::prelude::*;
    /// use symplex::quantities::{unit::*, *};
    ///
    /// // An arm that turns by q and slides out to the length s.
    /// let ctx = Context::new();
    /// quantities!(ctx; q: Angle, s: Length, F: Force);
    /// let tip = Vector3::new(Length::of(&s * &q.cos()), Length::of(&s * &q.sin()), Length::zero(&ctx));
    /// let jacobian = QuantityMatrix::jacobian(&tip, (&q, &s))?;
    /// assert_eq!(jacobian.get::<kind::Length>(1, 0)?.to_string(), "s*cos(q) [m]");
    /// assert_eq!(jacobian.get::<kind::Ratio>(1, 1)?.to_string(), "sin(q)");
    ///
    /// // What the motors have to hold: a torque and a force.
    /// let none = Force::zero(&ctx);
    /// let load = [none.clone().into(), F.into(), none.into()];
    /// let motors = jacobian.transpose().try_apply(&load)?;
    /// assert_eq!(motors[0].try_into_kind::<kind::Torque>()?.to_string(), "F*s*cos(q) [N·m]");
    /// assert_eq!(motors[1].try_into_kind::<kind::Force>()?.to_string(), "F*sin(q) [N]");
    /// # Ok::<(), SymplexError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`SymplexError::InvalidArgument`] if one of the variables is no symbol or
    /// is given twice, or if the quantities belong to different contexts.
    pub fn jacobian(of: impl Quantities, by: impl Quantities) -> Result<Self, SymplexError> {
        fn dimensions<T: Quantities>(_: &T) -> Vec<DimValue> {
            let mut all = Vec::new();
            T::dimensions(&mut all);
            all
        }
        const OP: &str = "QuantityMatrix::jacobian";
        let (f, x) = (formulas(&of), formulas(&by));
        in_one_context(f.iter().chain(&x).copied(), OP)?;
        names(&by, OP)?;
        let si = matrix::jacobian(&f, &x)?;
        Self::unnamed(si, dimensions(&of), dimensions(&by), OP)
    }

    /// The numbers in coherent SI units.
    ///
    /// The way to what is not here, such as [`Matrix::to_latex`]; what comes
    /// back from there has no units.
    pub fn si(&self) -> &Matrix {
        &self.si
    }

    /// The dimension of each row.  With those of the [`columns`](Self::columns)
    /// they are fixed up to a common factor: only `rows[i] / columns[j]`, the
    /// dimension of an entry, has a meaning of its own.
    pub fn rows(&self) -> &[DimValue] {
        &self.rows
    }

    /// The dimension of each column; an entry is measured in
    /// `rows[i] / columns[j]`.
    pub fn columns(&self) -> &[DimValue] {
        &self.columns
    }

    /// The entry in a row and a column, counted from 0, of whatever kind it is.
    /// `None` outside of the matrix.
    pub fn entry(&self, row: usize, column: usize) -> Option<AnyQuantity<Ex>> {
        Some(AnyQuantity {
            value: self.si.try_get(row, column)?.clone(),
            dim: self
                .rows
                .get(row)?
                .checked_div(*self.columns.get(column)?)?,
            label: *self.labels.get(row)?.get(column)?,
        })
    }

    /// The entry in a row and a column, counted from 0, as a quantity of a kind.
    ///
    /// ```
    /// use symplex::prelude::*;
    /// use symplex::quantities::*;
    ///
    /// let ctx = Context::new();
    /// quantities!(ctx; m: Mass, k: Stiffness);
    /// let row = QuantityMatrix::new(vec![vec![k.into(), m.into()]])?;
    /// let stiffness: Stiffness = row.get(0, 0)?;
    /// let e = row.get::<kind::Force>(0, 1).unwrap_err();
    /// assert!(e.to_string().ends_with("entry (0, 1) is a Mass (kg), expected a Force (N)"));
    /// # Ok::<(), SymplexError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`SymplexError::InvalidArgument`] if the entry is of another kind, or
    /// outside of the matrix.
    pub fn get<K: QuantityKind>(
        &self,
        row: usize,
        column: usize,
    ) -> Result<Quantity<K>, SymplexError> {
        const OP: &str = "QuantityMatrix::get";
        let name = || format!("entry ({row}, {column})");
        self.entry(row, column)
            .ok_or_else(|| {
                let (rows, columns) = self.si.shape();
                refused(
                    OP,
                    format!("there is no {} in a {rows}×{columns} matrix", name()),
                )
            })?
            .named_or(|| (name(), String::new()), OP)
    }

    /// Puts a value, or another formula, in the place of a symbol, or a vector
    /// in the place of a vector, as [`Vector3::subs`](super::Vector3::subs).
    #[must_use = "returns a new matrix; does not modify in place"]
    pub fn subs<T, B: StandsFor<T>>(&self, var: &T, by: &B) -> Self {
        self.rewrite(|e| by.put_into(e, var))
    }

    /// **Taken on trust**: another form of each entry, made by `f`, which must
    /// keep the value, as [`Quantity::rewrite`]: `m.rewrite(|e| e.simplify())`.
    #[must_use = "returns a new matrix; does not modify in place"]
    pub fn rewrite(&self, f: impl FnMut(&Ex) -> Ex) -> Self {
        QuantityMatrix {
            si: self.si.map(f),
            ..self.clone()
        }
    }

    /// The matrix with rows and columns exchanged.
    #[must_use = "returns a new matrix; does not modify in place"]
    pub fn transpose(&self) -> Self {
        // An entry stays what it is: r/c = (1/c)/(1/r).
        let reciprocal = |dims: &[DimValue]| {
            dims.iter()
                .map(|d| DimValue(d.0.map(i8::saturating_neg)))
                .collect()
        };
        let labels = (0..self.columns.len())
            .map(|j| {
                self.labels
                    .iter()
                    .filter_map(|row| row.get(j).copied())
                    .collect()
            })
            .collect();
        QuantityMatrix {
            si: self.si.transpose(),
            rows: reciprocal(&self.columns),
            columns: reciprocal(&self.rows),
            labels,
        }
    }

    /// The sum, entry by entry, by the rules of [`AnyQuantity::try_add`].
    ///
    /// # Errors
    ///
    /// [`SymplexError::InvalidArgument`] for matrices of different shapes, for
    /// two entries that cannot be added, and for matrices from two contexts.
    pub fn try_add(&self, other: &Self) -> Result<Self, SymplexError> {
        self.entry_by_entry(other, AnyQuantity::try_add, "QuantityMatrix::try_add")
    }

    /// The difference, entry by entry, by the rules of [`AnyQuantity::try_sub`].
    ///
    /// # Errors
    ///
    /// Those of [`try_add`](Self::try_add).
    pub fn try_sub(&self, other: &Self) -> Result<Self, SymplexError> {
        self.entry_by_entry(other, AnyQuantity::try_sub, "QuantityMatrix::try_sub")
    }

    fn entry_by_entry(
        &self,
        other: &Self,
        combine: impl Fn(&AnyQuantity<Ex>, &AnyQuantity<Ex>) -> Result<AnyQuantity<Ex>, SymplexError>,
        operation: &'static str,
    ) -> Result<Self, SymplexError> {
        let ((rows, columns), theirs) = (self.si.shape(), other.si.shape());
        if (rows, columns) != theirs {
            return Err(refused(
                operation,
                format!(
                    "a {rows}×{columns} and a {}×{} matrix have different shapes",
                    theirs.0, theirs.1
                ),
            ));
        }
        let (mut values, mut labels) = (Vec::new(), Vec::new());
        for i in 0..rows {
            let (mut value_row, mut label_row) = (Vec::new(), Vec::new());
            for j in 0..columns {
                let (Some(a), Some(b)) = (self.entry(i, j), other.entry(i, j)) else {
                    continue; // both have the shape
                };
                let q = combine(&a, &b).map_err(|e| {
                    refused(operation, format!("entries ({i}, {j}): {}", reason(e)))
                })?;
                value_row.push(q.value);
                label_row.push(q.label);
            }
            values.push(value_row);
            labels.push(label_row);
        }
        let si = Matrix::new(values)?;
        Self::made(
            si,
            self.rows.clone(),
            self.columns.clone(),
            labels,
            operation,
        )
    }

    /// The product `self · other`.
    ///
    /// Each entry is a sum of products, and these must have one dimension: the
    /// rows of `other` are measured in the units of the columns of `self`, or
    /// all in the same multiple of them.
    ///
    /// # Errors
    ///
    /// [`SymplexError::InvalidArgument`] if the units do not fit, if `self` has
    /// not as many columns as `other` has rows, for matrices from two contexts,
    /// and for a power beyond ±63 in a dimension; and the errors of
    /// [`Matrix::matmul`].
    pub fn try_mul(&self, other: &Self) -> Result<Self, SymplexError> {
        const OP: &str = "QuantityMatrix::try_mul";
        in_one_context(self.si.iter().chain(other.si.iter()), OP)?;
        // The shapes first: a missing row has no dimension.
        let si = self.si.matmul(&other.si)?;
        let factor = common_factor(&other.rows, &self.columns, OP, |k, factor| {
            // Entry (0, 0) of the product: its first term, and term `k`.
            let to = |d: DimValue| {
                let (r, c) = (self.rows.first()?, other.columns.first()?);
                Some(describe(r.checked_mul(d)?.checked_div(*c)?))
            };
            let (first, other) = (to(factor.0), to(factor.1));
            format!(
                "row {k} of the second matrix does not fit column {k} of the first: entry (0, 0) \
                 would be the sum of {} and {}",
                first.as_deref().unwrap_or("one quantity"),
                other.as_deref().unwrap_or("another"),
            )
        })?;
        let rows = self
            .rows
            .iter()
            .map(|&r| times(r, factor, OP))
            .collect::<Result<_, _>>()?;
        Self::unnamed(si, rows, other.columns.clone(), OP)
    }

    /// The matrix times a column of quantities: forces from displacements,
    /// velocities from the speeds of the joints.
    ///
    /// ```
    /// use symplex::prelude::*;
    /// use symplex::quantities::{unit::*, *};
    ///
    /// // The angular momentum of a turning body, from its inertia tensor.
    /// let ctx = Context::new();
    /// let i = |n: i64| AnyQuantity::from(ctx.int(n) * (KILOGRAM * SQUARE_METER));
    /// let inertia = QuantityMatrix::new(vec![
    ///     vec![i(3), i(-1), i(0)],
    ///     vec![i(-1), i(3), i(0)],
    ///     vec![i(0), i(0), i(5)],
    /// ])?;
    /// let w = Vector3::from([2, 0, 1].map(|n| ctx.int(n) * (RADIAN / SECOND)));
    /// let l: Vector3<AngularMomentum> = inertia.try_apply(&w.entries())?.try_into()?;
    /// assert_eq!(l.to_string(), "(6, -2, 5) [J·s]");
    /// # Ok::<(), SymplexError>(())
    /// ```
    ///
    /// Quantities of several kinds are given one by one, `&[f.into(), m.into()]`.
    ///
    /// # Errors
    ///
    /// [`SymplexError::InvalidArgument`] if the units do not fit those of the
    /// columns, if there are not as many quantities as columns, for a place on a
    /// scale, and for quantities from two contexts.
    pub fn try_apply(
        &self,
        column: &[AnyQuantity<Ex>],
    ) -> Result<Vec<AnyQuantity<Ex>>, SymplexError> {
        const OP: &str = "QuantityMatrix::try_apply";
        let (x, factor) = self.column(column, &self.columns, "column", OP)?;
        with_dimensions(&self.si.matmul(&x)?, &self.rows, factor, OP)
    }

    /// The solution `x` of `self · x = right`: displacements from forces, the
    /// currents of a circuit.
    ///
    /// # Errors
    ///
    /// Those of [`try_apply`](Self::try_apply), for the units of the rows, and
    /// those of [`Matrix::solve`]: the matrix is not square, or there is not
    /// exactly one solution.
    pub fn solve(&self, right: &[AnyQuantity<Ex>]) -> Result<Vec<AnyQuantity<Ex>>, SymplexError> {
        const OP: &str = "QuantityMatrix::solve";
        let (b, factor) = self.column(right, &self.rows, "row", OP)?;
        with_dimensions(&self.si.solve(&b)?, &self.columns, factor, OP)
    }

    /// Quantities as a column, and what their dimensions have in common beside
    /// those of `side`.
    fn column(
        &self,
        given: &[AnyQuantity<Ex>],
        side: &[DimValue],
        side_name: &str,
        operation: &'static str,
    ) -> Result<(Matrix, DimValue), SymplexError> {
        if given.len() != side.len() {
            return Err(refused(
                operation,
                format!(
                    "{} quantities for a matrix with {} {side_name}s",
                    given.len(),
                    side.len()
                ),
            ));
        }
        let values = given.iter().map(AnyQuantity::si);
        in_one_context(self.si.iter().chain(values.clone()), operation)?;
        for (i, q) in given.iter().enumerate() {
            q.factor_of(operation)
                .map_err(|e| refused(operation, format!("quantity {i}: {}", reason(e))))?;
        }
        let dims: Vec<DimValue> = given.iter().map(AnyQuantity::dimension).collect();
        let factor = common_factor(&dims, side, operation, |k, (first, _)| {
            let named = |k: usize| given.get(k).map(|q| q.label.describe(q.dim));
            // What stands beside the unit of the side is that of quantity 0.
            let wanted = side.get(k).and_then(|s| s.checked_mul(first));
            format!(
                "quantity {k} is {}; beside quantity 0, {}, {side_name} {k} of the matrix asks \
                 for {}",
                named(k).unwrap_or_default(),
                named(0).unwrap_or_default(),
                wanted.map_or("another".into(), describe),
            )
        })?;
        Ok((Matrix::col_vector(values.cloned().collect())?, factor))
    }

    /// The inverse; its rows are measured in the units of the columns.
    ///
    /// # Errors
    ///
    /// Those of [`Matrix::inv`]: the matrix is not square, or singular.
    pub fn inv(&self) -> Result<Self, SymplexError> {
        Self::unnamed(
            self.si.inv()?,
            self.columns.clone(),
            self.rows.clone(),
            "QuantityMatrix::inv",
        )
    }

    /// The determinant, with the dimension of the product along the diagonal.
    ///
    /// ```
    /// use symplex::prelude::*;
    /// use symplex::quantities::*;
    ///
    /// let ctx = Context::new();
    /// quantities!(ctx; R1: Resistance, R2: Resistance);
    /// let two_meshes = QuantityMatrix::new(vec![
    ///     vec![(&R1 + &R2).into(), (-&R2).into()],
    ///     vec![(-&R2).into(), R2.clone().into()],
    /// ])?;
    /// let det = two_meshes.det()?;
    /// assert_eq!(det.si().expand(), *(&R1 * &R2).si());
    /// assert_eq!(Some(det.dimension()), Resistance::dimension().checked_pow(2));
    /// # Ok::<(), SymplexError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Those of [`Matrix::det`]: the matrix is not square.
    /// [`SymplexError::InvalidArgument`] for a power beyond ±63 in the
    /// dimension.
    pub fn det(&self) -> Result<AnyQuantity<Ex>, SymplexError> {
        const OP: &str = "QuantityMatrix::det";
        let value = self.si.det()?;
        let mut dim = DimValue::default();
        for (&r, &c) in self.rows.iter().zip(&self.columns) {
            dim = times(dim, over(r, c, OP)?, OP)?;
        }
        Ok(AnyQuantity::from_si(value, dim))
    }

    /// The eigenvalues, each once, as [`Matrix::eigenvals`]: the principal
    /// moments of an inertia tensor, the rates of a linear system.
    ///
    /// ```
    /// use symplex::prelude::*;
    /// use symplex::quantities::{unit::*, *};
    ///
    /// // x' = v, v' = -(k/m)·x: the rates of an oscillation.
    /// let ctx = Context::new();
    /// let w2 = 9 / (ctx.int(1) * SECOND).pow::<2>();
    /// let system = QuantityMatrix::new(vec![
    ///     vec![Frequency::zero(&ctx).into(), Ratio::from_si(ctx.int(1)).into()],
    ///     vec![(-w2).into(), Frequency::zero(&ctx).into()],
    /// ])?;
    /// let rates = system.eigenvals()?;
    /// assert_eq!(rates.len(), 2); // ±3i 1/s
    /// assert_eq!(rates[0].dimension(), Frequency::dimension());
    /// # Ok::<(), SymplexError>(())
    /// ```
    ///
    /// Not every square matrix has eigenvalues: `A·v = λ·v` needs the units of
    /// the rows to be those of the columns, times that of λ.  A stiffness matrix
    /// for displacements and angles has none, and numbers computed from it would
    /// change with the unit of length.
    ///
    /// # Errors
    ///
    /// [`SymplexError::InvalidArgument`] if the matrix is not square, or if the
    /// entries of the diagonal have different dimensions; and the errors of
    /// [`Matrix::eigenvals`].
    pub fn eigenvals(&self) -> Result<Vec<AnyQuantity<Ex>>, SymplexError> {
        const OP: &str = "QuantityMatrix::eigenvals";
        // Before the dimensions: a matrix that is not square has no diagonal.
        let (rows, columns) = self.si.shape();
        if rows != columns {
            return Err(refused(
                OP,
                format!("a {rows}×{columns} matrix is not square"),
            ));
        }
        let of = common_factor(&self.rows, &self.columns, OP, |i, (first, other)| {
            format!(
                "entry (0, 0) is {}, and entry ({i}, {i}) is {}: a matrix has eigenvalues if its \
                 diagonal has one dimension, which is theirs",
                describe(first),
                describe(other),
            )
        })?;
        let values = self.si.eigenvals()?;
        Ok(values
            .into_iter()
            .map(|value| AnyQuantity::from_si(value, of))
            .collect())
    }
}

/// What `these[k] / those[k]` is, if it is the same for all `k`.  If not,
/// `complain` gets the first `k` where it differs, the quotient for 0 and that
/// for `k`.
fn common_factor(
    these: &[DimValue],
    those: &[DimValue],
    operation: &'static str,
    complain: impl FnOnce(usize, (DimValue, DimValue)) -> String,
) -> Result<DimValue, SymplexError> {
    let mut first = None;
    for (k, (&a, &b)) in these.iter().zip(those).enumerate() {
        let quotient = over(a, b, operation)?;
        match first {
            None => first = Some(quotient),
            Some(first) if first == quotient => {}
            Some(first) => return Err(refused(operation, complain(k, (first, quotient)))),
        }
    }
    Ok(first.unwrap_or_default())
}

/// The entries of a column, measured in `units[i] * factor`.
fn with_dimensions(
    column: &Matrix,
    units: &[DimValue],
    factor: DimValue,
    operation: &'static str,
) -> Result<Vec<AnyQuantity<Ex>>, SymplexError> {
    column
        .iter()
        .zip(units)
        .map(|(value, &unit)| {
            let dim = times(unit, factor, operation)?;
            Ok(AnyQuantity::from_si(value.clone(), dim))
        })
        .collect()
}

/// A row on each line, and each entry as an [`AnyQuantity`]: the formula, and
/// its unit apart from it.
///
/// ```
/// use symplex::prelude::*;
/// use symplex::quantities::*;
///
/// let ctx = Context::new();
/// quantities!(ctx; k: Stiffness, F: Force, E: Energy);
/// let m = QuantityMatrix::new(vec![
///     vec![k.into(), (-&F).into()],
///     vec![(-&F).into(), E.into()],
/// ])?;
/// assert_eq!(m.to_string(), "[\n  [k [N/m], -F [N]],\n  [ -F [N],  E [J]]\n]");
/// # Ok::<(), SymplexError>(())
/// ```
impl fmt::Display for QuantityMatrix {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = |i, j| match self.entry(i, j) {
            Some(q) if f.alternate() => format!("{q:#}"),
            Some(q) => q.to_string(),
            None => String::new(), // not inside of the shape
        };
        let (rows, columns) = self.si.shape();
        let widths: Vec<usize> = (0..columns)
            .map(|j| {
                let widths = (0..rows).map(|i| text(i, j).chars().count());
                widths.max().unwrap_or(0)
            })
            .collect();
        let mut out = String::from("[\n");
        for i in 0..rows {
            let cells: Vec<String> = widths
                .iter()
                .enumerate()
                .map(|(j, &width)| format!("{:>width$}", text(i, j)))
                .collect();
            let comma = if i + 1 < rows { "," } else { "" };
            out.push_str(&format!("  [{}]{comma}\n", cells.join(", ")));
        }
        out.push(']');
        f.write_str(&out)
    }
}

/// As `{}`.
impl fmt::Debug for QuantityMatrix {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}
