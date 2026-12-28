//! Tests of session 19, block 19 (0.61.0), lane B1: the work budget and its meter (`Budget`, `CancelToken`, `Context::set_budget`).
//! Every test says what was wrong before and names its oracle.
//!
//! "Before" is the base of the block (the library code of 0.60.1), release build.
//!
//! Before, `Budget` had a deadline, a time limit and a pivot cap, read by the
//! exact linear programs and the certificate provers alone: there was no way to
//! bound any other call, or to stop one from another thread.  So "before" is
//! "not expressible" in every test here, and each doc comment names the oracle.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::time::Duration;

use symplex::errors::SymplexError;
use symplex::prelude::*;
use symplex::{Budget, BudgetHit, BudgetKind, Budgeted, CancelToken};

/// An integral that takes some hundred units, and its variable.
fn integrand(ctx: &Context) -> (Ex, Ex) {
    let x = ctx.symbol("x");
    (x.powi(2) * x.sin(), x)
}

/// Asks for `n` nodes in `ctx`: one unit each (`Arena::symbol` interns once).
fn spend(ctx: &Context, n: usize) {
    ctx.with_arena_mut(|arena| {
        for _ in 0..n {
            arena.symbol("x");
        }
    });
}

/// The least allowance under which `f` is not hit.
fn least_work(mut f: impl FnMut(&Budget) -> Option<BudgetHit>) -> u64 {
    let (mut low, mut high) = (0, 1);
    while f(&Budget::work(high)).is_some() {
        (low, high) = (high, 2 * high);
    }
    while high - low > 1 {
        let mid = low + (high - low) / 2;
        if f(&Budget::work(mid)).is_some() {
            low = mid;
        } else {
            high = mid;
        }
    }
    high
}

/// The meter counts nodes asked for, exactly: `n` units are within an
/// allowance of `n` and beyond one of `n − 1`.  Oracle: the loop count.
#[test]
fn the_allowance_is_exact() {
    let ctx = Context::new();
    for n in [1, 2, 1023, 1024, 1025, 5000] {
        let run = |units: u64| Budget::work(units).run(|| spend(&ctx, n)).hit();
        assert_eq!(run(n as u64), None, "{n} units of {n}");
        assert_eq!(run(n as u64 - 1), Some(BudgetHit::Work), "{n} of {}", n - 1);
    }
    assert_eq!(
        Budget::work(0).run(|| ()).hit(),
        None,
        "nothing was asked for"
    );
}

/// A spent budget gives the documented stand-in (the formal integral), the
/// `try_` form names the budget, and the next call on the same context has the
/// whole answer.  Oracle: the answer of a context that never had a budget, and
/// `F′ = f`.
#[test]
fn a_spent_budget_is_a_refusal_and_is_not_remembered() {
    let ctx = Context::new();
    let (f, x) = integrand(&ctx);
    let cut = Budget::work(10).run(|| f.integrate(&x));
    assert_eq!(cut.hit(), Some(BudgetHit::Work));
    assert_eq!(cut.into_value().to_string(), "Integral(x^2*sin(x), x)");

    let cut = Budget::work(10).run(|| f.try_integrate(&x));
    assert!(matches!(
        cut.into_value(),
        Err(SymplexError::BudgetExhausted {
            operation: "integrate",
            kind: BudgetKind::Work
        })
    ));

    let other = Context::new();
    let (g, y) = integrand(&other);
    let answer = f.integrate(&x);
    assert_eq!(answer.to_string(), g.integrate(&y).to_string());
    assert_eq!((answer.diff(&x) - &f).expand().to_string(), "0");
}

/// Whatever the allowance, the integral is the whole answer or contains the
/// formal integral, and what it says is an antiderivative.  Oracle: `F′ = f`
/// for every allowance from 0 to beyond the least sufficient one.
#[test]
fn no_allowance_gives_a_wrong_integral() {
    let ctx = Context::new();
    let (f, x) = integrand(&ctx);
    let enough = least_work(|b| b.run(|| f.integrate(&x)).hit());
    let step = (enough / 60).max(1) as usize;
    let mut refused = 0;
    for units in (0..enough + 10).step_by(step) {
        let run = Budget::work(units).run(|| f.integrate(&x));
        assert_eq!(run.hit().is_none(), units >= enough, "{units} of {enough}");
        let value = run.into_value();
        refused += usize::from(value.has_unevaluated());
        assert_eq!(
            (value.diff(&x) - &f).expand().to_string(),
            "0",
            "{units} units: {value}"
        );
    }
    assert!(
        refused > 0,
        "no allowance below {enough} stopped the integral"
    );
}

/// The operations that integrate, stopped at any point, answer or refuse.
/// Oracles: `∫₀^π x²·sin x dx = π² − 4` (by parts), and the residual of
/// `y′ + 2xy = x` with the solution substituted.
#[test]
fn no_allowance_gives_a_wrong_definite_integral_or_ode_solution() {
    let ctx = Context::new();
    let (f, x) = integrand(&ctx);
    let (zero, pi) = (ctx.zero(), ctx.pi());
    let y = ctx.symbol("y");
    let ode = y.formal_diff(&x) + &x * &y * 2 - &x;

    let enough = least_work(|b| b.run(|| f.try_integrate_definite(&x, &zero, &pi)).hit());
    for units in (0..enough + 10).step_by((enough / 60).max(1) as usize) {
        let run = Budget::work(units).run(|| f.try_integrate_definite(&x, &zero, &pi));
        match run.into_value() {
            Ok(v) => assert_eq!((v - pi.powi(2) + 4).expand().to_string(), "0", "{units}"),
            Err(e) => assert!(units < enough, "{units} of {enough}: {e}"),
        }
    }

    let enough = least_work(|b| b.run(|| ode.solve_ode(&y, &x)).hit());
    for units in (0..enough + 10).step_by((enough / 60).max(1) as usize) {
        let solution = Budget::work(units)
            .run(|| ode.solve_ode(&y, &x))
            .into_value();
        if solution.to_string().contains("DSolve") {
            assert!(units < enough, "{units} of {enough}");
            continue;
        }
        let residual = solution.diff(&x) + &x * &solution * 2 - &x;
        assert_eq!(
            residual.simplify().to_string(),
            "0",
            "{units} units: {solution}"
        );
    }
}

/// The count is the same in a fresh context, in one that has done the
/// computation before, and on another thread.  Oracle: the three agree.
#[test]
fn the_count_does_not_depend_on_history_or_thread() {
    fn fresh() -> u64 {
        least_work(|b| {
            let ctx = Context::new();
            let (f, x) = integrand(&ctx);
            b.run(|| f.integrate(&x)).hit()
        })
    }
    let ctx = Context::new();
    let (f, x) = integrand(&ctx);
    let _ = f.integrate(&x);
    let warm = least_work(|b| b.run(|| f.integrate(&x)).hit());
    assert_eq!(warm, fresh());
    assert_eq!(warm, std::thread::spawn(fresh).join().unwrap());
}

/// Blocks nest: inner work counts for the outer block, an inner cap does not
/// touch it, and a spent outer budget stops the inner calls.  Oracle: the loop
/// counts.
#[test]
fn blocks_nest() {
    let ctx = Context::new();
    let (f, x) = integrand(&ctx);
    // 5 + 3 + 2 = 10 units, the inner 3 of which exceed their own cap of 2.
    let nested = |outer: u64| {
        Budget::work(outer).run(|| {
            spend(&ctx, 5);
            let inner = Budget::work(2).run(|| spend(&ctx, 3)).hit();
            spend(&ctx, 2);
            inner
        })
    };
    assert_eq!(nested(10).hit(), None);
    assert_eq!(nested(10).into_value(), Some(BudgetHit::Work));
    assert_eq!(nested(9).hit(), Some(BudgetHit::Work));

    let outer = Budget::work(1).run(|| {
        spend(&ctx, 2);
        // No limit of its own, but the block around it is spent.
        Budget::unlimited().run(|| f.integrate(&x))
    });
    assert_eq!(outer.hit(), Some(BudgetHit::Work));
    let inner = outer.into_value();
    assert_eq!(inner.hit(), Some(BudgetHit::Work));
    assert!(inner.into_value().has_unevaluated());
}

/// A closure of the caller that computes inside a call of the library, opens a
/// block of its own there, and runs out of work.  Oracle: the replacement
/// `y → y + 1` written out, and the loop count of what follows.
#[test]
fn a_budget_hit_inside_a_closure() {
    let ctx = Context::new();
    let (x, y) = (ctx.symbol("x"), ctx.symbol("y"));
    let e = x.sin() + y.powi(2);
    let run = Budget::work(100_000).run(|| {
        let hits = std::cell::Cell::new(0);
        let replaced = e.replace(|t| {
            (t == y).then(|| {
                let inner = Budget::work(1).run(|| {
                    spend(&ctx, 50);
                    &y + 1
                });
                hits.set(hits.get() + usize::from(inner.hit() == Some(BudgetHit::Work)));
                inner.into_value()
            })
        });
        (replaced, hits.get())
    });
    assert_eq!(run.hit(), None, "the outer block had enough");
    let (replaced, hits) = run.into_value();
    assert_eq!(hits, 1);
    assert_eq!(replaced, x.sin() + (&y + 1).powi(2));
    // The thread is free again and the meter counts right.
    assert_eq!(Budget::work(7).run(|| spend(&ctx, 7)).hit(), None);
    assert_eq!(
        Budget::work(7).run(|| spend(&ctx, 8)).hit(),
        Some(BudgetHit::Work)
    );
}

/// A block opened under the lock of a context, on a context that never had a
/// budget: `with_arena_mut` holds the lock while its closure runs.  Oracle: the
/// loop counts.
#[test]
fn a_block_inside_the_lock_of_a_context() {
    let ctx = Context::new();
    let hit = |units: u64| {
        ctx.with_arena_mut(|arena| {
            Budget::work(units)
                .run(|| {
                    for _ in 0..5 {
                        arena.symbol("x");
                    }
                })
                .hit()
        })
    };
    assert_eq!(hit(4), Some(BudgetHit::Work));
    assert_eq!(hit(5), None);
}

/// A panic inside a block, also under the context's lock, takes its budget out
/// of force, keeps what it spent on the account of the block around it, and
/// leaves the context usable.  Oracle: the loop counts; the answer of a fresh
/// context.
#[test]
fn a_panic_inside_run() {
    let ctx = Context::new();
    let (f, x) = integrand(&ctx);
    let outer = |cap: u64| {
        Budget::work(cap).run(|| {
            let caught = catch_unwind(AssertUnwindSafe(|| {
                Budget::work(1).run(|| {
                    ctx.with_arena_mut(|arena| {
                        for _ in 0..6 {
                            arena.symbol("x");
                        }
                        panic!("the caller's closure");
                    })
                })
            }));
            assert!(caught.is_err());
            spend(&ctx, 4);
        })
    };
    assert_eq!(outer(10).hit(), None, "6 + 4 units");
    assert_eq!(outer(9).hit(), Some(BudgetHit::Work));

    let caught = catch_unwind(AssertUnwindSafe(|| {
        Budget::work(0).run(|| {
            spend(&ctx, 1);
            panic!("the caller's closure");
        })
    }));
    assert!(caught.is_err());
    let fresh = Context::new();
    let (g, y) = integrand(&fresh);
    assert_eq!(f.integrate(&x).to_string(), g.integrate(&y).to_string());
}

/// Each thread has its own count, on one shared context: eight threads with
/// allowances around what each spends.  Oracle: the loop counts.
#[test]
fn threads_count_for_themselves() {
    let ctx = Context::new();
    std::thread::scope(|s| {
        for k in 0..8u64 {
            let ctx = &ctx;
            s.spawn(move || {
                for _ in 0..20 {
                    let hit = Budget::work(100 + k).run(|| spend(ctx, 104)).hit();
                    assert_eq!(hit.is_none(), k >= 4, "thread {k}");
                }
            });
        }
    });
    // A thread started inside a block is not under its budget.
    let block = Budget::work(5).run(|| {
        std::thread::scope(|s| {
            s.spawn(|| spend(&ctx, 1000));
        });
    });
    assert_eq!(block.hit(), None);
}

/// A token cancelled on another thread stops a computation that would
/// otherwise go on for ever.  Oracle: the test ends, the thread reports
/// `Cancelled`, and the formal integral is what the loop waited for.
#[test]
fn a_token_stops_another_thread() {
    fn shared<T: Send + Sync + Clone + 'static>(_: &T) {}
    let token = CancelToken::new();
    shared(&token);
    shared(&Budget::unlimited());
    let budget = Budget::unlimited().with_cancel(&token);
    let (started, wait) = std::sync::mpsc::channel();
    let worker = std::thread::spawn(move || {
        let ctx = Context::new();
        let (f, x) = integrand(&ctx);
        let run = budget.run(|| {
            started.send(()).unwrap();
            loop {
                let value = f.integrate(&x);
                if value.has_unevaluated() {
                    break value.to_string();
                }
            }
        });
        (
            run.hit(),
            run.into_result().is_err(),
            f.integrate(&x).has_unevaluated(),
        )
    });
    wait.recv().unwrap();
    assert!(!token.is_cancelled());
    token.clone().cancel();
    assert!(token.is_cancelled());
    let (hit, refused, after) = worker.join().unwrap();
    assert_eq!(hit, Some(BudgetHit::Cancelled));
    assert!(refused);
    assert!(!after, "outside the block the token has no effect");
}

/// A deadline that has passed stops the integral, a distant one does not.
/// Oracle: `Duration::ZERO` has passed at once, an hour has not.
#[test]
fn a_deadline_stops_the_integral() {
    let ctx = Context::new();
    let (f, x) = integrand(&ctx);
    for budget in [
        Budget::within(Duration::ZERO),
        Budget::time_limit(Duration::ZERO),
    ] {
        let run = budget.run(|| f.integrate(&x));
        assert_eq!(run.hit(), Some(BudgetHit::Deadline));
        assert!(matches!(
            run.clone().into_result(),
            Err(SymplexError::ComputationFailed {
                operation: "Budget::run",
                ..
            })
        ));
        assert!(run.into_value().has_unevaluated());
    }
    let hour = Budget::time_limit(Duration::from_secs(3600)).with_work(u64::MAX);
    let run = hour.run(|| f.integrate(&x));
    assert_eq!(run.hit(), None);
    assert!(!run.into_value().has_unevaluated());
}

/// An operation that has no checkpoint yet runs to its end: its value is
/// complete, the hit is reported all the same, and `into_result` refuses.
/// Oracle: the expansion without a budget.
#[test]
fn an_operation_without_a_checkpoint_is_complete_and_reported() {
    let ctx = Context::new();
    let e = (ctx.symbol("x") + 1).powi(12);
    let run: Budgeted<Ex> = Budget::work(3).run(|| e.expand());
    assert_eq!(run.hit(), Some(BudgetHit::Work));
    assert!(matches!(
        run.clone().into_result(),
        Err(SymplexError::BudgetExhausted {
            operation: "Budget::run",
            kind: BudgetKind::Work
        })
    ));
    assert_eq!(run.into_value(), e.expand());
}

/// The default of a context gives every call the whole allowance, and
/// `Budget::run` takes its place in both directions.  Oracle: the least
/// sufficient allowance, measured with `run`.
#[test]
fn the_default_of_a_context() {
    let ctx = Context::new();
    let (f, x) = integrand(&ctx);
    assert!(ctx.budget().is_unlimited());
    let enough = least_work(|b| b.run(|| f.integrate(&x)).hit());

    ctx.set_budget(Budget::work(enough));
    assert_eq!(
        ctx.clone().budget(),
        Budget::work(enough),
        "a clone is the same context"
    );
    for call in 0..5 {
        assert!(
            f.try_integrate(&x).is_ok(),
            "call {call} has the whole allowance"
        );
    }
    assert!(
        Budget::work(10)
            .run(|| f.integrate(&x))
            .into_value()
            .has_unevaluated()
    );

    ctx.set_budget(Budget::work(10));
    assert!(f.integrate(&x).has_unevaluated());
    assert!(matches!(
        f.try_integrate(&x),
        Err(SymplexError::BudgetExhausted {
            operation: "integrate",
            kind: BudgetKind::Work
        })
    ));
    let trusted = Budget::unlimited().run(|| f.integrate(&x));
    assert_eq!(trusted.hit(), None);
    assert!(!trusted.into_value().has_unevaluated());

    // Compaction keeps it; another context has none.
    let (small, roots) = ctx.compact(&[f.clone(), x.clone()]);
    assert_eq!(small.budget(), Budget::work(10));
    assert!(roots[0].integrate(&roots[1]).has_unevaluated());
    assert!(Context::new().budget().is_unlimited());

    ctx.set_budget(Budget::unlimited());
    assert!(f.try_integrate(&x).is_ok());
}

/// The numeric value of an integral whose quadrature needs a closed form keeps
/// a memo per thread; a budget that is spent while it is filled leaves nothing
/// in it.  Oracle: the value in a context without a budget.
#[test]
fn a_memo_of_closed_forms_does_not_remember_a_budget() {
    let value = |budget: &Budget| {
        let ctx = Context::new();
        let x = ctx.symbol("x");
        let far = ctx.int(10).powi(100);
        // An argument near 10^100: the quadrature refuses, the closed form answers.
        let f = (&x / 3 + ctx.rational(1, 2)).sin().abs();
        let e = f.definite_integral_node(&x, &(&far + ctx.rational(7, 10)), &(&far + 100));
        let under = budget.run(|| e.eval_decimal(15)).into_value().ok();
        (under, e.eval_decimal(15).ok())
    };
    let (free, again) = value(&Budget::unlimited());
    assert!(free.is_some());
    assert_eq!(free, again);
    for units in [0, 1, 100, 10_000] {
        let (under, after) = value(&Budget::work(units));
        assert!(under.is_none() || under == free, "{units} units: {under:?}");
        assert_eq!(after, free, "after a run of {units} units");
    }
}

/// Budgets compare by their limits, tokens by identity.  Oracle: the
/// definition in the documentation.
#[test]
fn budgets_and_tokens_compare() {
    let (a, b) = (CancelToken::new(), CancelToken::new());
    assert_eq!(a, a.clone());
    assert_ne!(a, b);
    assert_eq!(Budget::work(3), Budget::unlimited().with_work(3));
    assert_eq!(Budget::work(3).work_value(), Some(3));
    assert_eq!(Budget::unlimited().work_value(), None);
    assert!(!Budget::work(3).is_unlimited());
    assert!(!Budget::unlimited().with_cancel(&a).is_unlimited());
    assert_eq!(
        Budget::work(3).with_cancel(&a),
        Budget::work(3).with_cancel(&a.clone())
    );
    assert_ne!(
        Budget::work(3).with_cancel(&a),
        Budget::work(3).with_cancel(&b)
    );
    a.cancel();
    assert_eq!(
        Budget::unlimited().with_cancel(&a).exhausted(0),
        Some(BudgetHit::Cancelled)
    );
    assert_eq!(Budget::unlimited().with_cancel(&b).exhausted(0), None);
    assert_eq!(BudgetHit::Work.to_string(), "work");
    assert_eq!(BudgetHit::Cancelled.to_string(), "cancelled");
    assert_eq!(BudgetKind::Work.to_string(), "work");
}
