//! Validation of a node against a shape that another shape refers to, for
//! `sh:node`, `sh:property`, `sh:not`, `sh:and`, `sh:or`, `sh:xone` and
//! `sh:qualifiedValueShape`.

use std::cell::RefCell;
use std::collections::HashMap;

use oxirs_core::{model::Term, Store};

use super::ValidationEngine;
use crate::constraints::ConstraintContext;
use crate::{Result, ShaclError, Shape, ShapeId, ValidationConfig, ValidationReport};

/// How many references may be followed inside one another.
const MAX_NESTING: usize = 5_000;

/// How many of them may share one native stack. A thread that overflows its
/// stack aborts the process, so deeper checks continue on a thread of their own.
const NESTING_PER_STACK: usize = 32;
const STACK_SIZE: usize = 8 * 1024 * 1024;

type Check = (ShapeId, Term);

/// A finished check.
struct Done {
    report: ValidationReport,
    /// The outermost open check the result rests on, or `None` if it is final.
    rests_on: Option<usize>,
    /// The value of [`Checks::clock`] when it finished.
    finished: usize,
}

/// A check that is still running.
struct Open {
    rests_on: Option<usize>,
    started: usize,
}

/// The checks that belong to one outermost reference.
///
/// SHACL leaves recursive shapes undefined. A check that is met again while it is
/// still open is assumed to conform, so that a circle in the data ends. A result
/// that rests on such an assumption is only valid while that check is open, and
/// after it if it did conform.
#[derive(Default)]
struct Checks {
    /// The open checks, outermost first, and where each is in that order.
    open: Vec<Open>,
    depths: HashMap<Check, usize>,
    done: HashMap<Check, Done>,
    clock: usize,
}

impl Checks {
    /// Note that the innermost open check used a result that rests on `depth`.
    fn rest_on(&mut self, depth: Option<usize>) {
        if let (Some(depth), Some(current)) = (depth, self.open.last_mut()) {
            current.rests_on = Some(current.rests_on.map_or(depth, |c| c.min(depth)));
        }
    }

    /// The report for `check` if it is known already, or assumed.
    fn known(&mut self, check: &Check) -> Option<ValidationReport> {
        if let Some(&depth) = self.depths.get(check) {
            self.rest_on(Some(depth));
            return Some(ValidationReport::new());
        }
        let done = self.done.get(check)?;
        let (report, rests_on) = (done.report.clone(), done.rests_on);
        self.rest_on(rests_on);
        Some(report)
    }

    fn start(&mut self, check: Check) {
        self.depths.insert(check, self.open.len());
        self.clock += 1;
        self.open.push(Open {
            rests_on: None,
            started: self.clock,
        });
    }

    fn finish(&mut self, check: Check, report: &ValidationReport) {
        self.depths.remove(&check);
        let Some(Open { rests_on, started }) = self.open.pop() else {
            return;
        };
        let own = self.open.len();
        let rests_on = rests_on.filter(|&depth| depth < own);
        if report.conforms() {
            // The assumption was right, so what rested on this check now rests
            // on whatever this check rests on.
            for done in self.done.values_mut() {
                if done.rests_on == Some(own) {
                    done.rests_on = rests_on;
                }
            }
        } else {
            // It was wrong. Only results from after the start can have used it,
            // also those that rest on a check further out as well.
            self.done
                .retain(|_, done| done.rests_on.is_none() || done.finished < started);
        }
        self.clock += 1;
        let done = Done {
            report: report.clone(),
            rests_on,
            finished: self.clock,
        };
        self.done.insert(check, done);
        self.rest_on(rests_on);
    }

    /// Drop the innermost check, which ended in an error.
    fn abandon(&mut self, check: &Check) {
        self.depths.remove(check);
        self.open.pop();
    }
}

thread_local! {
    static CHECKS: RefCell<Checks> = RefCell::new(Checks::default());
}

/// The shape `shape_id` refers to, or an error that names the constraint that
/// refers to it. An unknown shape must not count as conforming or as violated.
pub(crate) fn referenced_shape<'c>(
    context: &'c ConstraintContext,
    shape_id: &ShapeId,
    constraint: &str,
) -> Result<&'c Shape> {
    let registry = context.shapes_registry.as_ref().ok_or_else(no_registry)?;
    registry.get(shape_id).ok_or_else(|| {
        ShaclError::ValidationEngine(format!(
            "Shape '{}' referenced by {constraint} not found in shapes registry",
            shape_id.as_str()
        ))
    })
}

fn no_registry() -> ShaclError {
    ShaclError::ValidationEngine("Shapes registry not available in constraint context".to_string())
}

/// Validate `node` against `shape`, with every shape of the context available,
/// so that the property shapes and the references of `shape` are checked too.
pub(crate) fn validate_against_referenced_shape(
    context: &ConstraintContext,
    shape: &Shape,
    node: &Term,
    store: &dyn Store,
) -> Result<ValidationReport> {
    if !shape.is_active() {
        return Ok(ValidationReport::new());
    }
    let check = (shape.id.clone(), node.clone());
    let (known, depth) = CHECKS.with(|checks| {
        let mut checks = checks.borrow_mut();
        (checks.known(&check), checks.open.len())
    });
    if let Some(report) = known {
        return Ok(report);
    }
    if depth >= MAX_NESTING {
        return Err(ShaclError::RecursionLimit(format!(
            "more than {MAX_NESTING} shape references inside one another at shape '{}'",
            shape.id.as_str()
        )));
    }

    CHECKS.with(|checks| checks.borrow_mut().start(check.clone()));
    let result = if depth > 0 && depth % NESTING_PER_STACK == 0 {
        run_on_new_stack(|| run(context, shape, node, store))
    } else {
        run(context, shape, node, store)
    };
    CHECKS.with(|checks| {
        let mut checks = checks.borrow_mut();
        match &result {
            Ok(report) => checks.finish(check, report),
            Err(_) => checks.abandon(&check),
        }
        // Nothing outlives the outermost check: the next one may be about
        // another store.
        if depth == 0 {
            *checks = Checks::default();
        }
    });
    result
}

fn run(
    context: &ConstraintContext,
    shape: &Shape,
    node: &Term,
    store: &dyn Store,
) -> Result<ValidationReport> {
    let registry = context.shapes_registry.as_ref().ok_or_else(no_registry)?;
    ValidationEngine::with_shared_shapes(registry, ValidationConfig::default())
        .validate_node_against_shape(store, shape, node, context.graph_name.as_deref())
}

/// Run `work` on a new thread that takes over the checks of this one.
fn run_on_new_stack(
    work: impl FnOnce() -> Result<ValidationReport> + Send,
) -> Result<ValidationReport> {
    let checks = CHECKS.with(|checks| checks.take());
    let (sender, receiver) = std::sync::mpsc::sync_channel(1);
    std::thread::scope(|scope| {
        let thread = std::thread::Builder::new()
            .stack_size(STACK_SIZE)
            .spawn_scoped(scope, move || {
                CHECKS.with(|own| own.replace(checks));
                let result = work();
                // The receiver waits for this thread, so sending cannot fail.
                let _ = sender.send(CHECKS.with(|own| own.take()));
                result
            })
            .map_err(|e| {
                ShaclError::RecursionLimit(format!("no thread for a deep shape reference: {e}"))
            })?;
        let result = thread.join().unwrap_or_else(|_| {
            Err(ShaclError::ValidationEngine(
                "the check of a referenced shape panicked".to_string(),
            ))
        });
        if let Ok(checks) = receiver.try_recv() {
            CHECKS.with(|own| own.replace(checks));
        }
        result
    })
}

/// Whether `node` conforms to the shape `shape_id` refers to. An error while
/// checking it is passed on: it is neither a pass nor a violation.
pub(crate) fn conforms_to_referenced_shape(
    context: &ConstraintContext,
    shape_id: &ShapeId,
    node: &Term,
    store: &dyn Store,
    constraint: &str,
) -> Result<bool> {
    let shape = referenced_shape(context, shape_id, constraint)?;
    Ok(validate_against_referenced_shape(context, shape, node, store)?.conforms())
}
