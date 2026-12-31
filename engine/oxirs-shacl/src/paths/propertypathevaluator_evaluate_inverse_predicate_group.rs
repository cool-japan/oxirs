//! # PropertyPathEvaluator - evaluate_inverse_predicate_group Methods
//!
//! This module contains method implementations for `PropertyPathEvaluator`.
//!
//! 🤖 Generated with [SplitRS](https://github.com/cool-japan/splitrs)

use super::prelude::*;

impl PropertyPathEvaluator {
    /// Evaluate an inverse predicate path: the subjects of
    /// `?value predicate start_node`. See [`Self::evaluate_predicate`].
    pub(super) fn evaluate_inverse_predicate(
        &self,
        store: &dyn Store,
        start_node: &Term,
        predicate: &NamedNode,
        graph_name: Option<&str>,
    ) -> Result<Vec<Term>> {
        use oxirs_core::model::{Object, Predicate};
        let object = match start_node {
            Term::NamedNode(node) => Object::NamedNode(node.clone()),
            Term::BlankNode(node) => Object::BlankNode(node.clone()),
            Term::Literal(literal) => Object::Literal(literal.clone()),
            Term::Variable(_) | Term::QuotedTriple(_) => {
                return Err(ShaclError::PropertyPath(
                    "Invalid object term for inverse predicate path".to_string(),
                ));
            }
        };
        let quads = store
            .find_quads(
                None,
                Some(&Predicate::NamedNode(predicate.clone())),
                Some(&object),
                Some(&graph_to_search(graph_name)?),
            )
            .map_err(ShaclError::Core)?;
        Ok(quads
            .into_iter()
            .map(|quad| Term::from(quad.subject().clone()))
            .collect())
    }
}
