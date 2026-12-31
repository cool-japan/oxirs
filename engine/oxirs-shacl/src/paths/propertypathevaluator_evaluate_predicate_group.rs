//! # PropertyPathEvaluator - evaluate_predicate_group Methods
//!
//! This module contains method implementations for `PropertyPathEvaluator`.
//!
//! 🤖 Generated with [SplitRS](https://github.com/cool-japan/splitrs)

use super::prelude::*;

impl PropertyPathEvaluator {
    /// Evaluate a simple predicate path: the objects of
    /// `start_node predicate ?value` in the given graph, or in the default graph.
    ///
    /// This is an index lookup and not a SPARQL query. The query engine reads the
    /// whole graph for each query, and it treats a blank node in the query text
    /// as a variable, which matched the values of every node.
    pub(super) fn evaluate_predicate(
        &self,
        store: &dyn Store,
        start_node: &Term,
        predicate: &NamedNode,
        graph_name: Option<&str>,
    ) -> Result<Vec<Term>> {
        use oxirs_core::model::{Predicate, Subject};
        let subject = match start_node {
            Term::NamedNode(node) => Subject::NamedNode(node.clone()),
            Term::BlankNode(node) => Subject::BlankNode(node.clone()),
            // A literal is never a subject, so it has no values.
            Term::Literal(_) => return Ok(Vec::new()),
            Term::Variable(_) | Term::QuotedTriple(_) => {
                return Err(ShaclError::PropertyPath(
                    "Invalid subject term for predicate path".to_string(),
                ));
            }
        };
        let quads = store
            .find_quads(
                Some(&subject),
                Some(&Predicate::NamedNode(predicate.clone())),
                None,
                Some(&graph_to_search(graph_name)?),
            )
            .map_err(ShaclError::Core)?;
        Ok(quads
            .into_iter()
            .map(|quad| Term::from(quad.object().clone()))
            .collect())
    }
}
