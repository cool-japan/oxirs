//! # PropertyPathEvaluator - evaluate_complex_inverse_group Methods
//!
//! This module contains method implementations for `PropertyPathEvaluator`.
//!
//! 🤖 Generated with [SplitRS](https://github.com/cool-japan/splitrs)

use super::prelude::*;

impl PropertyPathEvaluator {
    /// Evaluate the inverse of a path that is not a single predicate.
    ///
    /// The inverse is moved inwards until it applies to predicates only, for
    /// example `^(a/b)` is `^b/^a`, so no candidate start nodes are tried out.
    pub(super) fn evaluate_complex_inverse(
        &self,
        store: &dyn Store,
        start_node: &Term,
        inner_path: &PropertyPath,
        graph_name: Option<&str>,
        depth: usize,
    ) -> Result<Vec<Term>> {
        let inverse = |path: &PropertyPath| Box::new(PropertyPath::Inverse(Box::new(path.clone())));
        let path = match inner_path {
            PropertyPath::Predicate(predicate) => {
                return self.evaluate_inverse_predicate(store, start_node, predicate, graph_name);
            }
            PropertyPath::Inverse(path) => (**path).clone(),
            PropertyPath::Sequence(paths) => {
                PropertyPath::Sequence(paths.iter().rev().map(|p| *inverse(p)).collect())
            }
            PropertyPath::Alternative(paths) => {
                PropertyPath::Alternative(paths.iter().map(|p| *inverse(p)).collect())
            }
            PropertyPath::ZeroOrMore(path) => PropertyPath::ZeroOrMore(inverse(path)),
            PropertyPath::OneOrMore(path) => PropertyPath::OneOrMore(inverse(path)),
            PropertyPath::ZeroOrOne(path) => PropertyPath::ZeroOrOne(inverse(path)),
        };
        self.evaluate_path_impl(store, start_node, &path, graph_name, depth + 1)
    }
    /// Evaluate a sequence path (path1 / path2 / ...)
    pub(super) fn evaluate_sequence(
        &self,
        store: &dyn Store,
        start_node: &Term,
        paths: &[PropertyPath],
        graph_name: Option<&str>,
        depth: usize,
    ) -> Result<Vec<Term>> {
        if paths.is_empty() {
            return Ok(vec![start_node.clone()]);
        }
        let mut current_nodes = vec![start_node.clone()];
        for path in paths {
            // The values of a path are a set, however many ways lead to a node.
            let mut seen = HashSet::new();
            let mut next_nodes = Vec::new();
            for node in &current_nodes {
                let path_values =
                    self.evaluate_path_impl(store, node, path, graph_name, depth + 1)?;
                for value in path_values {
                    if seen.insert(value.clone()) {
                        next_nodes.push(value);
                    }
                }
                if next_nodes.len() > self.max_intermediate_results {
                    return Err(ShaclError::PropertyPath(format!(
                        "Too many intermediate results ({}), limit is {}",
                        next_nodes.len(),
                        self.max_intermediate_results
                    )));
                }
            }
            current_nodes = next_nodes;
            if current_nodes.is_empty() {
                break;
            }
        }
        Ok(current_nodes)
    }
    /// Evaluate an alternative path (path1 | path2 | ...)
    pub(super) fn evaluate_alternative(
        &self,
        store: &dyn Store,
        start_node: &Term,
        paths: &[PropertyPath],
        graph_name: Option<&str>,
        depth: usize,
    ) -> Result<Vec<Term>> {
        let mut all_values = HashSet::new();
        for path in paths {
            let path_values =
                self.evaluate_path_impl(store, start_node, path, graph_name, depth + 1)?;
            all_values.extend(path_values);
        }
        Ok(all_values.into_iter().collect())
    }
    /// Evaluate a zero-or-more path (path*)
    pub(super) fn evaluate_zero_or_more(
        &self,
        store: &dyn Store,
        start_node: &Term,
        inner_path: &PropertyPath,
        graph_name: Option<&str>,
        depth: usize,
    ) -> Result<Vec<Term>> {
        let mut result = HashSet::new();
        let mut queue = VecDeque::new();
        let mut visited = HashSet::new();
        result.insert(start_node.clone());
        queue.push_back(start_node.clone());
        visited.insert(start_node.clone());
        while let Some(current) = queue.pop_front() {
            if result.len() > self.max_intermediate_results {
                return Err(ShaclError::PropertyPath(format!(
                    "Too many results in zero-or-more path ({}), limit is {}",
                    result.len(),
                    self.max_intermediate_results
                )));
            }
            let path_values =
                self.evaluate_path_impl(store, &current, inner_path, graph_name, depth + 1)?;
            for value in path_values {
                if !visited.contains(&value) {
                    visited.insert(value.clone());
                    result.insert(value.clone());
                    queue.push_back(value);
                }
            }
        }
        Ok(result.into_iter().collect())
    }
    /// Evaluate a one-or-more path (path+)
    pub(super) fn evaluate_one_or_more(
        &self,
        store: &dyn Store,
        start_node: &Term,
        inner_path: &PropertyPath,
        graph_name: Option<&str>,
        depth: usize,
    ) -> Result<Vec<Term>> {
        let mut result = HashSet::new();
        let mut queue = VecDeque::new();
        let mut visited = HashSet::new();
        let initial_values =
            self.evaluate_path_impl(store, start_node, inner_path, graph_name, depth + 1)?;
        for value in initial_values {
            result.insert(value.clone());
            queue.push_back(value.clone());
            visited.insert(value);
        }
        while let Some(current) = queue.pop_front() {
            if result.len() > self.max_intermediate_results {
                return Err(ShaclError::PropertyPath(format!(
                    "Too many results in one-or-more path ({}), limit is {}",
                    result.len(),
                    self.max_intermediate_results
                )));
            }
            let path_values =
                self.evaluate_path_impl(store, &current, inner_path, graph_name, depth + 1)?;
            for value in path_values {
                if !visited.contains(&value) {
                    visited.insert(value.clone());
                    result.insert(value.clone());
                    queue.push_back(value);
                }
            }
        }
        Ok(result.into_iter().collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxirs_core::{
        model::{GraphName, Quad},
        ConcreteStore,
    };

    fn nn(iri: &str) -> NamedNode {
        NamedNode::new(iri).expect("valid IRI")
    }

    /// a -p-> m1, m2 -q-> z, and b -p-> m1.
    fn diamond() -> ConcreteStore {
        let store = ConcreteStore::new().expect("store");
        for (s, p, o) in [
            ("a", "p", "m1"),
            ("a", "p", "m2"),
            ("b", "p", "m1"),
            ("m1", "q", "z"),
            ("m2", "q", "z"),
            ("other", "p", "elsewhere"),
        ] {
            store
                .insert_quad(Quad::new(ex(s), ex(p), ex(o), GraphName::DefaultGraph))
                .expect("insert");
        }
        store
    }

    fn ex(name: &str) -> NamedNode {
        nn(&format!("http://example.org/{name}"))
    }

    fn step(name: &str) -> PropertyPath {
        PropertyPath::Predicate(ex(name))
    }

    fn inverse(path: PropertyPath) -> PropertyPath {
        PropertyPath::Inverse(Box::new(path))
    }

    /// The local names of the values, sorted and with any duplicates kept.
    fn values(store: &ConcreteStore, start: &str, path: &PropertyPath) -> Vec<String> {
        let mut names: Vec<String> = PropertyPathEvaluator::new()
            .evaluate_path(store, &Term::NamedNode(ex(start)), path, None)
            .expect("path evaluates")
            .iter()
            .map(|t| t.as_str().replace("http://example.org/", ""))
            .collect();
        names.sort();
        names
    }

    #[test]
    fn a_sequence_yields_each_value_once() {
        let path = PropertyPath::Sequence(vec![step("p"), step("q")]);
        assert_eq!(values(&diamond(), "a", &path), ["z"]);
    }

    #[test]
    fn the_inverse_of_every_kind_of_path_is_exact() {
        let store = diamond();
        let seq = PropertyPath::Sequence(vec![step("p"), step("q")]);
        let alt = PropertyPath::Alternative(vec![step("p"), step("q")]);
        let cases = [
            (inverse(seq), "z", vec!["a", "b"]),
            (inverse(alt.clone()), "m1", vec!["a", "b"]),
            (inverse(inverse(step("p"))), "a", vec!["m1", "m2"]),
            (
                inverse(PropertyPath::OneOrMore(Box::new(alt.clone()))),
                "z",
                vec!["a", "b", "m1", "m2"],
            ),
            (
                inverse(PropertyPath::ZeroOrMore(Box::new(alt))),
                "z",
                vec!["a", "b", "m1", "m2", "z"],
            ),
            (
                inverse(PropertyPath::ZeroOrOne(Box::new(step("q")))),
                "z",
                vec!["m1", "m2", "z"],
            ),
        ];
        for (path, start, expected) in cases {
            assert_eq!(values(&store, start, &path), expected, "{path:?}");
        }
    }

    /// The size limit counts the values on the way and not the subjects of the
    /// graph, and going over it is an error.
    #[test]
    fn the_result_limit_is_an_error_and_ignores_unrelated_subjects() {
        let store = ConcreteStore::new().expect("store");
        for i in 0..5 {
            for (s, p, o) in [
                (format!("s{i}"), "p", "m"),
                (format!("unrelated{i}"), "r", "x"),
            ] {
                store
                    .insert_quad(Quad::new(ex(&s), ex(p), ex(o), GraphName::DefaultGraph))
                    .expect("insert");
            }
        }
        let path = inverse(PropertyPath::Sequence(vec![step("p")]));
        let start = Term::NamedNode(ex("m"));
        let run = |limit| {
            PropertyPathEvaluator::with_limits(50, limit).evaluate_path(&store, &start, &path, None)
        };
        assert_eq!(run(5).expect("within the limit").len(), 5);
        assert!(run(4).is_err());
    }

    /// A blank node as the start node means that node and not any node.
    #[test]
    fn a_blank_node_has_only_its_own_values() {
        use oxirs_core::model::BlankNode;
        let store = ConcreteStore::new().expect("store");
        let (x, y) = (
            BlankNode::new("x").expect("id"),
            BlankNode::new("y").expect("id"),
        );
        for (node, value) in [(&x, "vx"), (&y, "vy")] {
            store
                .insert_quad(Quad::new(
                    node.clone(),
                    ex("p"),
                    ex(value),
                    GraphName::DefaultGraph,
                ))
                .expect("insert");
        }
        let found = PropertyPathEvaluator::new()
            .evaluate_path(&store, &Term::BlankNode(x), &step("p"), None)
            .expect("path evaluates");
        assert_eq!(found, [Term::NamedNode(ex("vx"))]);
    }
}
