//! Every violation of a property shape names the path it was found on.

use oxirs_core::model::{GraphName, NamedNode, Quad};
use oxirs_core::ConcreteStore;
use oxirs_shacl::optimization::ValidationStrategy;
use oxirs_shacl::validation::ValidationEngine;
use oxirs_shacl::{PropertyPath, ValidationConfig, Validator};

const SHAPES: &str = r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .

ex:PersonShape a sh:NodeShape ;
    sh:targetClass ex:Person ;
    sh:nodeKind sh:Literal ;
    sh:property ex:NameShape ;
    sh:property [ sh:path [ sh:inversePath ex:knows ] ; sh:minCount 1 ] .

ex:NameShape a sh:PropertyShape ;
    sh:path ex:name ;
    sh:minCount 1 .
"#;

fn iri(s: &str) -> NamedNode {
    NamedNode::new(s).expect("valid IRI")
}

#[test]
fn violations_carry_the_path_of_their_property_shape() {
    let mut validator = Validator::new();
    validator
        .load_shapes_from_rdf(SHAPES, "turtle", None)
        .expect("shapes load");
    let store = ConcreteStore::new().expect("store");
    store
        .insert_quad(Quad::new(
            iri("http://example.org/bob"),
            iri("http://www.w3.org/1999/02/22-rdf-syntax-ns#type"),
            iri("http://example.org/Person"),
            GraphName::DefaultGraph,
        ))
        .expect("insert");

    let name = PropertyPath::Predicate(iri("http://example.org/name"));
    let known_by = PropertyPath::Inverse(Box::new(PropertyPath::Predicate(iri(
        "http://example.org/knows",
    ))));

    for strategy in [
        ValidationStrategy::Sequential,
        ValidationStrategy::Streaming { batch_size: 1 },
        ValidationStrategy::Parallel { max_threads: 2 },
    ] {
        let label = format!("{strategy:?}");
        let mut engine = ValidationEngine::new(validator.shapes(), ValidationConfig::default());
        engine.set_validation_strategy(strategy);
        let report = engine.validate_store(&store).expect("validation runs");

        let count = |path: Option<&PropertyPath>| {
            report
                .violations
                .iter()
                .filter(|v| v.result_path.as_ref() == path)
                .count()
        };
        assert_eq!(count(Some(&name)), 1, "{label}");
        assert_eq!(count(Some(&known_by)), 1, "{label}");
        // The node kind is a constraint on the node itself, so it has no path.
        assert_eq!(count(None), 1, "{label}");
        assert_eq!(report.violations.len(), 3, "{label}");
    }
}
