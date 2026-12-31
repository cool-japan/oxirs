//! Shapes that refer to other shapes, loaded from Turtle.

use oxirs_core::model::{GraphName, NamedNode, Quad};
use oxirs_core::ConcreteStore;
use oxirs_shacl::optimization::ValidationStrategy;
use oxirs_shacl::validation::ValidationEngine;
use oxirs_shacl::{ValidationConfig, ValidationReport, Validator};

fn iri(name: &str) -> NamedNode {
    NamedNode::new(format!("http://example.org/{name}")).expect("valid IRI")
}

fn load(shapes: &str) -> Validator {
    let mut validator = Validator::new();
    validator
        .load_shapes_from_rdf(
            &format!(
                "@prefix sh: <http://www.w3.org/ns/shacl#> .
                 @prefix ex: <http://example.org/> .
                 ex:Named a sh:NodeShape ; sh:property [ sh:path ex:name ; sh:minCount 1 ] .
                 ex:Aged a sh:NodeShape ; sh:property [ sh:path ex:age ; sh:minCount 1 ] .
                 {shapes}"
            ),
            "turtle",
            None,
        )
        .expect("shapes load");
    validator
}

/// `data` is a list of `subject predicate object` separated by commas. Every
/// strategy has to find the same number of violations.
fn reports(shapes: &str, data: &str) -> Vec<ValidationReport> {
    let validator = load(shapes);
    let store = ConcreteStore::new().expect("store");
    for triple in data.split(',').filter(|t| !t.trim().is_empty()) {
        let terms: Vec<NamedNode> = triple.split_whitespace().map(iri).collect();
        let [s, p, o] = <[NamedNode; 3]>::try_from(terms).expect("three terms");
        store
            .insert_quad(Quad::new(s, p, o, GraphName::DefaultGraph))
            .expect("insert");
    }
    [
        ValidationStrategy::Sequential,
        ValidationStrategy::Streaming { batch_size: 1 },
        ValidationStrategy::Parallel { max_threads: 2 },
    ]
    .into_iter()
    .map(|strategy| {
        let mut engine = ValidationEngine::new(validator.shapes(), ValidationConfig::default());
        engine.set_validation_strategy(strategy);
        engine.validate_store(&store).expect("validation runs")
    })
    .collect()
}

#[track_caller]
fn assert_violations(shapes: &str, data: &str, expected: usize) {
    for report in reports(shapes, data) {
        assert_eq!(
            report.violation_count(),
            expected,
            "{shapes}\non {data}\n{:?}",
            report.violations()
        );
    }
}

/// A node shape on `ex:bob` with the given body.
fn on_bob(body: &str) -> String {
    format!("ex:S a sh:NodeShape ; sh:targetNode ex:bob ; {body} .")
}

#[test]
fn references_to_named_shapes_are_read() {
    for (body, data, expected) in [
        ("sh:node ex:Named", "bob name n", 0),
        ("sh:node ex:Named", "bob age a", 1),
        ("sh:not ex:Named", "bob name n", 1),
        ("sh:not ex:Named", "bob age a", 0),
        ("sh:and ( ex:Named ex:Aged )", "bob name n, bob age a", 0),
        ("sh:and ( ex:Named ex:Aged )", "bob name n", 1),
        ("sh:or ( ex:Named ex:Aged )", "bob name n", 0),
        ("sh:or ( ex:Named ex:Aged )", "bob knows eve", 1),
        ("sh:xone ( ex:Named ex:Aged )", "bob name n", 0),
        ("sh:xone ( ex:Named ex:Aged )", "bob name n, bob age a", 1),
    ] {
        assert_violations(&on_bob(body), data, expected);
    }
}

#[test]
fn shapes_written_in_place_are_read() {
    let name = "[ sh:property [ sh:path ex:name ; sh:minCount 1 ] ]";
    assert_violations(&on_bob(&format!("sh:node {name}")), "bob age a", 1);
    assert_violations(&on_bob(&format!("sh:not {name}")), "bob name n", 1);
    let or = format!("sh:or ( {name} [ sh:path ex:age ; sh:minCount 1 ] )");
    assert_violations(&on_bob(&or), "bob age a", 0);
    assert_violations(&on_bob(&or), "bob knows eve", 1);
}

/// All of several constraints of one kind apply, and each violation names the
/// component as SHACL does.
#[test]
fn several_references_of_one_kind_all_apply() {
    for (body, component) in [
        ("sh:node ex:Named, ex:Aged", "sh:NodeConstraintComponent"),
        (
            "sh:or ( ex:Named ), ( ex:Aged )",
            "sh:OrConstraintComponent",
        ),
    ] {
        assert_violations(&on_bob(body), "bob name n, bob age a", 0);
        assert_violations(&on_bob(body), "bob name n", 1);
        assert_violations(&on_bob(body), "bob age a", 1);
        for report in reports(&on_bob(body), "bob knows eve") {
            assert_eq!(report.violation_count(), 2, "{body}");
            for violation in report.violations() {
                assert_eq!(violation.source_constraint_component.as_str(), component);
            }
        }
    }
    assert_violations(&on_bob("sh:not ex:Named, ex:Aged"), "bob age a", 1);
}

/// The property shapes of a property shape apply to the values of its path.
#[test]
fn a_property_shape_inside_a_property_shape_applies_to_the_values() {
    let shapes = on_bob(
        "sh:property [ sh:path ex:knows ;
            sh:property [ sh:path ex:name ; sh:minCount 1 ;
                sh:property [ sh:path ex:part ; sh:minCount 1 ] ] ]",
    );
    assert_violations(&shapes, "bob age a", 0);
    assert_violations(&shapes, "bob knows eve, bob knows kim", 2);
    assert_violations(&shapes, "bob knows eve, eve name n", 1);
    assert_violations(&shapes, "bob knows eve, eve name n, n part p", 0);
}

#[test]
fn a_property_shape_that_contains_itself_ends() {
    let shapes = format!(
        "{} ex:Knows a sh:PropertyShape ; sh:path ex:knows ; sh:minCount 1 ; sh:property ex:Knows .",
        on_bob("sh:property ex:Knows")
    );
    assert_violations(&shapes, "bob knows eve, eve knows bob", 0);
    assert_violations(&shapes, "bob knows eve, eve knows kim", 1);
}

#[test]
fn qualified_value_shapes_are_counted() {
    let shapes = on_bob(
        "sh:property [ sh:path ex:knows ; sh:qualifiedValueShape ex:Named ;
            sh:qualifiedMinCount 1 ; sh:qualifiedMaxCount 1 ]",
    );
    assert_violations(&shapes, "bob knows eve", 1);
    assert_violations(&shapes, "bob knows eve, eve name n", 0);
    assert_violations(
        &shapes,
        "bob knows eve, eve name n, bob knows kim, kim name n",
        1,
    );
}

/// With `sh:qualifiedValueShapesDisjoint`, somebody who is both named and aged
/// counts for neither of the two.
#[test]
fn disjoint_qualified_value_shapes_do_not_share_values() {
    let shapes = |disjoint: &str| {
        let property = |shape: &str| {
            format!(
                "sh:property [ sh:path ex:knows ; sh:qualifiedValueShape {shape} ;
                    sh:qualifiedMinCount 1 {disjoint} ]"
            )
        };
        on_bob(&format!(
            "{} ; {}",
            property("ex:Named"),
            property("ex:Aged")
        ))
    };
    let both = "bob knows eve, eve name n, eve age a";
    assert_violations(&shapes(""), both, 0);
    assert_violations(&shapes("; sh:qualifiedValueShapesDisjoint true"), both, 2);
}

/// Constraints that used to be read on named shapes only.
#[test]
fn a_property_shape_in_place_has_the_constraints_of_a_named_one() {
    let shapes = on_bob("sh:property [ sh:path ex:name ; sh:equals ex:alias ]");
    assert_violations(&shapes, "bob name n, bob alias n", 0);
    assert!(reports(&shapes, "bob name n, bob alias m")
        .iter()
        .all(|report| !report.conforms()));
    let off = on_bob("sh:property [ sh:path ex:name ; sh:minCount 1 ; sh:deactivated true ]");
    assert_violations(&off, "bob knows eve", 0);
}

#[test]
fn a_closed_shape_allows_only_its_own_and_the_ignored_properties() {
    let shapes = on_bob(
        "sh:closed true ; sh:ignoredProperties ( ex:note ) ;
            sh:property [ sh:path ex:name ]",
    );
    assert_violations(&shapes, "bob name n, bob note x", 0);
    assert_violations(&shapes, "bob name n, bob age a", 1);
    let open = on_bob("sh:closed false ; sh:property [ sh:path ex:name ]");
    assert_violations(&open, "bob age a", 0);
}

/// A shape that is only known by being referred to is found. One that the graph
/// says nothing about is an error and not a pass.
#[test]
fn a_reference_is_resolved_or_reported() {
    let literal = format!(
        "{} ex:Lit sh:nodeKind sh:Literal .",
        on_bob("sh:node ex:Lit")
    );
    assert_violations(&literal, "bob name n", 1);

    let store = ConcreteStore::new().expect("store");
    let result = load(&on_bob("sh:node ex:Missing")).validate_store(&store, None);
    let message = result.expect_err("the shape is missing").to_string();
    assert!(message.contains("Missing"), "{message}");
}
