//! A shape that another shape refers to is checked in full: its property shapes
//! and its own references count, and not only the constraints on the node.

use oxirs_core::model::{GraphName, NamedNode, Quad, Term};
use oxirs_core::ConcreteStore;
use oxirs_shacl::constraints::{
    AndConstraint, MinCountConstraint, NodeConstraint, NodeKind, NodeKindConstraint, NotConstraint,
    OrConstraint, QualifiedValueShapeConstraint, XoneConstraint,
};
use oxirs_shacl::{
    Constraint, PropertyPath, Result, Shape, ShapeId, Target, ValidationReport, Validator,
};

fn iri(name: &str) -> NamedNode {
    NamedNode::new(format!("http://example.org/{name}")).expect("valid IRI")
}

fn id(name: &str) -> ShapeId {
    ShapeId::new(iri(name).as_str())
}

fn with(mut shape: Shape, constraint: Constraint) -> Shape {
    shape.add_constraint(constraint.component_id(), constraint);
    shape
}

/// A property shape on `path` with one constraint.
fn property(name: &str, path: &str, constraint: Constraint) -> Shape {
    with(
        Shape::property_shape(id(name), PropertyPath::Predicate(iri(path))),
        constraint,
    )
}

fn node(name: &str, properties: &[&str]) -> Shape {
    let mut shape = Shape::node_shape(id(name));
    shape.property_shapes = properties.iter().map(|p| id(p)).collect();
    shape
}

fn targeted(mut shape: Shape, node: &str) -> Shape {
    shape.add_target(Target::node(Term::NamedNode(iri(node))));
    shape
}

fn min_count_one() -> Constraint {
    Constraint::MinCount(MinCountConstraint { min_count: 1 })
}

fn validate(
    shapes: impl IntoIterator<Item = Shape>,
    triples: &[(&str, &str, &str)],
) -> Result<ValidationReport> {
    let mut validator = Validator::new();
    for shape in shapes {
        validator.add_shape(shape).expect("shape is accepted");
    }
    let store = ConcreteStore::new().expect("store");
    for (s, p, o) in triples {
        store
            .insert_quad(Quad::new(iri(s), iri(p), iri(o), GraphName::DefaultGraph))
            .expect("insert");
    }
    validator.validate_store(&store, None)
}

/// `Named` requires a name by way of a property shape, and `Indirect` refers to
/// `Named`. `Literal` holds for no node here.
fn referenced() -> Vec<Shape> {
    vec![
        property("NameProperty", "name", min_count_one()),
        node("Named", &["NameProperty"]),
        with(
            node("Indirect", &[]),
            Constraint::Node(NodeConstraint::new(id("Named"))),
        ),
        with(
            node("Literal", &[]),
            Constraint::NodeKind(NodeKindConstraint {
                node_kind: NodeKind::Literal,
            }),
        ),
    ]
}

const NAMELESS: &[(&str, &str, &str)] = &[("bob", "knows", "eve")];
const NAMED: &[(&str, &str, &str)] = &[("bob", "knows", "eve"), ("bob", "name", "n")];

#[test]
fn a_referenced_shape_applies_its_property_shapes() {
    let cases = [
        (Constraint::Node(NodeConstraint::new(id("Named"))), true),
        (Constraint::Node(NodeConstraint::new(id("Indirect"))), true),
        (Constraint::Not(NotConstraint::new(id("Named"))), false),
        (Constraint::Not(NotConstraint::new(id("Indirect"))), false),
        (
            Constraint::And(AndConstraint::new(vec![id("Named"), id("Indirect")])),
            true,
        ),
        (
            Constraint::Or(OrConstraint::new(vec![id("Named"), id("Indirect")])),
            true,
        ),
        (
            Constraint::Xone(XoneConstraint::new(vec![id("Named"), id("Literal")])),
            true,
        ),
    ];
    for (constraint, holds_when_named) in cases {
        let conforms = |triples| {
            let shape = with(targeted(node("S", &[]), "bob"), constraint.clone());
            validate(referenced().into_iter().chain([shape]), triples)
                .expect("validation runs")
                .conforms()
        };
        assert_eq!(conforms(NAMED), holds_when_named, "{constraint:?}, named");
        assert_eq!(
            conforms(NAMELESS),
            !holds_when_named,
            "{constraint:?}, nameless"
        );
    }
}

#[test]
fn a_qualified_value_shape_applies_its_property_shapes() {
    let conforms = |triples| {
        let shape = targeted(
            property(
                "S",
                "knows",
                Constraint::QualifiedValueShape(
                    QualifiedValueShapeConstraint::new(id("Named")).with_qualified_min_count(1),
                ),
            ),
            "bob",
        );
        validate(referenced().into_iter().chain([shape]), triples)
            .expect("validation runs")
            .conforms()
    };
    assert!(!conforms(NAMELESS));
    assert!(conforms(&[("bob", "knows", "eve"), ("eve", "name", "n")]));
}

/// A person has a name and knows only such persons.
fn recursive() -> [Shape; 3] {
    [
        targeted(node("Person", &["NameProperty", "KnowsProperty"]), "n0"),
        property("NameProperty", "name", min_count_one()),
        property(
            "KnowsProperty",
            "knows",
            Constraint::Node(NodeConstraint::new(id("Person"))),
        ),
    ]
}

#[test]
fn a_recursive_shape_ends_on_a_circle_and_still_finds_the_violation() {
    let mut triples = vec![
        ("n0", "knows", "n1"),
        ("n1", "knows", "n0"),
        ("n0", "name", "x"),
    ];
    let conforms = |triples: &[_]| {
        validate(recursive(), triples)
            .expect("validation runs")
            .conforms()
    };
    assert!(!conforms(&triples), "n1 has no name");
    triples.push(("n1", "name", "x"));
    assert!(conforms(&triples));
}

/// Nodes `n0` to `n{count - 1}`, all with a name except those in `nameless`.
fn people(count: usize, nameless: &[usize]) -> Vec<(String, String)> {
    (0..count)
        .filter(|i| !nameless.contains(i))
        .map(|i| (format!("n{i}"), "x".to_string()))
        .collect()
}

fn validate_people(
    names: &[(String, String)],
    knows: &[(String, String)],
) -> Result<ValidationReport> {
    let mut triples: Vec<(&str, &str, &str)> = Vec::new();
    triples.extend(names.iter().map(|(s, o)| (s.as_str(), "name", o.as_str())));
    triples.extend(knows.iter().map(|(s, o)| (s.as_str(), "knows", o.as_str())));
    validate(recursive(), &triples)
}

fn chain(length: usize) -> Vec<(String, String)> {
    (0..length)
        .map(|i| (format!("n{i}"), format!("n{}", i + 1)))
        .collect()
}

/// A chain of references may be longer than one thread's stack allows.
#[test]
fn the_end_of_a_long_chain_of_references_is_checked() {
    let run = |nameless: &[usize]| {
        validate_people(&people(401, nameless), &chain(400))
            .expect("validation runs")
            .conforms()
    };
    assert!(run(&[]));
    assert!(!run(&[400]), "the last person has no name");
}

/// Beyond the limit there is an error, and no stack overflow and no verdict.
#[test]
fn an_endless_chain_of_references_is_an_error() {
    assert!(validate_people(&people(6001, &[]), &chain(6000)).is_err());
}

/// Everybody knows everybody. Checking each way through the graph by itself
/// would take longer than the age of the universe.
#[test]
fn a_dense_graph_is_checked_once_per_node() {
    let everybody: Vec<(String, String)> = (0..25)
        .flat_map(|i| (0..25).map(move |j| (i, j)))
        .filter(|(i, j)| i != j)
        .map(|(i, j)| (format!("n{i}"), format!("n{j}")))
        .collect();
    let run = |nameless: &[usize]| {
        validate_people(&people(25, nameless), &everybody)
            .expect("validation runs")
            .conforms()
    };
    assert!(run(&[]));
    for nameless in [1, 12, 24] {
        assert!(!run(&[nameless]), "n{nameless} has no name");
    }
}
