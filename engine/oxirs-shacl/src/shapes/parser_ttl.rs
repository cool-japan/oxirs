#![allow(dead_code)]

use std::collections::{HashMap, HashSet};

use oxirs_core::{
    graph::Graph,
    model::{BlankNode, GraphName, NamedNode, Object, Predicate, Subject, Term},
    Store,
};

use crate::{
    constraints::{
        logical_constraints::{AndConstraint, NotConstraint, OrConstraint, XoneConstraint},
        shape_constraints::{ClosedConstraint, NodeConstraint, QualifiedValueShapeConstraint},
        Constraint,
    },
    targets::Target,
    Result, ShaclError, Shape, ShapeId, ShapeType, SHACL_VOCAB,
};

use super::parser_shaclc::{
    determine_shape_type, find_shape_iris, get_boolean_object, get_integer_object,
    get_named_node_object, get_string_object, get_string_with_language,
    parse_constraints_from_graph, parse_property_path_object, parse_rdf_list_as_terms,
    parse_rdf_list_to_terms, parse_severity,
};
use super::types::{ShapeParsingConfig, ShapeParsingStats};

/// SHACL shape parser for extracting shapes from RDF data
#[derive(Debug)]
pub struct ShapeParser {
    shape_cache: HashMap<String, Shape>,
    strict_mode: bool,
    max_depth: usize,
    stats: ShapeParsingStats,
    /// Shapes written as blank nodes, and the identifier each was given.
    inline_shapes: Vec<Shape>,
    inline_shape_ids: HashMap<BlankNode, ShapeId>,
    blank_node_counter: usize,
}

impl ShapeParser {
    pub fn new() -> Self {
        Self {
            shape_cache: HashMap::new(),
            strict_mode: false,
            max_depth: 50,
            stats: ShapeParsingStats::new(),
            inline_shapes: Vec::new(),
            inline_shape_ids: HashMap::new(),
            blank_node_counter: 0,
        }
    }

    pub fn new_strict() -> Self {
        let mut parser = Self::new();
        parser.strict_mode = true;
        parser
    }

    pub fn with_max_depth(mut self, max_depth: usize) -> Self {
        self.max_depth = max_depth;
        self
    }

    pub fn with_strict_mode(mut self, strict: bool) -> Self {
        self.strict_mode = strict;
        self
    }

    pub fn with_config(mut self, config: ShapeParsingConfig) -> Self {
        self.max_depth = config.max_depth;
        self.strict_mode = config.strict_mode;
        self
    }

    pub fn parse_shapes_from_store(
        &mut self,
        store: &dyn Store,
        graph_name: Option<&str>,
    ) -> Result<Vec<Shape>> {
        let start_time = std::time::Instant::now();

        // Materialize the (optionally graph-scoped) store contents into an in-memory
        // RDF graph and reuse the fully-implemented graph-based shape discovery and
        // parsing path. This finds shapes by rdf:type sh:NodeShape/sh:PropertyShape as
        // well as subjects bearing sh:targetClass/targetNode/targetObjectsOf/
        // targetSubjectsOf/sh:property/sh:path and other shape-defining predicates.
        let graph = self.build_graph_from_store(store, graph_name)?;
        let triple_count = graph.len();

        let shapes = self.parse_shapes_from_graph(&graph)?;

        // A validation library that silently loads zero shapes from a non-empty graph
        // would make every subsequent validation trivially "conform" (a false negative).
        // Surface this loudly so callers cannot proceed unaware.
        if shapes.is_empty() && triple_count > 0 {
            tracing::warn!(
                "Loaded 0 SHACL shapes from a non-empty graph ({} triples): no \
                 sh:NodeShape/sh:PropertyShape declarations nor target/constraint-bearing \
                 subjects were discovered",
                triple_count
            );
        }

        let elapsed = start_time.elapsed();
        self.stats.parsing_time += elapsed;

        tracing::info!(
            "Parsed {} shapes from store in {:?} (total shapes parsed: {})",
            shapes.len(),
            elapsed,
            self.stats.total_shapes_parsed
        );

        Ok(shapes)
    }

    /// Build an in-memory [`Graph`] from a [`Store`], optionally scoped to a single
    /// named graph. Returns an error if the store cannot be read.
    fn build_graph_from_store(&self, store: &dyn Store, graph_name: Option<&str>) -> Result<Graph> {
        let quads = match graph_name {
            Some(name) => {
                let named = NamedNode::new(name).map_err(|e| {
                    ShaclError::ShapeParsing(format!("Invalid graph name IRI {name}: {e}"))
                })?;
                let gn = GraphName::NamedNode(named);
                store.find_quads(None, None, None, Some(&gn)).map_err(|e| {
                    ShaclError::ShapeParsing(format!(
                        "Failed to read quads from store graph {name}: {e}"
                    ))
                })?
            }
            None => store.quads().map_err(|e| {
                ShaclError::ShapeParsing(format!("Failed to read quads from store: {e}"))
            })?,
        };

        let mut graph = Graph::new();
        for quad in quads {
            graph.insert(quad.to_triple());
        }
        Ok(graph)
    }

    pub fn parse_shapes_from_rdf(
        &mut self,
        rdf_data: &str,
        format: &str,
        _base_iri: Option<&str>,
    ) -> Result<Vec<Shape>> {
        if format.to_lowercase() != "turtle" && format.to_lowercase() != "ttl" {
            return Err(ShaclError::ShapeParsing(format!(
                "RDF parsing currently only supports Turtle format, got: {format}"
            )));
        }

        use oxirs_core::format::TurtleParser;

        let parser = TurtleParser::new();
        tracing::debug!("Parsing Turtle data:\n{}", rdf_data);
        let triples = parser.parse_slice(rdf_data.as_bytes()).map_err(|e| {
            tracing::error!("Turtle parsing failed: {}", e);
            ShaclError::ShapeParsing(format!("Failed to parse Turtle data: {e}"))
        })?;
        tracing::debug!("Parsed {} triples", triples.len());

        let mut graph = Graph::new();
        for triple in triples {
            graph.insert(triple);
        }

        self.parse_shapes_from_graph(&graph)
    }

    pub fn parse_shapes_from_graph(&mut self, graph: &Graph) -> Result<Vec<Shape>> {
        self.inline_shapes.clear();
        self.inline_shape_ids.clear();
        // A shape kept from another graph may differ, and its inline shapes
        // would be missing from the result.
        self.shape_cache.clear();

        let mut shapes = Vec::new();
        let mut visited = HashSet::new();

        let shape_iris = find_shape_iris(graph)?;

        for shape_iri in shape_iris {
            if !visited.contains(&shape_iri) {
                let shape = self.parse_shape(graph, &shape_iri, &mut visited, 0)?;
                shapes.push(shape);
            }
        }

        shapes.append(&mut self.inline_shapes);

        Ok(shapes)
    }

    fn parse_shape(
        &mut self,
        graph: &Graph,
        shape_iri: &str,
        visited: &mut HashSet<String>,
        depth: usize,
    ) -> Result<Shape> {
        if depth > self.max_depth {
            return Err(ShaclError::ShapeParsing(format!(
                "Maximum parsing depth {} exceeded for shape {}",
                self.max_depth, shape_iri
            )));
        }

        visited.insert(shape_iri.to_string());

        if let Some(cached_shape) = self.shape_cache.get(shape_iri) {
            return Ok(cached_shape.clone());
        }

        let shape_node = NamedNode::new(shape_iri)
            .map_err(|e| ShaclError::ShapeParsing(format!("Invalid shape IRI {shape_iri}: {e}")))?;

        let subject = Subject::NamedNode(shape_node.clone());
        let shape_type = determine_shape_type(graph, &subject)?;

        let mut shape = Shape::new(ShapeId::new(shape_iri), shape_type);

        self.parse_targets_from_graph(graph, &shape_node, &mut shape)?;
        self.parse_shape_body(graph, &subject, shape_iri, &mut shape, depth)?;

        if self.shape_cache.len() < 1000 {
            self.shape_cache
                .insert(shape_iri.to_string(), shape.clone());
        }

        Ok(shape)
    }

    pub fn stats(&self) -> &ShapeParsingStats {
        &self.stats
    }

    pub fn clear_cache(&mut self) {
        self.shape_cache.clear();
    }

    pub fn cache_size(&self) -> usize {
        self.shape_cache.len()
    }

    /// Parse everything but the targets of a shape, which is the same whether the
    /// shape is an IRI or a blank node. `base` names its inline shapes.
    fn parse_shape_body(
        &mut self,
        graph: &Graph,
        subject: &Subject,
        base: &str,
        shape: &mut Shape,
        depth: usize,
    ) -> Result<()> {
        if shape.is_property_shape() {
            let path = Predicate::NamedNode(SHACL_VOCAB.path.clone());
            if let Some(triple) = graph
                .query_triples(Some(subject), Some(&path), None)
                .into_iter()
                .next()
            {
                shape.path = Some(parse_property_path_object(graph, triple.object())?);
            }
        }
        parse_constraints_from_graph(graph, subject, shape)?;
        self.parse_shape_references(graph, subject, base, shape, depth)?;
        self.parse_property_shapes_from_graph(graph, subject, base, shape, depth)?;
        parse_closed(graph, subject, shape)?;
        let sparql = Predicate::NamedNode(SHACL_VOCAB.sparql.clone());
        if !graph
            .query_triples(Some(subject), Some(&sparql), None)
            .is_empty()
        {
            tracing::warn!(
                "Shape {} has a sh:sparql constraint, which is not read from RDF and not checked",
                shape.id.as_str()
            );
        }
        self.parse_shape_metadata_from_graph(graph, subject, shape)
    }

    /// Parse the constraints that refer to other shapes. A shape may have several
    /// of each, and all of them apply.
    fn parse_shape_references(
        &mut self,
        graph: &Graph,
        subject: &Subject,
        base: &str,
        shape: &mut Shape,
        depth: usize,
    ) -> Result<()> {
        let objects = |predicate: &NamedNode| -> Vec<Object> {
            let predicate = Predicate::NamedNode(predicate.clone());
            graph
                .query_triples(Some(subject), Some(&predicate), None)
                .into_iter()
                .map(|triple| triple.object().clone())
                .collect()
        };

        for object in objects(&SHACL_VOCAB.node) {
            let id = self.shape_reference(graph, &Term::from(object), base, depth)?;
            shape.add_further_constraint(Constraint::Node(NodeConstraint::new(id)));
        }
        for object in objects(&SHACL_VOCAB.not) {
            let id = self.shape_reference(graph, &Term::from(object), base, depth)?;
            shape.add_further_constraint(Constraint::Not(NotConstraint::new(id)));
        }

        type Build = fn(Vec<ShapeId>) -> Constraint;
        let lists: [(&NamedNode, Build); 3] = [
            (&SHACL_VOCAB.and, |ids| {
                Constraint::And(AndConstraint::new(ids))
            }),
            (&SHACL_VOCAB.or, |ids| {
                Constraint::Or(OrConstraint::new(ids))
            }),
            (&SHACL_VOCAB.xone, |ids| {
                Constraint::Xone(XoneConstraint::new(ids))
            }),
        ];
        for (predicate, build) in lists {
            for object in objects(predicate) {
                let ids = parse_rdf_list_to_terms(graph, &object)?
                    .iter()
                    .map(|member| self.shape_reference(graph, member, base, depth))
                    .collect::<Result<Vec<_>>>()?;
                shape.add_further_constraint(build(ids));
            }
        }

        let qualified = objects(&SHACL_VOCAB.qualified_value_shape);
        if !qualified.is_empty() {
            let count = |predicate: &NamedNode| -> Result<Option<u32>> {
                get_integer_object(graph, subject, predicate)?
                    .map(|count| {
                        u32::try_from(count).map_err(|_| {
                            ShaclError::ShapeParsing(format!(
                                "{} of shape {base} is out of range: {count}",
                                predicate.as_str()
                            ))
                        })
                    })
                    .transpose()
            };
            let min = count(&SHACL_VOCAB.qualified_min_count)?;
            let max = count(&SHACL_VOCAB.qualified_max_count)?;
            let disjoint =
                get_boolean_object(graph, subject, &SHACL_VOCAB.qualified_value_shapes_disjoint)?
                    .unwrap_or(false);
            for object in qualified {
                let id = self.shape_reference(graph, &Term::from(object), base, depth)?;
                let mut constraint = QualifiedValueShapeConstraint::new(id)
                    .with_qualified_value_shapes_disjoint(disjoint);
                constraint.qualified_min_count = min;
                constraint.qualified_max_count = max;
                shape.add_further_constraint(Constraint::QualifiedValueShape(constraint));
            }
        }
        Ok(())
    }

    /// The identifier of the shape a term stands for.
    fn shape_reference(
        &mut self,
        graph: &Graph,
        term: &Term,
        base: &str,
        depth: usize,
    ) -> Result<ShapeId> {
        match term {
            Term::NamedNode(node) => Ok(ShapeId::new(node.as_str())),
            Term::BlankNode(node) => self.parse_inline_shape(graph, node, base, depth),
            _ => Err(ShaclError::ShapeParsing(format!(
                "shape {base} refers to {term}, which cannot be a shape"
            ))),
        }
    }

    /// Parse a shape written as a blank node, once, and return its identifier.
    fn parse_inline_shape(
        &mut self,
        graph: &Graph,
        blank_node: &BlankNode,
        base: &str,
        depth: usize,
    ) -> Result<ShapeId> {
        if let Some(id) = self.inline_shape_ids.get(blank_node) {
            return Ok(id.clone());
        }
        if depth >= self.max_depth {
            return Err(ShaclError::ShapeParsing(format!(
                "Maximum parsing depth {} exceeded for an inline shape of {base}",
                self.max_depth
            )));
        }

        let subject = Subject::BlankNode(blank_node.clone());
        let shape_type = determine_shape_type(graph, &subject)?;
        let kind = match shape_type {
            ShapeType::PropertyShape => "property",
            ShapeType::NodeShape => "shape",
        };
        let id = ShapeId::new(format!("{base}#_{kind}_{}", self.blank_node_counter));
        self.blank_node_counter += 1;
        // Known before its body is parsed, because blank nodes can form a circle.
        self.inline_shape_ids.insert(blank_node.clone(), id.clone());

        let mut shape = Shape::new(id.clone(), shape_type);
        self.parse_shape_body(graph, &subject, base, &mut shape, depth + 1)?;
        self.inline_shapes.push(shape);
        Ok(id)
    }

    fn parse_targets_from_graph(
        &self,
        graph: &Graph,
        shape_node: &NamedNode,
        shape: &mut Shape,
    ) -> Result<()> {
        let shape_subject = Subject::NamedNode(shape_node.clone());

        if let Some(target_class) =
            get_named_node_object(graph, &shape_subject, &SHACL_VOCAB.target_class)?
        {
            shape.add_target(Target::Class(target_class));
        }

        let target_node_triples = graph.query_triples(
            Some(&shape_subject),
            Some(&Predicate::NamedNode(SHACL_VOCAB.target_node.clone())),
            None,
        );
        for triple in target_node_triples {
            let target_term = match triple.object() {
                Object::NamedNode(node) => Term::NamedNode(node.clone()),
                Object::BlankNode(node) => Term::BlankNode(node.clone()),
                Object::Literal(lit) => Term::Literal(lit.clone()),
                Object::Variable(_) | Object::QuotedTriple(_) => continue,
            };
            shape.add_target(Target::Node(target_term));
        }

        if let Some(target_objects_of) =
            get_named_node_object(graph, &shape_subject, &SHACL_VOCAB.target_objects_of)?
        {
            shape.add_target(Target::ObjectsOf(target_objects_of));
        }

        if let Some(target_subjects_of) =
            get_named_node_object(graph, &shape_subject, &SHACL_VOCAB.target_subjects_of)?
        {
            shape.add_target(Target::SubjectsOf(target_subjects_of));
        }

        // SHACL-AF SPARQL target types / functions are recognised but not yet
        // dispatched by the validation engine. Rather than silently dropping
        // such a target (which would leave the shape matching no focus nodes and
        // report spurious conformance), fail loud so authors know the construct
        // is not applied.
        self.reject_unsupported_af_targets(graph, &shape_subject)?;

        Ok(())
    }

    /// Fail loud on SHACL-AF constructs that are parsed-but-not-wired:
    /// `sh:SPARQLTargetType` parameterized targets, `sh:SPARQLAskValidator`
    /// custom validators, and `sh:function` references. See sparql_af/* — those
    /// subsystems exist as standalone APIs but are not reachable from the shape
    /// validation pipeline, so applying them here would be a silent no-op.
    fn reject_unsupported_af_targets(&self, graph: &Graph, shape_subject: &Subject) -> Result<()> {
        const RDF_TYPE: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type";
        const SH_SPARQL_TARGET_TYPE: &str = "http://www.w3.org/ns/shacl#SPARQLTargetType";
        const SH_SPARQL_ASK_VALIDATOR: &str = "http://www.w3.org/ns/shacl#SPARQLAskValidator";
        const SH_FUNCTION: &str = "http://www.w3.org/ns/shacl#function";

        let rdf_type_pred = Predicate::NamedNode(
            NamedNode::new(RDF_TYPE)
                .map_err(|e| ShaclError::ShapeParsing(format!("Invalid rdf:type IRI: {e}")))?,
        );

        let is_unsupported_type = |iri: &str| -> Option<&'static str> {
            if iri == SH_SPARQL_TARGET_TYPE {
                Some("sh:SPARQLTargetType (parameterized SPARQL target)")
            } else if iri == SH_SPARQL_ASK_VALIDATOR {
                Some("sh:SPARQLAskValidator (custom ASK validator)")
            } else {
                None
            }
        };

        // (a) sh:target whose object is typed as an unsupported AF construct.
        let target_triples = graph.query_triples(
            Some(shape_subject),
            Some(&Predicate::NamedNode(SHACL_VOCAB.target.clone())),
            None,
        );
        for triple in target_triples {
            let target_subject = match triple.object() {
                Object::NamedNode(n) => Subject::NamedNode(n.clone()),
                Object::BlankNode(b) => Subject::BlankNode(b.clone()),
                _ => continue,
            };
            let type_triples =
                graph.query_triples(Some(&target_subject), Some(&rdf_type_pred), None);
            for t in type_triples {
                if let Object::NamedNode(tn) = t.object() {
                    if let Some(kind) = is_unsupported_type(tn.as_str()) {
                        return Err(ShaclError::UnsupportedOperation(format!(
                            "SHACL-AF target construct {kind} is recognised but not wired into \
                             the validation engine; it cannot be applied. Use sh:targetClass/\
                             sh:targetNode/sh:targetSubjectsOf/sh:targetObjectsOf instead."
                        )));
                    }
                }
            }
        }

        // (b) The shape node itself typed as an unsupported AF construct.
        let self_types = graph.query_triples(Some(shape_subject), Some(&rdf_type_pred), None);
        for t in self_types {
            if let Object::NamedNode(tn) = t.object() {
                if let Some(kind) = is_unsupported_type(tn.as_str()) {
                    return Err(ShaclError::UnsupportedOperation(format!(
                        "SHACL-AF construct {kind} is recognised but not wired into the \
                         validation engine and cannot be applied."
                    )));
                }
            }
        }

        // (c) sh:function references on the shape.
        let func_pred = Predicate::NamedNode(
            NamedNode::new(SH_FUNCTION)
                .map_err(|e| ShaclError::ShapeParsing(format!("Invalid sh:function IRI: {e}")))?,
        );
        if !graph
            .query_triples(Some(shape_subject), Some(&func_pred), None)
            .is_empty()
        {
            return Err(ShaclError::UnsupportedOperation(
                "SHACL-AF sh:function references are recognised but not wired into the \
                 validation engine and cannot be applied."
                    .to_string(),
            ));
        }

        Ok(())
    }

    fn parse_shape_metadata_from_graph(
        &self,
        graph: &Graph,
        shape_subject: &Subject,
        shape: &mut Shape,
    ) -> Result<()> {
        if let Some(label) = get_string_object(graph, shape_subject, &SHACL_VOCAB.label)? {
            shape.label = Some(label);
        }

        if let Some(description) =
            get_string_object(graph, shape_subject, &SHACL_VOCAB.description)?
        {
            shape.description = Some(description);
        }

        if let Some(order) = get_integer_object(graph, shape_subject, &SHACL_VOCAB.order)? {
            shape.order = Some(order as i32);
        }

        if let Some(deactivated) =
            get_boolean_object(graph, shape_subject, &SHACL_VOCAB.deactivated)?
        {
            shape.deactivated = deactivated;
        }

        if let Some((message, lang_tag)) =
            get_string_with_language(graph, shape_subject, &SHACL_VOCAB.message)?
        {
            shape.messages.insert(lang_tag, message);
        }

        if let Some(severity_iri) =
            get_named_node_object(graph, shape_subject, &SHACL_VOCAB.severity)?
        {
            shape.severity = parse_severity(&severity_iri)?;
        }

        Ok(())
    }

    fn parse_property_shapes_from_graph(
        &mut self,
        graph: &Graph,
        subject: &Subject,
        base: &str,
        parent_shape: &mut Shape,
        depth: usize,
    ) -> Result<()> {
        let property = Predicate::NamedNode(SHACL_VOCAB.property.clone());
        for triple in graph.query_triples(Some(subject), Some(&property), None) {
            let id = match triple.object() {
                Object::BlankNode(blank_node) => {
                    let path = Predicate::NamedNode(SHACL_VOCAB.path.clone());
                    let blank_subject = Subject::BlankNode(blank_node.clone());
                    if graph
                        .query_triples(Some(&blank_subject), Some(&path), None)
                        .is_empty()
                    {
                        return Err(ShaclError::ShapeParsing(format!(
                            "A property shape of {base} is missing sh:path"
                        )));
                    }
                    self.parse_inline_shape(graph, blank_node, base, depth)?
                }
                Object::NamedNode(node) => ShapeId::new(node.as_str()),
                _ => {
                    tracing::warn!("Unexpected object type for sh:property");
                    continue;
                }
            };
            parent_shape.property_shapes.push(id);
        }
        Ok(())
    }
}

/// Parse `sh:closed`: only the properties with a property shape on this shape, and
/// those in `sh:ignoredProperties`, are allowed.
fn parse_closed(graph: &Graph, subject: &Subject, shape: &mut Shape) -> Result<()> {
    if get_boolean_object(graph, subject, &SHACL_VOCAB.closed)? != Some(true) {
        return Ok(());
    }
    let property = Predicate::NamedNode(SHACL_VOCAB.property.clone());
    let path = Predicate::NamedNode(SHACL_VOCAB.path.clone());
    let mut allowed = Vec::new();
    for triple in graph.query_triples(Some(subject), Some(&property), None) {
        let property_shape = match triple.object() {
            Object::NamedNode(node) => Subject::NamedNode(node.clone()),
            Object::BlankNode(node) => Subject::BlankNode(node.clone()),
            _ => continue,
        };
        for triple in graph.query_triples(Some(&property_shape), Some(&path), None) {
            if let Object::NamedNode(node) = triple.object() {
                allowed.push(Term::NamedNode(node.clone()));
            }
        }
    }
    let mut constraint = ClosedConstraint::new(allowed);
    constraint.ignore_properties =
        parse_rdf_list_as_terms(graph, subject, &SHACL_VOCAB.ignored_properties)?;
    shape.add_further_constraint(Constraint::Closed(constraint));
    Ok(())
}

impl Default for ShapeParser {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod af_target_tests {
    use super::*;
    use oxirs_core::model::Quad;
    use oxirs_core::ConcreteStore;

    fn quad(s: &str, p: &str, o: &str) -> Quad {
        Quad::new(
            Subject::NamedNode(NamedNode::new(s).expect("s")),
            Predicate::NamedNode(NamedNode::new(p).expect("p")),
            Object::NamedNode(NamedNode::new(o).expect("o")),
            GraphName::DefaultGraph,
        )
    }

    const RDF_TYPE: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type";
    const SH_NODE_SHAPE: &str = "http://www.w3.org/ns/shacl#NodeShape";
    const SH_TARGET: &str = "http://www.w3.org/ns/shacl#target";
    const SH_SPARQL_TARGET_TYPE: &str = "http://www.w3.org/ns/shacl#SPARQLTargetType";

    #[test]
    fn regression_sparql_target_type_fails_loud() {
        let store = ConcreteStore::new().expect("store");
        store
            .insert_quad(quad("http://ex/Shape", RDF_TYPE, SH_NODE_SHAPE))
            .expect("insert");
        store
            .insert_quad(quad("http://ex/Shape", SH_TARGET, "http://ex/MyTarget"))
            .expect("insert");
        store
            .insert_quad(quad("http://ex/MyTarget", RDF_TYPE, SH_SPARQL_TARGET_TYPE))
            .expect("insert");

        let mut parser = ShapeParser::new();
        let result = parser.parse_shapes_from_store(&store, None);
        assert!(
            matches!(result, Err(ShaclError::UnsupportedOperation(_))),
            "sh:SPARQLTargetType must fail loud, not be silently dropped; got {result:?}"
        );
    }

    #[test]
    fn regression_sh_function_fails_loud() {
        let store = ConcreteStore::new().expect("store");
        store
            .insert_quad(quad("http://ex/Shape", RDF_TYPE, SH_NODE_SHAPE))
            .expect("insert");
        store
            .insert_quad(quad(
                "http://ex/Shape",
                "http://www.w3.org/ns/shacl#function",
                "http://ex/myFunc",
            ))
            .expect("insert");

        let mut parser = ShapeParser::new();
        let result = parser.parse_shapes_from_store(&store, None);
        assert!(
            matches!(result, Err(ShaclError::UnsupportedOperation(_))),
            "sh:function must fail loud; got {result:?}"
        );
    }
}
