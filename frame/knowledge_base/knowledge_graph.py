"""
This module implements the KnowledgeGraph class for representing mathematical knowledge.

The knowledge graph is a directed graph where:
- Nodes represent mathematical entities (concepts, conjectures, theorems)
- Edges represent relationships between entities (e.g., construction, implication)
"""

from datetime import datetime
from enum import Enum, auto
from typing import List, Optional, Set, Dict, Any, Tuple, Union
import networkx as nx
from dataclasses import dataclass
from graphviz import Digraph
import os
import json
import pickle
import dill
import logging

from frame.knowledge_base.entities import (
    Entity, Concept, Conjecture, Theorem, Example
)
from frame.productions.base import ProductionRule
from frame.provers.base_prover import ProofResult
from frame.provers.proof import Proof

logger = logging.getLogger(__name__)

class NodeType(Enum):
    CONCEPT = "concept"
    CONJECTURE = "conjecture"
    THEOREM = "theorem"


class RelationType(Enum):
    """Types of relationships between entities in the knowledge graph.

    Note(George; 2/18): Currently only implementing the core relationships needed.
    Future expansion should include more relationship types for:
    - Logical relationships (e.g., IMPLIES, IMPLIED_BY, CONTRADICTS)
    - Structural relationships (e.g., SPECIALIZATION_OF, GENERALIZATION_OF, ANALOGOUS_TO, DUAL_OF)
    """

    # Construction relationships
    USED_IN_CONSTRUCTION = auto()  # Entity was used to construct another entity
    CONSTRUCTED_FROM = auto()  # Entity was constructed using another entity


@dataclass
class ConstructionStep:
    """Records how an entity was constructed within the graph."""

    rule: ProductionRule
    input_node_ids: List[str]  # References to other nodes in the graph
    parameters: Dict[str, Any]
    timestamp: datetime


class KnowledgeGraph(nx.DiGraph):
    """A directed graph representing mathematical knowledge.

    Inherits from NetworkX's DiGraph to leverage its graph algorithms
    while adding domain-specific functionality for mathematical concepts.
    """

    def __init__(self):
        """Initialize an empty knowledge graph."""
        super().__init__()
        self._concept_counter = 0
        self._conjecture_counter = 0
        self._theorem_counter = 0

    # Node management methods
    def _generate_node_id(self, prefix: str) -> str:
        """Generate a unique node ID with the given prefix."""
        counter = getattr(self, f"_{prefix}_counter")
        setattr(self, f"_{prefix}_counter", counter + 1)
        return f"{prefix}_{counter}"
    
    def _find_duplicate_entity(self, entity: Entity) -> Optional[str]:
        """
        Check if an entity already exists in the graph.
        Returns the node ID of the duplicate if found, None otherwise.
        """
        # Get all nodes of the same type
        node_type = NodeType.CONCEPT if isinstance(entity, Concept) else \
                   NodeType.CONJECTURE if isinstance(entity, Conjecture) else \
                   NodeType.THEOREM if isinstance(entity, Theorem) else None
                   
        if node_type is None:
            return None
            
        # Check each node of the same type
        for node_id, node_data in self.nodes(data=True):
            if node_data['node_type'] == node_type:
                if node_data['entity'] == entity:
                    return node_id
        return None

    def _has_edge_type(self, source: str, target: str, relation: RelationType) -> bool:
        """Check if an edge of the given type already exists between the nodes."""
        if not self.has_edge(source, target):
            return False
        
        # Get all edge data between source and target
        edge_data_dict = self.get_edge_data(source, target)
        
        # Check each edge data
        for d in edge_data_dict.values():
            # Handle case where d is a RelationType directly
            if isinstance(d, RelationType):
                if d == relation:
                    return True
            # Handle case where d is a dictionary with 'relation' key
            elif isinstance(d, dict) and 'relation' in d:
                if d['relation'] == relation:
                    return True
        
        return False

    def add_concept(self, concept: Concept, construction_step: Optional[ConstructionStep] = None) -> str:
        """Add a concept to the knowledge graph if it doesn't already exist."""
        # Check if concept already exists
        existing_id = self._find_duplicate_entity(concept)
        if existing_id is not None:
            logger.warning(f"Concept {concept.name} already exists with ID {existing_id}")
            return existing_id

        # If concept doesn't exist, add it normally
        node_id = self._generate_node_id("concept")
        super().add_node(
            node_id,
            entity=concept,
            node_type=NodeType.CONCEPT,
            construction_step=construction_step,
        )

        if construction_step:
            for input_id in construction_step.input_node_ids:
                self.add_construction_edge(input_id, node_id)

        return node_id
    
    def add_conjecture(self, conjecture: Conjecture, construction_step: Optional[ConstructionStep] = None) -> str:
        """Add a conjecture to the knowledge graph if it doesn't already exist."""
        # Check if conjecture already exists
        existing_id = self._find_duplicate_entity(conjecture)
        if existing_id is not None:
            logger.warning(f"Conjecture already exists with ID {existing_id}")
            return existing_id
            
        # If conjecture doesn't exist, add it normally
        node_id = self._generate_node_id("conjecture")
        super().add_node(
            node_id,
            entity=conjecture,
            node_type=NodeType.CONJECTURE,
            construction_step=construction_step,
        )

        if construction_step:
            for input_id in construction_step.input_node_ids:
                self.add_construction_edge(input_id, node_id)

        return node_id
    
    def add_theorem(self, theorem: Theorem, construction_step: Optional[ConstructionStep] = None) -> str:
        """Add a theorem to the knowledge graph if it doesn't already exist."""
        # Check if theorem already exists
        existing_id = self._find_duplicate_entity(theorem)
        if existing_id is not None:
            logger.warning(f"Theorem already exists with ID {existing_id}")
            return existing_id
            
        # If theorem doesn't exist, add it normally
        node_id = self._generate_node_id("theorem")
        super().add_node(
            node_id,
            entity=theorem,
            node_type=NodeType.THEOREM,
            construction_step=construction_step,
        )

        if construction_step:
            for input_id in construction_step.input_node_ids:
                self.add_construction_edge(input_id, node_id)

        return node_id

    def get_node(self, node_id: str) -> Tuple[Entity, NodeType, Optional[ConstructionStep]]:
        """Get a node's data from the graph."""
        if node_id not in self:
            raise ValueError(f"Node {node_id} not found in graph")

        node_data = self.nodes[node_id]
        return (
            node_data["entity"],
            node_data["node_type"],
            node_data.get("construction_step"),
        )

    # Edge and relationship methods
    def add_relationship(self, source: str, target: str, relation: RelationType):
        """Add a relationship edge between two entities if it doesn't already exist."""
        if source not in self or target not in self:
            raise ValueError("Both source and target must exist in the graph")
            
        # Check if edge of this type already exists
        if not self._has_edge_type(source, target, relation):
            super().add_edge(source, target, relation=relation)
    
    def add_construction_edge(self, source: str, target: str):
        """Add a construction edge indicating one entity was used to construct another.
        The edge goes from the input (source) to the output (target)."""
        self.add_relationship(source, target, RelationType.USED_IN_CONSTRUCTION)

    # Query methods
    def get_related_entities(
        self, entity_id: str, relation_type: Optional[RelationType] = None
    ) -> List[str]:
        """Get entities related to the given entity by the specified relationship type."""
        if entity_id not in self:
            raise ValueError(f"Entity {entity_id} not found")

        if relation_type is None:
            return list(self.neighbors(entity_id))

        related = []
        for neighbor in self.neighbors(entity_id):
            edge_data = self.get_edge_data(entity_id, neighbor)
            if edge_data["relation"] == relation_type:
                related.append(neighbor)

        return related

    def get_related_concepts(
        self, entity_id: str, relation_type: Optional[RelationType] = None
    ) -> List[str]:
        """Get concepts related to the given entity."""
        related = self.get_related_entities(entity_id, relation_type)
        return [r for r in related if self.nodes[r]["node_type"] == NodeType.CONCEPT]

    def get_related_conjectures(
        self, entity_id: str, relation_type: Optional[RelationType] = None
    ) -> List[str]:
        """Get conjectures related to the given entity."""
        related = self.get_related_entities(entity_id, relation_type)
        return [r for r in related if self.nodes[r]["node_type"] == NodeType.CONJECTURE]

    def get_related_theorems(
        self, entity_id: str, relation_type: Optional[RelationType] = None
    ) -> List[str]:
        """Get theorems related to the given entity."""
        related = self.get_related_entities(entity_id, relation_type)
        return [r for r in related if self.nodes[r]["node_type"] == NodeType.THEOREM]

    def get_dependencies(self, node_id: str) -> Set[str]:
        """Get all nodes that this node depends on (directly or indirectly)."""
        return set(nx.ancestors(self, node_id))

    def get_dependents(self, node_id: str) -> Set[str]:
        """Get all nodes that depend on this node (directly or indirectly)."""
        return set(nx.descendants(self, node_id))

    def construction_depth(self, node_id: str) -> int:
        """Calculate the construction depth using NetworkX's algorithms."""
        if node_id not in self:
            raise ValueError(f"Node {node_id} not found in graph")

        # Find all paths from root nodes to this node
        roots = [n for n in self.nodes() if self.in_degree(n) == 0]
        depths = []
        for root in roots:
            try:
                path_length = nx.shortest_path_length(self, root, node_id)
                depths.append(path_length)
            except nx.NetworkXNoPath:
                continue

        return max(depths) if depths else 0

    # Removal methods
    def remove_concept(self, concept_id: str):
        """Remove a concept and its dependents from the graph."""
        if concept_id not in self:
            raise ValueError(f"Concept {concept_id} not found")

        node = self.nodes[concept_id]
        if node["node_type"] != NodeType.CONCEPT:
            raise ValueError(f"Node {concept_id} is not a concept")

        # First find all entities that depend on this concept
        dependent_ids = set()
        for node_id, node in self.nodes(data=True):
            if (
                node["construction_step"]
                and concept_id in node["construction_step"].input_node_ids
            ):
                dependent_ids.add(node_id)

        # Remove dependent entities first
        for dep_id in dependent_ids:
            if self.nodes[dep_id]["node_type"] == NodeType.CONCEPT:
                self.remove_concept(dep_id)
            elif self.nodes[dep_id]["node_type"] == NodeType.CONJECTURE:
                self.remove_conjecture(dep_id)
            elif self.nodes[dep_id]["node_type"] == NodeType.THEOREM:
                self.remove_theorem(dep_id)

        # Remove all edges involving this concept
        self.remove_edges_from(
            [
                (s, t, d)
                for s, t, d in self.edges(data=True)
                if s == concept_id or t == concept_id
            ]
        )

        # Finally remove the concept itself
        self.remove_node(concept_id)

    def remove_conjecture(self, conjecture_id: str):
        """Remove a conjecture and its dependents from the graph."""
        if conjecture_id not in self:
            raise ValueError(f"Conjecture {conjecture_id} not found")

        node = self.nodes[conjecture_id]
        if node["node_type"] != NodeType.CONJECTURE:
            raise ValueError(f"Node {conjecture_id} is not a conjecture")

        # Find and remove any theorems that prove this conjecture
        for source, target, rel in list(self.edges(data=True)):
            if (
                target == conjecture_id
                and rel["relation"] == RelationType.CONSTRUCTED_FROM
            ):
                self.remove_theorem(source)

        # Remove all edges involving this conjecture
        self.remove_edges_from(
            [
                (s, t, d)
                for s, t, d in self.edges(data=True)
                if s == conjecture_id or t == conjecture_id
            ]
        )

        # Remove the conjecture itself
        self.remove_node(conjecture_id)

    def remove_theorem(self, theorem_id: str):
        """Remove a theorem and its dependents from the graph."""
        if theorem_id not in self:
            raise ValueError(f"Theorem {theorem_id} not found")

        node = self.nodes[theorem_id]
        if node["node_type"] != NodeType.THEOREM:
            raise ValueError(f"Node {theorem_id} is not a theorem")

        # Find all entities that depend on this theorem
        dependent_ids = set()
        for node_id, node in self.nodes(data=True):
            if (
                node["construction_step"]
                and theorem_id in node["construction_step"].input_node_ids
            ):
                dependent_ids.add(node_id)

        # Remove dependent entities first
        for dep_id in dependent_ids:
            if self.nodes[dep_id]["node_type"] == NodeType.CONCEPT:
                self.remove_concept(dep_id)
            elif self.nodes[dep_id]["node_type"] == NodeType.CONJECTURE:
                self.remove_conjecture(dep_id)
            elif self.nodes[dep_id]["node_type"] == NodeType.THEOREM:
                self.remove_theorem(dep_id)

        # Remove all edges involving this theorem
        self.remove_edges_from(
            [
                (s, t, d)
                for s, t, d in self.edges(data=True)
                if s == theorem_id or t == theorem_id
            ]
        )

        # Remove the theorem itself
        self.remove_node(theorem_id)

    def propagate_counterexample(self, counterexample: Example):
        """Propagate a counterexample through the knowledge graph."""
        affected_entities = []

        for node_id, node in list(
            self.nodes(data=True)
        ):  # Use list to allow modification during iteration
            entity = node["entity"]

            # Check if the entity has the same example structure
            if (
                hasattr(entity, "examples")
                and entity.examples.example_structure
                == counterexample.example_structure
            ):

                # For conjectures, check if this disproves them
                if node["node_type"] == NodeType.CONJECTURE:
                    try:
                        if not entity.verify_example(counterexample.value):
                            # This conjecture is disproven
                            self.remove_conjecture(node_id)
                            affected_entities.append((node_id, "removed"))
                            continue
                    except NotImplementedError:
                        pass

                # For concepts, add to examples/nonexamples
                if node["node_type"] == NodeType.CONCEPT:
                    try:
                        is_example = entity.verify_example(counterexample.value)
                        if is_example:
                            entity.add_example(counterexample.value)
                        else:
                            entity.add_nonexample(counterexample.value)
                        affected_entities.append((node_id, "updated"))
                    except NotImplementedError:
                        pass

        return affected_entities

    def get_all_concepts(self) -> List[str]:
        """Get all concept nodes in the graph."""
        return [
            node_id
            for node_id, data in self.nodes(data=True)
            if data["node_type"] == NodeType.CONCEPT
        ]

    def get_all_conjectures(self) -> List[str]:
        """Get all conjecture nodes in the graph."""
        return [
            node_id
            for node_id, data in self.nodes(data=True)
            if data["node_type"] == NodeType.CONJECTURE
        ]

    def get_all_theorems(self) -> List[str]:
        """Get all theorem nodes in the graph."""
        return [
            node_id
            for node_id, data in self.nodes(data=True)
            if data["node_type"] == NodeType.THEOREM
        ]

    # Visualization methods
    def _get_rule_name(self, rule) -> str:
        """Get a clean rule name without the 'Rule' suffix."""
        name = rule.__class__.__name__
        return name[:-4] if name.endswith("Rule") else name

    def visualize_construction_tree(self, output_file: str = None):
        """Visualize the construction tree using NetworkX's layout algorithms."""
        if output_file:
            print(f"\nGenerating construction tree visualization: {output_file}")

        dot = Digraph(comment="Construction Tree", format="png")
        dot.attr(rankdir="TB")

        # Create legend subgraph with vertical layout
        with dot.subgraph(name="cluster_legend") as legend:
            legend.attr(label="Legend", rankdir="TB")
            colors = {
                NodeType.CONCEPT: "lightblue",
                NodeType.CONJECTURE: "lightgreen",
                NodeType.THEOREM: "lightpink",
            }
            # Create a vertical chain of legend nodes
            prev_node = None
            for node_type, color in colors.items():
                curr_node = f"legend_{node_type.name}"
                legend.node(
                    curr_node,
                    node_type.name,
                    style="filled",
                    fillcolor=color,
                    width="0.75",
                    height="0.5",
                    fontsize="10",
                )
                if prev_node:
                    legend.edge(prev_node, curr_node, style="invis")
                prev_node = curr_node
            # Add root node legend entry at the bottom
            root_node = "legend_root"
            legend.node(
                root_node,
                "Root Node\n(No inputs)",
                style="filled,dashed",
                fillcolor="white",
                width="0.75",
                height="0.5",
                fontsize="10",
            )
            if prev_node:
                legend.edge(prev_node, root_node, style="invis")
            legend.attr(rank="same")

        # Use NetworkX's layout algorithm
        pos = nx.spring_layout(self)

        # Add nodes with positions and colors
        for node_id, (x, y) in pos.items():
            node_data = self.nodes[node_id]
            # Check if it's a root node (no incoming edges)
            is_root = self.in_degree(node_id) == 0
            style = "filled,dashed" if is_root else "filled"
            dot.node(
                node_id,
                node_data["entity"].name,
                style=style,
                fillcolor=colors[node_data["node_type"]],
                pos=f"{x*100},{y*100}!",
            )

        # Add edges with construction rule labels
        for u, v, data in self.edges(data=True):
            if data["relation"] == RelationType.USED_IN_CONSTRUCTION:
                # Get the construction step that created the target node
                target_data = self.nodes[v]
                if "construction_step" in target_data:
                    rule_name = self._get_rule_name(
                        target_data["construction_step"].rule
                    )
                    dot.edge(u, v, label=rule_name, fontsize="8")
                else:
                    dot.edge(u, v)

        if output_file:
            # Strip .png extension if present to avoid double extension
            if output_file.lower().endswith('.png'):
                output_file = output_file[:-4]
            print(f"Rendering construction tree to: {output_file}")
            dot.render(output_file, view=False)
            print("Construction tree visualization complete")

    def visualize_dependency_graph(self, output_file: str = None):
        """
        Visualize the dependency graph showing how entities depend on each other.
        
        This shows a more compact view than the construction tree, focusing on
        which entities are used by which other entities.
        """
        if output_file:
            print(f"\nGenerating dependency graph visualization: {output_file}")

        dot = Digraph(comment="Dependency Graph", format="png")
        dot.attr(rankdir="TB")

        # Create legend subgraph with vertical layout
        with dot.subgraph(name="cluster_legend") as legend:
            legend.attr(label="Legend", rankdir="TB")
            colors = {
                NodeType.CONCEPT: "lightblue",
                NodeType.CONJECTURE: "lightgreen",
                NodeType.THEOREM: "lightpink",
            }
            # Create a vertical chain of legend nodes
            prev_node = None
            for node_type, color in colors.items():
                curr_node = f"legend_{node_type.name}"
                legend.node(
                    curr_node,
                    node_type.name,
                    style="filled",
                    fillcolor=color,
                    width="0.75",
                    height="0.5",
                    fontsize="10",
                )
                if prev_node:
                    legend.edge(prev_node, curr_node, style="invis")
                prev_node = curr_node
            # Add root node legend entry at the bottom
            root_node = "legend_root"
            legend.node(
                root_node,
                "Root Node\n(No inputs)",
                style="filled,dashed",
                fillcolor="white",
                width="0.75",
                height="0.5",
                fontsize="10",
            )
            if prev_node:
                legend.edge(prev_node, root_node, style="invis")
            legend.attr(rank="same")

        # Use NetworkX's layout algorithm
        pos = nx.spring_layout(self)

        # Add nodes with positions and colors
        for node_id, (x, y) in pos.items():
            node_data = self.nodes[node_id]
            # Check if it's a root node (no incoming edges)
            is_root = self.in_degree(node_id) == 0
            style = "filled,dashed" if is_root else "filled"
            dot.node(
                node_id,
                node_data["entity"].name,
                style=style,
                fillcolor=colors[node_data["node_type"]],
                pos=f"{x*100},{y*100}!",
            )

        # Add edges with only rule names
        for u, v, data in self.edges(data=True):
            # Get the construction step that created the target node
            target_data = self.nodes[v]
            label = ""

            # Only add rule name if construction step and rule exist
            if (
                "construction_step" in target_data
                and target_data["construction_step"] is not None
            ):
                construction_step = target_data["construction_step"]
                if (
                    hasattr(construction_step, "rule")
                    and construction_step.rule is not None
                ):
                    label = self._get_rule_name(construction_step.rule)

            dot.edge(u, v, label=label, fontsize="8")

        if output_file:
            # Strip .png extension if present to avoid double extension
            if output_file.lower().endswith('.png'):
                output_file = output_file[:-4]
            print(f"Rendering dependency graph to: {output_file}")
            dot.render(output_file, view=False)
            print("Dependency graph visualization complete")

    def visualize_concept_map(self, root_id: str, depth: int = 2, output_file: str = None):
        """
        Visualize a concept map centered around a specific entity.
        
        Args:
            root_id: ID of the central entity
            depth: How many steps to traverse from the root
            output_file: Path to save the visualization
        """
        if output_file:
            print(f"\nGenerating concept map visualization for {root_id}: {output_file}")
        
        dot = Digraph(comment=f'Concept Map for {root_id}', format='png')
        dot.attr(rankdir='TB')
        
        visited = set()

        def add_related_nodes(node_id: str, current_depth: int):
            if current_depth > depth or node_id in visited:
                return

            visited.add(node_id)
            node_data = self.nodes[node_id]

            # Add this node
            colors = {
                NodeType.CONCEPT: "lightblue",
                NodeType.CONJECTURE: "lightgreen",
                NodeType.THEOREM: "lightpink",
            }
            dot.node(
                node_id,
                node_data["entity"].name,
                style="filled",
                fillcolor=colors[node_data["node_type"]],
            )

            # Add edges to related nodes
            for neighbor in self.neighbors(node_id):
                if neighbor not in visited:
                    edge_data = self.get_edge_data(node_id, neighbor)
                    dot.edge(node_id, neighbor, label=edge_data["relation"].name)
                    add_related_nodes(neighbor, current_depth + 1)

        add_related_nodes(root_id, 0)

        if output_file:
            dot.render(output_file, view=False)

    # Persistence methods
    def _serialize_node_data(self, data):
        """Convert node data to a JSON-serializable format."""
        serialized = {}
        for key, value in data.items():
            if key == "entity":
                # Store only the entity type and name for now
                serialized[key] = {"type": value.__class__.__name__, "name": value.name}
            elif key == "node_type":
                serialized[key] = value.value
            elif key == "construction_step":
                if value is not None:
                    serialized[key] = {
                        "rule": value.rule.__class__.__name__,
                        "input_node_ids": value.input_node_ids,
                        "parameters": value.parameters,
                        "timestamp": value.timestamp.isoformat(),
                    }
                else:
                    serialized[key] = None
            else:
                serialized[key] = value
        return serialized

    def _serialize_edge_data(self, data):
        """Convert edge data to a JSON-serializable format."""
        serialized = {}
        for key, value in data.items():
            if key == "relation":
                serialized[key] = value.name
            else:
                serialized[key] = value
        return serialized

    def save(self, filepath: str):
        """Save the entire graph using dill.

        This saves the complete graph structure including all concepts and their implementations.
        Dill is used instead of pickle because it can handle local lambda functions.
        
        Args:
            filepath: Path where the graph should be saved
        """
        # Create the directory if it doesn't exist
        os.makedirs(os.path.dirname(filepath), exist_ok=True)

        # Add .dill extension if not present
        if not filepath.endswith(".dill"):
            filepath = f"{filepath}.dill"

        # Save using dill
        with open(filepath, "wb") as f:
            dill.dump(self, f)

    @classmethod
    def load(cls, filepath: str) -> "KnowledgeGraph":
        """Load the complete graph from a dill file."""
        # Add .dill extension if not present
        if not filepath.endswith(".dill"):
            filepath = f"{filepath}.dill"

        # Load using dill
        with open(filepath, "rb") as f:
            return dill.load(f)

    def copy(self) -> 'KnowledgeGraph':
        """Create a deep copy of the knowledge graph, including counter attributes."""
        # Create a new instance
        new_graph = KnowledgeGraph()
        
        # Copy nodes and edges using the parent class's copy method
        for node, data in self.nodes(data=True):
            new_graph.add_node(node, **data)
        
        for u, v, data in self.edges(data=True):
            new_graph.add_edge(u, v, **data)
        
        # Copy counter attributes
        new_graph._concept_counter = self._concept_counter
        new_graph._conjecture_counter = self._conjecture_counter
        new_graph._theorem_counter = self._theorem_counter
        
        return new_graph

    def get_all_concepts(self) -> List[str]:
        """Get all concept nodes in the graph."""
        return [
            node_id
            for node_id, data in self.nodes(data=True)
            if data["node_type"] == NodeType.CONCEPT
        ]

    def get_all_conjectures(self) -> List[str]:
        """Get all conjecture nodes in the graph."""
        return [
            node_id
            for node_id, data in self.nodes(data=True)
            if data["node_type"] == NodeType.CONJECTURE
        ]

    def get_all_theorems(self) -> List[str]:
        """Get all theorem nodes in the graph."""
        return [
            node_id
            for node_id, data in self.nodes(data=True)
            if data["node_type"] == NodeType.THEOREM
        ]
