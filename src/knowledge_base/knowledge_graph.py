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

from knowledge_base.entities import (
    Entity, Concept, Conjecture, Theorem, Example
)
from productions.base import ProductionRule
from provers.base_prover import ProofResult
from provers.proof import Proof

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
    USED_IN_CONSTRUCTION = auto()    # Entity was used to construct another entity
    CONSTRUCTED_FROM = auto()        # Entity was constructed using another entity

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
    
    def add_concept(self, concept: Concept, construction_step: Optional[ConstructionStep] = None) -> str:
        """Add a concept to the knowledge graph."""
        node_id = self._generate_node_id("concept")
        super().add_node(node_id, 
                        entity=concept,
                        node_type=NodeType.CONCEPT,
                        construction_step=construction_step)
        
        if construction_step:
            for input_id in construction_step.input_node_ids:
                self.add_construction_edge(input_id, node_id)
                
        return node_id
    
    def add_conjecture(self, conjecture: Conjecture, construction_step: Optional[ConstructionStep] = None) -> str:
        """Add a conjecture to the knowledge graph."""
        node_id = self._generate_node_id("conjecture")
        super().add_node(node_id,
                        entity=conjecture,
                        node_type=NodeType.CONJECTURE, 
                        construction_step=construction_step)
        
        if construction_step:
            for input_id in construction_step.input_node_ids:
                self.add_construction_edge(input_id, node_id)
                
        return node_id
    
    def add_theorem(self, theorem: Theorem, construction_step: Optional[ConstructionStep] = None) -> str:
        """Add a theorem to the knowledge graph."""
        node_id = self._generate_node_id("theorem")
        super().add_node(node_id,
                        entity=theorem,
                        node_type=NodeType.THEOREM,
                        construction_step=construction_step)
        
        if construction_step:
            for input_id in construction_step.input_node_ids:
                self.add_construction_edge(input_id, node_id)
                
        return node_id
    
    def get_node(self, node_id: str) -> Tuple[Entity, NodeType, Optional[ConstructionStep]]:
        """Get a node's data from the graph."""
        if node_id not in self:
            raise ValueError(f"Node {node_id} not found in graph")
            
        node_data = self.nodes[node_id]
        return (node_data['entity'], 
                node_data['node_type'],
                node_data.get('construction_step'))
    
    # Edge and relationship methods
    def add_relationship(self, source: str, target: str, relation: RelationType):
        """Add a relationship edge between two entities."""
        if source not in self or target not in self:
            raise ValueError("Both source and target must exist in the graph")
            
        super().add_edge(source, target, relation=relation)
        
        # Add reverse relationship if it exists
        reverse_relations = {
            RelationType.USED_IN_CONSTRUCTION: RelationType.CONSTRUCTED_FROM,
            RelationType.CONSTRUCTED_FROM: RelationType.USED_IN_CONSTRUCTION
        }
        
        if relation in reverse_relations:
            super().add_edge(target, source, relation=reverse_relations[relation])
    
    def add_construction_edge(self, source: str, target: str):
        """Add a construction edge indicating one entity was used to construct another."""
        self.add_relationship(source, target, RelationType.USED_IN_CONSTRUCTION)
    
    # Query methods
    def get_related_entities(self, entity_id: str, relation_type: Optional[RelationType] = None) -> List[str]:
        """Get entities related to the given entity by the specified relationship type."""
        if entity_id not in self:
            raise ValueError(f"Entity {entity_id} not found")
            
        if relation_type is None:
            return list(self.neighbors(entity_id))
            
        related = []
        for neighbor in self.neighbors(entity_id):
            edge_data = self.get_edge_data(entity_id, neighbor)
            if edge_data['relation'] == relation_type:
                related.append(neighbor)
                
        return related
    
    def get_related_concepts(self, entity_id: str, relation_type: Optional[RelationType] = None) -> List[str]:
        """Get concepts related to the given entity."""
        related = self.get_related_entities(entity_id, relation_type)
        return [r for r in related if self.nodes[r]['node_type'] == NodeType.CONCEPT]
    
    def get_related_conjectures(self, entity_id: str, relation_type: Optional[RelationType] = None) -> List[str]:
        """Get conjectures related to the given entity."""
        related = self.get_related_entities(entity_id, relation_type)
        return [r for r in related if self.nodes[r]['node_type'] == NodeType.CONJECTURE]
    
    def get_related_theorems(self, entity_id: str, relation_type: Optional[RelationType] = None) -> List[str]:
        """Get theorems related to the given entity."""
        related = self.get_related_entities(entity_id, relation_type)
        return [r for r in related if self.nodes[r]['node_type'] == NodeType.THEOREM]
    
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
        if node['node_type'] != NodeType.CONCEPT:
            raise ValueError(f"Node {concept_id} is not a concept")
            
        # First find all entities that depend on this concept
        dependent_ids = set()
        for node_id, node in self.nodes(data=True):
            if node['construction_step'] and concept_id in node['construction_step'].input_node_ids:
                dependent_ids.add(node_id)
                
        # Remove dependent entities first
        for dep_id in dependent_ids:
            if self.nodes[dep_id]['node_type'] == NodeType.CONCEPT:
                self.remove_concept(dep_id)
            elif self.nodes[dep_id]['node_type'] == NodeType.CONJECTURE:
                self.remove_conjecture(dep_id)
            elif self.nodes[dep_id]['node_type'] == NodeType.THEOREM:
                self.remove_theorem(dep_id)
                
        # Remove all edges involving this concept
        self.remove_edges_from([(s, t, d) for s, t, d in self.edges(data=True) if s == concept_id or t == concept_id])
                     
        # Finally remove the concept itself
        self.remove_node(concept_id)

    def remove_conjecture(self, conjecture_id: str):
        """Remove a conjecture and its dependents from the graph."""
        if conjecture_id not in self:
            raise ValueError(f"Conjecture {conjecture_id} not found")
            
        node = self.nodes[conjecture_id]
        if node['node_type'] != NodeType.CONJECTURE:
            raise ValueError(f"Node {conjecture_id} is not a conjecture")
            
        # Find and remove any theorems that prove this conjecture
        for source, target, rel in list(self.edges(data=True)):
            if target == conjecture_id and rel['relation'] == RelationType.CONSTRUCTED_FROM:
                self.remove_theorem(source)
                
        # Remove all edges involving this conjecture
        self.remove_edges_from([(s, t, d) for s, t, d in self.edges(data=True) if s == conjecture_id or t == conjecture_id])
                     
        # Remove the conjecture itself
        self.remove_node(conjecture_id)

    def remove_theorem(self, theorem_id: str):
        """Remove a theorem and its dependents from the graph."""
        if theorem_id not in self:
            raise ValueError(f"Theorem {theorem_id} not found")
            
        node = self.nodes[theorem_id]
        if node['node_type'] != NodeType.THEOREM:
            raise ValueError(f"Node {theorem_id} is not a theorem")
            
        # Find all entities that depend on this theorem
        dependent_ids = set()
        for node_id, node in self.nodes(data=True):
            if node['construction_step'] and theorem_id in node['construction_step'].input_node_ids:
                dependent_ids.add(node_id)
                
        # Remove dependent entities first
        for dep_id in dependent_ids:
            if self.nodes[dep_id]['node_type'] == NodeType.CONCEPT:
                self.remove_concept(dep_id)
            elif self.nodes[dep_id]['node_type'] == NodeType.CONJECTURE:
                self.remove_conjecture(dep_id)
            elif self.nodes[dep_id]['node_type'] == NodeType.THEOREM:
                self.remove_theorem(dep_id)
                
        # Remove all edges involving this theorem
        self.remove_edges_from([(s, t, d) for s, t, d in self.edges(data=True) if s == theorem_id or t == theorem_id])
                     
        # Remove the theorem itself
        self.remove_node(theorem_id)

    def propagate_counterexample(self, counterexample: Example):
        """Propagate a counterexample through the knowledge graph."""
        affected_entities = []
        
        for node_id, node in list(self.nodes(data=True)):  # Use list to allow modification during iteration
            entity = node['entity']
            
            # Check if the entity has the same example structure
            if (hasattr(entity, 'examples') and 
                entity.examples.example_structure == counterexample.example_structure):
                
                # For conjectures, check if this disproves them
                if node['node_type'] == NodeType.CONJECTURE:
                    try:
                        if not entity.verify_example(counterexample.value):
                            # This conjecture is disproven
                            self.remove_conjecture(node_id)
                            affected_entities.append((node_id, "removed"))
                            continue
                    except NotImplementedError:
                        pass
                
                # For concepts, add to examples/nonexamples
                if node['node_type'] == NodeType.CONCEPT:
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
    
    # Visualization methods
    def visualize_construction_tree(self, output_file: str = None):
        """Visualize the construction tree using NetworkX's layout algorithms."""
        dot = Digraph(comment='Construction Tree')
        
        # Use NetworkX's layout algorithm
        pos = nx.spring_layout(self)
        
        # Add nodes with positions and colors
        colors = {
            NodeType.CONCEPT: 'lightblue',
            NodeType.CONJECTURE: 'lightgreen',
            NodeType.THEOREM: 'lightpink'
        }
        
        for node_id, (x, y) in pos.items():
            node_data = self.nodes[node_id]
            dot.node(node_id, 
                    node_data['entity'].name,
                    style='filled',
                    fillcolor=colors[node_data['node_type']],
                    pos=f"{x*100},{y*100}!")
                    
        # Add edges
        for u, v, data in self.edges(data=True):
            if data['relation'] == RelationType.USED_IN_CONSTRUCTION:
                dot.edge(u, v)
                
        if output_file:
            dot.render(output_file, view=True)
    
    def visualize_dependency_graph(self, output_file: str = None):
        """Visualize all relationships between entities."""
        dot = Digraph(comment='Dependency Graph')
        
        # Use NetworkX's layout algorithm
        pos = nx.spring_layout(self)
        
        # Add nodes with positions and colors
        colors = {
            NodeType.CONCEPT: 'lightblue',
            NodeType.CONJECTURE: 'lightgreen',
            NodeType.THEOREM: 'lightpink'
        }
        
        for node_id, (x, y) in pos.items():
            node_data = self.nodes[node_id]
            dot.node(node_id, 
                    node_data['entity'].name,
                    style='filled',
                    fillcolor=colors[node_data['node_type']],
                    pos=f"{x*100},{y*100}!")
                    
        # Add edges with relationship types
        for u, v, data in self.edges(data=True):
            dot.edge(u, v, label=data['relation'].name)
                
        if output_file:
            dot.render(output_file, view=True)
    
    def visualize_concept_map(self, root_id: str, depth: int = 2, output_file: str = None):
        """Create a concept map visualization starting from a given root node."""
        dot = Digraph(comment='Concept Map')
        visited = set()
        
        def add_related_nodes(node_id: str, current_depth: int):
            if current_depth > depth or node_id in visited:
                return
                
            visited.add(node_id)
            node_data = self.nodes[node_id]
            
            # Add this node
            colors = {
                NodeType.CONCEPT: 'lightblue',
                NodeType.CONJECTURE: 'lightgreen',
                NodeType.THEOREM: 'lightpink'
            }
            dot.node(node_id, 
                    node_data['entity'].name,
                    style='filled',
                    fillcolor=colors[node_data['node_type']])
            
            # Add edges to related nodes
            for neighbor in self.neighbors(node_id):
                if neighbor not in visited:
                    edge_data = self.get_edge_data(node_id, neighbor)
                    dot.edge(node_id, neighbor, label=edge_data['relation'].name)
                    add_related_nodes(neighbor, current_depth + 1)
        
        add_related_nodes(root_id, 0)
        
        if output_file:
            dot.render(output_file, view=True)
    
    # Persistence methods
    def save(self, filepath: str):
        """Save the graph using NetworkX's built-in serialization."""
        nx.write_gpickle(self, filepath)
    
    @classmethod
    def load(cls, filepath: str) -> 'KnowledgeGraph':
        """Load the graph using NetworkX's built-in deserialization."""
        graph = cls()
        loaded = nx.read_gpickle(filepath)
        graph.update(loaded)
        
        # Restore counters
        for node_id in graph.nodes():
            prefix = node_id.split('_')[0]
            counter = int(node_id.split('_')[1])
            setattr(graph, f"_{prefix}_counter", max(
                getattr(graph, f"_{prefix}_counter"), counter + 1
            ))
        
        return graph

