from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Any, Set, Tuple
import networkx as nx
from .logical_formula import Formula
import json
import pickle
from pathlib import Path

class NodeType(Enum):
    CONCEPT = "concept"
    CONJECTURE = "conjecture"
    THEOREM = "theorem"
    EXAMPLE = "example"

@dataclass
class ConceptNode:
    """Represents a mathematical concept in the knowledge graph."""
    name: str
    definition: Formula
    examples: List[Any] = None  # List of concrete examples
    related_theorems: List[str] = None  # List of theorem IDs
    metadata: Dict[str, Any] = None  # Additional information

@dataclass
class ConjectureNode:
    """Represents a mathematical conjecture in the knowledge graph."""
    statement: Formula
    status: str  # "unproven", "proven", "disproven"
    proof: Optional[Any] = None  # Proof object if proven
    counterexample: Optional[Any] = None  # Counterexample if disproven
    metadata: Dict[str, Any] = None  # Additional information

class KnowledgeGraph:
    """
    A graph-based knowledge base for mathematical concepts and conjectures.
    Uses networkx for the underlying graph structure.
    """
    
    def __init__(self):
        self.graph = nx.DiGraph()
        self.concept_counter = 0
        self.conjecture_counter = 0
    
    def add_concept(self, concept: ConceptNode, related_nodes: Optional[List[Tuple[str, str]]] = None) -> str:
        """
        Add a concept to the knowledge graph.
        
        Args:
            concept: The concept to add
            related_nodes: List of (node_id, relation_type) tuples describing relationships
                         to existing nodes (concepts, conjectures, or theorems)
            
        Returns:
            str: The ID of the added concept
        """
        concept_id = f"concept_{self.concept_counter}"
        self.concept_counter += 1
        
        self.graph.add_node(concept_id, 
                           type=NodeType.CONCEPT,
                           data=concept)
        
        if related_nodes:
            for node_id, relation in related_nodes:
                if not self.graph.has_node(node_id):
                    raise ValueError(f"Node {node_id} not found")
                self.graph.add_edge(concept_id, node_id, relation=relation)
        
        return concept_id
    
    def add_conjecture(self, conjecture: ConjectureNode, related_nodes: List[Tuple[str, str]]) -> str:
        """
        Add a conjecture to the knowledge graph.
        
        Args:
            conjecture: The conjecture to add
            related_nodes: List of (node_id, relation_type) tuples describing relationships.
                         Relations could be "uses_concept", "generalizes", "specializes",
                         "extends", etc.
            
        Returns:
            str: The ID of the added conjecture
        """
        conjecture_id = f"conjecture_{self.conjecture_counter}"
        self.conjecture_counter += 1
        
        self.graph.add_node(conjecture_id,
                           type=NodeType.CONJECTURE,
                           data=conjecture)
        
        # Add edges to related nodes
        for node_id, relation in related_nodes:
            if not self.graph.has_node(node_id):
                raise ValueError(f"Node {node_id} not found")
            self.graph.add_edge(conjecture_id, node_id, relation=relation)
        
        return conjecture_id
    
    def update_conjecture_status(self, conjecture_id: str, 
                               new_status: str,
                               proof: Optional[Any] = None,
                               counterexample: Optional[Any] = None) -> None:
        """
        Update the status of a conjecture (e.g., when it's proven or disproven).
        
        Args:
            conjecture_id: ID of the conjecture to update
            new_status: New status ("proven", "disproven", "unproven")
            proof: Optional proof object if proven
            counterexample: Optional counterexample if disproven
        """
        if not self.graph.has_node(conjecture_id):
            raise ValueError(f"Conjecture {conjecture_id} not found")
            
        conjecture = self.graph.nodes[conjecture_id]["data"]
        conjecture.status = new_status
        conjecture.proof = proof
        conjecture.counterexample = counterexample
        
        # If proven, create a theorem node
        if new_status == "proven":
            theorem_id = conjecture_id.replace("conjecture", "theorem")
            self.graph.add_node(theorem_id,
                              type=NodeType.THEOREM,
                              data=conjecture)
            
            # Add edges to related concepts
            for _, neighbor, _ in self.graph.edges(conjecture_id, data=True):
                self.graph.add_edge(theorem_id, neighbor,
                                  relation="proves")
    
    def get_related_nodes(self, node_id: str, relation_type: Optional[str] = None) -> List[Tuple[str, str]]:
        """
        Get nodes related to the given node.
        
        Args:
            node_id: ID of the node to find relations for
            relation_type: Optional filter for specific relation types
            
        Returns:
            List of (node_id, relation_type) tuples
        """
        if not self.graph.has_node(node_id):
            raise ValueError(f"Node {node_id} not found")
        
        related = []
        for _, neighbor, data in self.graph.edges(node_id, data=True):
            if relation_type is None or data["relation"] == relation_type:
                related.append((neighbor, data["relation"]))
        return related
    
    def find_similar_conjectures(self, conjecture_id: str, similarity_threshold: float = 0.7) -> List[Tuple[str, float]]:
        """
        Find conjectures similar to the given one.
        
        Args:
            conjecture_id: ID of the conjecture to compare against
            similarity_threshold: Minimum similarity score (0 to 1)
            
        Returns:
            List of (conjecture_id, similarity_score) tuples
        """
        if not self.graph.has_node(conjecture_id):
            raise ValueError(f"Conjecture {conjecture_id} not found")
        
        target = self.graph.nodes[conjecture_id]["data"]
        similar = []
        
        for node_id, node_data in self.graph.nodes(data=True):
            if (node_id != conjecture_id and 
                node_data["type"] in [NodeType.CONJECTURE, NodeType.THEOREM]):
                
                # Compare based on:
                # 1. Structural similarity of formulas
                # 2. Overlap in related concepts
                # 3. Similarity in metadata
                
                conjecture = node_data["data"]
                score = self._compute_conjecture_similarity(target, conjecture)
                
                if score >= similarity_threshold:
                    similar.append((node_id, score))
        
        return sorted(similar, key=lambda x: x[1], reverse=True)
    
    def list_concepts(self) -> List[str]:
        """Get IDs of all concepts in the graph."""
        return [
            node_id for node_id, node_data in self.graph.nodes(data=True)
            if node_data["type"] == NodeType.CONCEPT
        ]
    
    def list_conjectures(self, status: Optional[str] = None) -> List[str]:
        """
        Get IDs of conjectures in the graph.
        
        Args:
            status: Optional filter ("unproven", "proven", "disproven")
            
        Returns:
            List of conjecture IDs
        """
        conjectures = [
            node_id for node_id, node_data in self.graph.nodes(data=True)
            if node_data["type"] == NodeType.CONJECTURE
        ]
        
        if status is not None:
            conjectures = [
                node_id for node_id in conjectures
                if self.graph.nodes[node_id]["data"].status == status
            ]
        
        return conjectures
    
    def _compute_conjecture_similarity(self, c1: ConjectureNode, c2: ConjectureNode) -> float:
        """
        Compute similarity score between two conjectures.
        
        Args:
            c1: First conjecture
            c2: Second conjecture
            
        Returns:
            Similarity score between 0 and 1
        """
        # TODO: Implement more sophisticated similarity metrics
        # For now, use a simple structural comparison
        
        def get_formula_structure(formula: Formula) -> str:
            """Get a string representation of formula structure."""
            if isinstance(formula, AtomicFormula):
                return f"Atomic({formula.predicate_name})"
            elif isinstance(formula, ConnectiveFormula):
                return f"{formula.connective.value}({','.join(get_formula_structure(f) for f in formula.subformulas)})"
            elif isinstance(formula, QuantifiedFormula):
                return f"{formula.quantifier.value}({formula.variable.type_},{get_formula_structure(formula.subformula)})"
            return str(formula)
        
        # Compare formula structures
        struct_sim = float(
            get_formula_structure(c1.statement) == get_formula_structure(c2.statement)
        )
        
        # Could add more similarity metrics here:
        # - Compare related concepts
        # - Compare metadata
        # - Use embeddings
        
        return struct_sim
    
    def save(self, path: str) -> None:
        """
        Save the knowledge graph to disk.
        
        Args:
            path: Path to save the graph to
        """
        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(save_path, 'wb') as f:
            pickle.dump(self.graph, f)
    
    def load(self, path: str) -> None:
        """
        Load the knowledge graph from disk.
        
        Args:
            path: Path to load the graph from
        """
        with open(path, 'rb') as f:
            self.graph = pickle.load(f)
            
        # Update counters
        self.concept_counter = max(
            (int(n.split('_')[1]) for n in self.graph.nodes()
             if n.startswith('concept_')),
            default=-1
        ) + 1
        
        self.conjecture_counter = max(
            (int(n.split('_')[1]) for n in self.graph.nodes()
             if n.startswith('conjecture_')),
            default=-1
        ) + 1