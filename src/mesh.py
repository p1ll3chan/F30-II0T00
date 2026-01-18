from .node import Node
from .element import Element

class Mesh:
    def __init__(self):
        self.nodes = {} # id -> Node
        self.elements = {} # id -> Element

    def add_node(self, node):
        self.nodes[node.id] = node

    def add_element(self, element):
        self.elements[element.id] = element

    def get_node(self, id):
        return self.nodes[id]

    def get_element(self, id):
        return self.elements[id]

    def num_dofs(self):
        """Assumes 2 DOFs per node for now."""
        return len(self.nodes) * 2

    def assign_dofs(self):
        """Assigns global DOF indices to each node."""
        count = 0
        sorted_nodes = sorted(self.nodes.values(), key=lambda n: n.id)
        for node in sorted_nodes:
            node.dof_indices = [count, count + 1]
            count += 2
