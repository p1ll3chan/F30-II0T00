import numpy as np

class Node:
    def __init__(self, id, x, y):
        self.id = id
        self.x = float(x)
        self.y = float(y)
        self.dof_indices = []  # To be assigned during assembly (e.g., [global_dof_x, global_dof_y])
        self.displacements = None # To store results

    def __repr__(self):
        return f"Node(id={self.id}, x={self.x}, y={self.y})"
