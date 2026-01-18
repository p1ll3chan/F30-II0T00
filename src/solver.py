import numpy as np
from scipy.sparse import lil_matrix, csc_matrix
from scipy.sparse.linalg import spsolve

class Solver:
    def __init__(self, mesh):
        self.mesh = mesh
        self.K_global = None
        self.F_global = None
        self.displacements = None

    def assemble(self):
        """Assembles the global stiffness matrix."""
        self.mesh.assign_dofs()
        n_dofs = self.mesh.num_dofs()
        
        # Use LIL matrix for efficient incremental construction
        self.K_global = lil_matrix((n_dofs, n_dofs))
        self.F_global = np.zeros(n_dofs)

        for el in self.mesh.elements.values():
            k_local = el.stiffness_matrix()
            dof_indices = el.get_dof_indices()
            
            for i in range(len(dof_indices)):
                global_i = dof_indices[i]
                for j in range(len(dof_indices)):
                    global_j = dof_indices[j]
                    self.K_global[global_i, global_j] += k_local[i, j]

        self.K_global = self.K_global.tocsc() # Convert to CSC for efficient solving

    def apply_boundary_conditions(self, fixed_nodes, forces):
        """
        Applies BCs to linear system.
        :param fixed_nodes: dict {node_id: [dof_x_fixed, dof_y_fixed]} bools
        :param forces: dict {node_id: [Fx, Fy]}
        """
        # Apply forces
        for node_id, force_vec in forces.items():
            node = self.mesh.get_node(node_id)
            for i, val in enumerate(force_vec):
                if abs(val) > 0:
                    self.F_global[node.dof_indices[i]] += val

        # Apply constraints (Penalty method or direct modification)
        # Using direct modification for reduced system is cleaner but re-indexing is complex.
        # Simple "1 on diagonal, 0 row/col, 0 RHS" method (or large number penalty)
        
        # Method: Replace row/col with 0 and diagonal with 1, RHS with 0 (since fixed value is usually 0)
        # If non-zero displacement, RHS = value.
        
        # Note: changing sparse matrix structure is slow, so we iterate carefully.
        # Ideally, we partition, but in-place modification is okay for small scale.
        
        # Better: Penalty method (easiest for sparse)
        # K_ii += Penalty, F_i += Penalty * desired_val
        
        penalty_factor = 1e15 # Arbitrary large number
        
        for node_id, constraints in fixed_nodes.items():
            node = self.mesh.get_node(node_id)
            for i, is_fixed in enumerate(constraints):
                if is_fixed:
                    dof_index = node.dof_indices[i]
                    self.K_global[dof_index, dof_index] += penalty_factor
                    # Assuming fixed to 0. If non-zero, modify self.F_global
                    self.F_global[dof_index] += penalty_factor * 0.0

    def solve(self):
        print("Solving linear system...")
        self.displacements = spsolve(self.K_global, self.F_global)
        
        # Map back to nodes
        for node in self.mesh.nodes.values():
            dof_x, dof_y = node.dof_indices
            node.displacements = [self.displacements[dof_x], self.displacements[dof_y]]
        
        print("Solution complete.")
