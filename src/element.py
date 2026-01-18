import numpy as np

class Element:
    def __init__(self, id, nodes, material):
        self.id = id
        self.nodes = nodes # List of Node objects
        self.material = material

    def get_dof_indices(self):
        """Returns a flat list of global DOF indices for this element."""
        indices = []
        for node in self.nodes:
            indices.extend(node.dof_indices)
        return indices

    def stiffness_matrix(self):
        raise NotImplementedError("Must be implemented by subclass")

class Quad4Element(Element):
    """
    4-Node Isoparametric Quadrilateral Element (Plane Stress)
    """
    def __init__(self, id, nodes, material, thickness=1.0):
        super().__init__(id, nodes, material)
        if len(nodes) != 4:
            raise ValueError("Quad4Element must have exactly 4 nodes")
        self.thickness = thickness

    def stiffness_matrix(self):
        # Gaussian Quadrature (2x2 points)
        gauss_points = [-0.57735026919, 0.57735026919]
        weights = [1.0, 1.0]

        E = self.material.E
        nu = self.material.nu
        
        # Plane Stress Constitutive Matrix (C)
        factor = E / (1 - nu**2)
        C = factor * np.array([
            [1, nu, 0],
            [nu, 1, 0],
            [0, 0, (1 - nu) / 2]
        ])

        k_local = np.zeros((8, 8))

        for i, xi in enumerate(gauss_points):
            for j, eta in enumerate(gauss_points):
                w = weights[i] * weights[j]
                
                # Shape function derivatives wrt local coords (xi, eta)
                # N = 0.25 * (1 + xi*xi_i)(1 + eta*eta_i)
                # dN_dxi = 0.25 * xi_i * (1 + eta*eta_i)
                # dN_deta = 0.25 * eta_i * (1 + xi*xi_i)
                
                # Local node coords for standard Quad4 usually: (-1,-1), (1,-1), (1,1), (-1,1)
                node_local_coords = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
                
                dN_dxi = np.zeros(4)
                dN_deta = np.zeros(4)
                
                for n in range(4):
                    xi_n, eta_n = node_local_coords[n]
                    dN_dxi[n]  = 0.25 * xi_n * (1 + eta * eta_n)
                    dN_deta[n] = 0.25 * eta_n * (1 + xi * xi_n)
                
                # Jacobian
                J = np.zeros((2, 2))
                x_coords = [node.x for node in self.nodes]
                y_coords = [node.y for node in self.nodes]
                
                # dx/dxi = sum(dN_i/dxi * x_i)
                J[0, 0] = np.dot(dN_dxi, x_coords)
                J[0, 1] = np.dot(dN_dxi, y_coords)
                J[1, 0] = np.dot(dN_deta, x_coords)
                J[1, 1] = np.dot(dN_deta, y_coords)
                
                det_J = np.linalg.det(J)
                inv_J = np.linalg.inv(J)
                
                # Derivatives wrt global coords (x, y)
                # [dN/dx] = inv_J * [dN/dxi]
                # [dN/dy]           [dN/deta]
                
                dN_dglobal = np.dot(inv_J, np.vstack((dN_dxi, dN_deta)))
                dN_dx = dN_dglobal[0, :]
                dN_dy = dN_dglobal[1, :]
                
                # B Matrix (Strain-Displacement)
                # [e_xx] = [dN_1/dx  0 ... ] [u1]
                # [e_yy]   [0  dN_1/dy ... ] [v1]
                # [gam_xy] [dN_1/dy dN_1/dx ...] [u2, v2...]
                
                B = np.zeros((3, 8))
                for n in range(4):
                    B[0, 2*n]     = dN_dx[n]
                    B[1, 2*n+1]   = dN_dy[n]
                    B[2, 2*n]     = dN_dy[n]
                    B[2, 2*n+1]   = dN_dx[n]
                
                # k = integral(B.T * C * B * dv)
                # dv = det_J * thickness (for 2D) * dxi * deta
                
                k_local += np.dot(B.T, np.dot(C, B)) * det_J * self.thickness * w

        return k_local
