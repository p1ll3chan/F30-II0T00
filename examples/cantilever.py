import sys
import os

# Ensure src is in path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.node import Node
from src.material import Material
from src.element import Quad4Element
from src.mesh import Mesh
from src.solver import Solver

def print_banner():
    print(r"""
   _______  _______  _______    ___  ___  _______  _______  _______  _______ 
  |       ||       ||       |  |   ||   ||       ||       ||       ||       |
  |    ___||___    ||   _   |  |   ||   ||   _   ||_     _||   _   ||   _   |
  |   |___  ___|   ||  | |  |  |   ||   ||  | |  |  |   |  |  | |  ||  | |  |
  |    ___||___    ||  |_|  |  |   ||   ||  |_|  |  |   |  |  |_|  ||  |_|  |
  |   |     ___|   ||       |  |   ||   ||       |  |   |  |       ||       |
  |___|    |_______||_______|  |___||___||_______|  |___|  |_______||_______|
    """)
    print(" " * 20 + "2D STRUCTURAL ANALYSIS SOLVER | v1.0")
    print("=" * 80 + "\n")

def test_cantilever():
    print_banner()
    
    # Parameters
    L = 30.0
    H = 2.0
    Nx = 10 
    Ny = 2  
    E = 1000.0
    nu = 0.3
    P = -50.0 

    print("[-] CONFIGURING SIMULATION")
    print(f"    Type:      Cantilever Beam")
    print(f"    Dimensions: {L}x{H}")
    print(f"    Mesh:       {Nx}x{Ny} Quad4 Elements")
    print(f"    Load:       {P} N (Tip Shear)")
    print(f"    Material:   E={E}, nu={nu}")
    print("-" * 80)

    print(rf"""
      |
      |                  P = {P}
      |_____________________________ |
      |                             \|/
      |_____________________________ '
      |
      |  L = {L}
    """)
    print("-" * 80)

    # Create Mesh
    mesh = Mesh()
    material = Material(E, nu)

    # Generate Nodes
    node_map = {} 
    node_id_counter = 1
    
    dx = L / Nx
    dy = H / Ny

    for j in range(Ny + 1):
        for i in range(Nx + 1):
            x = i * dx
            y = j * dy
            node = Node(node_id_counter, x, y)
            mesh.add_node(node)
            node_map[(i, j)] = node_id_counter
            node_id_counter += 1

    # Generate Elements
    elem_id_counter = 1
    for j in range(Ny):
        for i in range(Nx):
            n1 = mesh.get_node(node_map[(i, j)])
            n2 = mesh.get_node(node_map[(i+1, j)])
            n3 = mesh.get_node(node_map[(i+1, j+1)])
            n4 = mesh.get_node(node_map[(i, j+1)])
            
            elem = Quad4Element(elem_id_counter, [n1, n2, n3, n4], material)
            mesh.add_element(elem)
            elem_id_counter += 1

    # Solver
    print("\n[-] ASSEMBLING AND SOLVING SYSTEM")
    solver = Solver(mesh)
    solver.assemble()

    # Boundary Conditions
    fixed_nodes = {}
    forces = {}

    for j in range(Ny + 1):
        nid = node_map[(0, j)]
        fixed_nodes[nid] = [True, True] 

    load_per_node = P / (Ny + 1)
    for j in range(Ny + 1):
        nid = node_map[(Nx, j)]
        forces[nid] = [0.0, load_per_node]

    solver.apply_boundary_conditions(fixed_nodes, forces)
    solver.solve()

    # Results
    mid_node_j = Ny // 2
    tip_node_id = node_map[(Nx, mid_node_j)]
    tip_node = mesh.get_node(tip_node_id)
    
    uy = tip_node.displacements[1]
    
    # Analytical 
    I = (1 * H**3) / 12
    delta_theory = (P * L**3) / (3 * E * I)
    
    error = abs((uy - delta_theory) / delta_theory) * 100
    
    print("\n" + "=" * 80)
    print(" RESULTS ANALYSIS")
    print("=" * 80)
    print(f"| {'METRIC':<25} | {'VALUE':<20} | {'UNIT':<10} |")
    print("-" * 65)
    print(f"| {'Tip Displacement (FEM)':<25} | {uy:<20.4f} | {'m':<10} |")
    print(f"| {'Analytical Prediction':<25} | {delta_theory:<20.4f} | {'m':<10} |")
    print("-" * 65)
    
    status = "PASS" if error < 10.0 else "WARNING"
    
    print(f"\n[SUMMARY] Error: {error:.2f}%")
    print(f"          Status: {status}")
    
    if status == "PASS":
        print(r"""
      _____  _    _____ _____ 
     |  __ \/ \  / ____/ ____|
     | |__) /  \| (___| (___  
     |  ___/ /\ \___  \\___ \ 
     | |  / ____ \____) |___) |
     |_| /_/    \_\_____/_____/ 
        """)
    else:
        print("\n[!] WARNING: Error exceeds 10%")
        print("\nBY Abhijith R Pillai")

if __name__ == "__main__":
    test_cantilever()
