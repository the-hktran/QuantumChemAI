import torch
from torch_geometric.data import Data
from torch_geometric.nn import radius_graph
import numpy as np

# Create Equivarient Graphs as representations from a variety of different formats

'''
Translates an XYZ matrix with atomic numbers into an equivariant graph ready for
input into an EGNN.

args:
    - atomic_numbers (list): List of integers corresponding to atomic numbers
    - xyz_matrix (array): n x 3 array representing the cartesian coordinates
                          of each atom
    - cutoff (float): Cutoff for a bond to be defined between two atoms in angstroms

return:
    - data (PyG Data): PyG data object with graph defined
'''
def xyz_to_eq_graph(atomic_numbers, xyz_matrix, cutoff = 2.0):
    # Ensure that the xyz_matrix is in a torch compatible data structure
    xyz_tensor = torch.tensor(xyz_matrix, dtype = torch.float32)

    #supported_z = [1, 6, 7, 8, 9]
    supported_z = list(range(1, 37))

    # One-hot encode the atomic numbers
    x_features = []
    for z in atomic_numbers:
        one_hot = [1.0 if z == target else 0.0 for target in supported_z]
        x_features.append(one_hot)

    x = torch.tensor(x_features, dtype = torch.float32)

    # Construct a radius graph based on Euclidean distances in the XYZ matrix.
    # loop = False prevents an atom from passing messages to itself in the
    # initial step.
    edge_index = radius_graph(xyz_tensor, r = cutoff, loop = False)

    data = Data(x = x, pos = xyz_tensor, edge_index = edge_index)
    return data

if __name__ == "__main__":
    z_numbers = [8, 1, 1] # O H H
    xyz_array = [
        [ 0.000000,  0.000000,  0.119262], # O
        [ 0.000000,  0.763239, -0.477047], # H
        [ 0.000000, -0.763239, -0.477047]  # H
    ]

    mol_graph = xyz_to_eq_graph(z_numbers, xyz_array, cutoff = 1.0)
    print(f"Node Features (x) shape: {mol_graph.x.shape} -> (N, features)")
    print(f"Coordinates (pos) shape: {mol_graph.pos.shape} -> (N, 3)")
    print(f"Edge Index shape: {mol_graph.edge_index.shape} -> (2, num_edges)")
    print(mol_graph.edge_index)
