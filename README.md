# Mesh-to-Graph Converter for Scientific Machine Learning 🧊

A powerful and flexible Python tool designed to convert scientific mesh data (e.g., from finite element or finite volume simulations) into graph structures. The output is a PyTorch Geometric data object, perfectly suited for training Graph Neural Networks (GNNs) on scientific and engineering problems.
This tool is particularly demonstrated for a glaciology use-case, creating synthetic ice sheet data and converting it into a physics-informed graph.

## Key Features
- Synthetic Data Generation: Includes a module to create realistic, synthetic ice sheet mesh data with physical properties like thickness, velocity, temperature, and damage.
- Robust Connectivity: Uses Delaunay triangulation to intelligently determine the connections (edges) between mesh points (nodes).
- Physics-Informed Features: Engineers meaningful features for both nodes (e.g., velocity magnitude, surface elevation) and edges (e.g., distance, difference in physical values).
- GNN-Ready Output: Seamlessly converts the mesh into a torch_geometric.data.Data object, complete with node features (x), edge connectivity (edge_index), edge features (edge_attr), and node positions (pos).
- Rich Visualization: Provides built-in functions to visualize both the initial mesh data (matplotlib) and the final interactive graph structure (plotly).
- Graph Analysis: Includes a utility to compute and display key graph properties like node/edge count, average degree, and density using networkx.

## Installation
The tool and its dependencies can be installed using pip. This project requires PyTorch and PyTorch Geometric; please follow their official installation instructions if you encounter issues.

#### Bash
```
pip install torch torch-geometric networkx matplotlib plotly scikit-learn numpy scipy
```

## Quickstart & Usage
Using the converter is straightforward. The main workflow involves initializing the MeshToGraphConverter, generating or loading mesh data, and then calling the conversion method.


#### Python
```
from your_script_file import MeshToGraphConverter # Assuming you save the code in a file

# 1. Initialize the converter with desired settings
converter = MeshToGraphConverter(
    connectivity_radius=0.15,
    normalize_features=True,
    physics_aware=True
)

# 2. Generate synthetic mesh data (or load your own data)
# This creates a dictionary of numpy arrays
mesh_data = converter.create_synthetic_ice_sheet_mesh(nx=40, ny=40)

# 3. (Optional) Visualize the raw mesh data
converter.visualize_mesh(mesh_data)

# 4. Convert the mesh data into a PyTorch Geometric graph object
# We can specify a target variable for ML tasks (e.g., 'ice_thickness')
graph_data = converter.convert_to_pytorch_geometric(
    mesh_data, 
    target_variable='ice_thickness'
)

# 5. Analyze and visualize the resulting graph
properties = converter.analyze_graph_properties(graph_data)
print(properties)

converter.visualize_graph(graph_data, max_nodes=300)

# The 'graph_data' object is now ready to be used in a GNN!
print(graph_data)
# >>> Data(x=[1600, 11], edge_index=[2, 9423], edge_attr=[9423, 4], pos=[1600, 2], y=[1600])
```

## Core Components Explained
- create_synthetic_ice_sheet_mesh: Generates a dictionary of numpy arrays representing the physical fields of an ice sheet. In a real-world scenario, you would replace this with your own data loader (e.g., for NetCDF, HDF5, or VTK files).
- compute_mesh_connectivity: The core of the graph construction. It takes node coordinates and uses scipy.spatial.Delaunay to build a triangular mesh, from which edges are extracted.
- extract_physics_features: Assembles the node feature matrix (x). It gathers physical data and computes derived quantities (like strain rate) to create a rich feature set for each node.
- compute_edge_attributes: Creates the edge feature matrix (edge_attr). For each connection, it calculates properties like the Euclidean distance and the difference in physical values between the two connected nodes.

## Extending the Tool
This tool is designed to be adaptable.
- Connectivity: The compute_mesh_connectivity method can be modified to use alternative strategies like k-Nearest Neighbors (k-NN) or a simple radius-based search if Delaunay triangulation is not suitable for your data.
- Custom Data: To use your own data, simply format it as a dictionary similar to the one produced by create_synthetic_ice_sheet_mesh. Ensure you have a 'coordinates' key with a (N, D) numpy array, where N is the number of nodes and D is the spatial dimension (e.g., 2 for 2D, 3 for 3D).
