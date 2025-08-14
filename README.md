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

## How to Run the Web Application
This project is now an interactive web application built with Streamlit. Follow these steps to run it on your local machine.

### 1. Set Up the Environment
First, it's highly recommended to create a virtual environment to keep your project dependencies isolated.

#### Bash
```
# Create a virtual environment
python -m venv venv

# Activate the environment
# On Windows:
.\venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

### 2. Install Dependencies
With your virtual environment active, install all the required packages from the requirements.txt file.

#### Bash
```
pip install -r requirements.txt
```

### 3. Launch the Streamlit App
#### Bash
```
streamlit run app.py
```

A new tab should automatically open in your web browser with the application running. You can now interact with the controls in the sidebar to generate and visualize your mesh-to-graph conversions! 

Below are some screenshot of the application:
![A visualization of the graph structure](images/image1.png)
<img width="1920" height="1080" alt="image" src="https://github.com/user-attachments/assets/b7c07a6b-77bd-4475-ae4d-fa3cb8fb6c47" />
<img width="1920" height="1080" alt="image" src="https://github.com/user-attachments/assets/f18bc0e0-7626-4333-8f9d-78121fc1c116" />
<img width="1920" height="1080" alt="image" src="https://github.com/user-attachments/assets/109e7ebd-7c48-4d29-b3fa-610a506d19a3" />
<img width="1920" height="1080" alt="image" src="https://github.com/user-attachments/assets/b719a5aa-a13b-4bd6-b020-c4692d21171d" />

