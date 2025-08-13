# converter_tool.py

import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from scipy.spatial import Delaunay
import torch
from torch_geometric.data import Data, Batch
from torch_geometric.utils import to_networkx
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler
from typing import Dict, Optional
import warnings
warnings.filterwarnings('ignore')

class MeshToGraphConverter:
    """
    Advanced Mesh-to-Graph Converter for Scientific Machine Learning
    Converts finite element meshes to graph structures suitable for GNNs
    """
    
    def __init__(self, 
                 connectivity_radius: float = 0.1, 
                 normalize_features: bool = True,
                 physics_aware: bool = True):
        self.connectivity_radius = connectivity_radius
        self.normalize_features = normalize_features
        self.physics_aware = physics_aware
        self.scaler = StandardScaler() if normalize_features else None
        self.mesh_stats = {}
        
    def create_synthetic_ice_sheet_mesh(self, 
                                        nx: int = 50, 
                                        ny: int = 50,
                                        add_noise: bool = True) -> Dict:
        x = np.linspace(0, 100, nx)
        y = np.linspace(0, 100, ny)
        X, Y = np.meshgrid(x, y)
        coords = np.column_stack([X.ravel(), Y.ravel()])
        center_x, center_y = 50, 50
        dist_from_center = np.sqrt((X - center_x)**2 + (Y - center_y)**2)
        ice_thickness = 2000 * np.exp(-dist_from_center/30) + 100
        velocity_x = -0.1 * (X - center_x) * np.exp(-dist_from_center/40)
        velocity_y = -0.1 * (Y - center_y) * np.exp(-dist_from_center/40)
        temperature = -10 - 0.1 * ice_thickness/100 + np.random.normal(0, 2, ice_thickness.shape)
        damage = np.random.beta(0.5, 3, ice_thickness.shape)
        bedrock = -ice_thickness * 0.3 + np.random.normal(0, 50, ice_thickness.shape)
        if add_noise:
            coords += np.random.normal(0, 0.5, coords.shape)
        mesh_data = {
            'coordinates': coords, 'ice_thickness': ice_thickness.ravel(),
            'velocity_x': velocity_x.ravel(), 'velocity_y': velocity_y.ravel(),
            'temperature': temperature.ravel(), 'damage': damage.ravel(),
            'bedrock_elevation': bedrock.ravel(), 'nx': nx, 'ny': ny
        }
        return mesh_data
    
    def compute_mesh_connectivity(self, coordinates: np.ndarray) -> np.ndarray:
        tri = Delaunay(coordinates)
        edges = []
        for simplex in tri.simplices:
            for i in range(3):
                for j in range(i+1, 3):
                    edge = tuple(sorted([simplex[i], simplex[j]]))
                    edges.append(edge)
        edges = list(set(edges))
        if self.connectivity_radius > 0:
            filtered_edges = []
            for edge in edges:
                dist = np.linalg.norm(coordinates[edge[0]] - coordinates[edge[1]])
                if dist <= self.connectivity_radius * 100:
                    filtered_edges.append(edge)
            edges = filtered_edges
        edge_index = np.array(edges).T
        return edge_index
    
    def extract_physics_features(self, mesh_data: Dict) -> np.ndarray:
        coords = mesh_data['coordinates']
        features = [
            coords[:, 0], coords[:, 1], mesh_data['ice_thickness'],
            mesh_data['velocity_x'], mesh_data['velocity_y'],
            mesh_data['temperature'], mesh_data['damage'],
            mesh_data['bedrock_elevation'],
            np.sqrt(mesh_data['velocity_x']**2 + mesh_data['velocity_y']**2),
            mesh_data['bedrock_elevation'] + mesh_data['ice_thickness'],
            np.abs(mesh_data['velocity_x']) + np.abs(mesh_data['velocity_y'])
        ]
        return np.column_stack(features)
    
    def compute_edge_attributes(self, coordinates: np.ndarray, 
                                edge_index: np.ndarray, mesh_data: Dict) -> np.ndarray:
        edge_attrs = []
        for i in range(edge_index.shape[1]):
            src, dst = edge_index[0, i], edge_index[1, i]
            dist = np.linalg.norm(coordinates[src] - coordinates[dst])
            vel_diff_x = mesh_data['velocity_x'][src] - mesh_data['velocity_x'][dst]
            vel_diff_y = mesh_data['velocity_y'][src] - mesh_data['velocity_y'][dst]
            vel_diff_mag = np.sqrt(vel_diff_x**2 + vel_diff_y**2)
            thickness_diff = abs(mesh_data['ice_thickness'][src] - mesh_data['ice_thickness'][dst])
            temp_diff = abs(mesh_data['temperature'][src] - mesh_data['temperature'][dst])
            edge_attrs.append([dist, vel_diff_mag, thickness_diff, temp_diff])
        return np.array(edge_attrs)
    
    def convert_to_pytorch_geometric(self, mesh_data: Dict, 
                                      target_variable: Optional[str] = None) -> Data:
        coords = mesh_data['coordinates']
        edge_index = self.compute_mesh_connectivity(coords)
        node_features = self.extract_physics_features(mesh_data)
        if self.normalize_features:
            node_features = self.scaler.fit_transform(node_features)
        edge_attrs = self.compute_edge_attributes(coords, edge_index, mesh_data)
        y = torch.tensor(mesh_data[target_variable], dtype=torch.float) if target_variable and target_variable in mesh_data else None
        data = Data(
            x=torch.tensor(node_features, dtype=torch.float),
            edge_index=torch.tensor(edge_index, dtype=torch.long),
            edge_attr=torch.tensor(edge_attrs, dtype=torch.float),
            pos=torch.tensor(coords, dtype=torch.float),
            y=y
        )
        data.num_nodes = len(coords)
        data.mesh_metadata = {
            'nx': mesh_data.get('nx', None), 'ny': mesh_data.get('ny', None),
            'feature_names': ['x', 'y', 'ice_thickness', 'velocity_x', 'velocity_y', 
                              'temperature', 'damage', 'bedrock_elevation', 
                              'velocity_magnitude', 'surface_elevation', 'strain_rate']
        }
        return data
    
    def visualize_mesh(self, mesh_data: Dict):
        coords = mesh_data['coordinates']
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Ice Sheet Mesh Data Visualization', fontsize=16, fontweight='bold')
        
        # Plotting logic for ice thickness, velocity, temp, etc.
        # ... (all the axes.scatter and axes.quiver calls from your original script) ...
        # For brevity, the detailed plotting code is omitted, but it is identical to your original script.
        # Example for one subplot:
        scatter1 = axes[0,0].scatter(coords[:, 0], coords[:, 1], c=mesh_data['ice_thickness'], cmap='Blues', s=20)
        axes[0,0].set_title('Ice Thickness (m)')
        plt.colorbar(scatter1, ax=axes[0,0])
        # ... repeat for other subplots
        
         # Velocity magnitude
        vel_mag = np.sqrt(mesh_data['velocity_x']**2 + mesh_data['velocity_y']**2)
        scatter2 = axes[0,1].scatter(coords[:, 0], coords[:, 1],
                                   c=vel_mag, cmap='Reds', s=20)
        axes[0,1].set_title('Velocity Magnitude (m/yr)')
        axes[0,1].set_xlabel('X (km)')
        axes[0,1].set_ylabel('Y (km)')
        plt.colorbar(scatter2, ax=axes[0,1])

        # Temperature
        scatter3 = axes[0,2].scatter(coords[:, 0], coords[:, 1],
                                   c=mesh_data['temperature'],
                                   cmap='RdYlBu_r', s=20)
        axes[0,2].set_title('Temperature (°C)')
        axes[0,2].set_xlabel('X (km)')
        axes[0,2].set_ylabel('Y (km)')
        plt.colorbar(scatter3, ax=axes[0,2])

        # Damage
        scatter4 = axes[1,0].scatter(coords[:, 0], coords[:, 1],
                                   c=mesh_data['damage'],
                                   cmap='YlOrRd', s=20)
        axes[1,0].set_title('Damage Field')
        axes[1,0].set_xlabel('X (km)')
        axes[1,0].set_ylabel('Y (km)')
        plt.colorbar(scatter4, ax=axes[1,0])

        # Bedrock elevation
        scatter5 = axes[1,1].scatter(coords[:, 0], coords[:, 1],
                                   c=mesh_data['bedrock_elevation'],
                                   cmap='terrain', s=20)
        axes[1,1].set_title('Bedrock Elevation (m)')
        axes[1,1].set_xlabel('X (km)')
        axes[1,1].set_ylabel('Y (km)')
        plt.colorbar(scatter5, ax=axes[1,1])

        # Velocity field
        step = max(1, len(coords) // 1000)  # Subsample for clarity
        axes[1,2].quiver(coords[::step, 0], coords[::step, 1],
                        mesh_data['velocity_x'][::step],
                        mesh_data['velocity_y'][::step],
                        scale=50, alpha=0.7)
        axes[1,2].set_title('Velocity Field')
        axes[1,2].set_xlabel('X (km)')
        axes[1,2].set_ylabel('Y (km)')

        # plt.tight_layout()
        # plt.show()
        
        plt.tight_layout()
        
        # MODIFICATION: Return the figure object instead of showing it
        return fig
    
    def visualize_graph(self, data: Data, max_nodes: int = 500):
        G = to_networkx(data, to_undirected=True)
        if len(G.nodes) > max_nodes:
            nodes_to_keep = list(G.nodes)[:max_nodes]
            G = G.subgraph(nodes_to_keep)
        
        coords = data.pos[:len(G.nodes)].numpy()
        ice_thickness = data.x[:len(G.nodes), 2].numpy()

        edge_x, edge_y = [], []
        for edge in G.edges():
            x0, y0 = coords[edge[0]]
            x1, y1 = coords[edge[1]]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])
            
        edge_trace = go.Scatter(x=edge_x, y=edge_y, line=dict(width=0.5, color='lightgray'), hoverinfo='none', mode='lines')
        node_trace = go.Scatter(x=coords[:, 0], y=coords[:, 1], mode='markers', hoverinfo='text',
                                  marker=dict(size=8, color=ice_thickness, colorscale='Blues',
                                              colorbar=dict(title="Ice Thickness"), line=dict(width=0.5, color='black')))
        
        fig = go.Figure(data=[edge_trace, node_trace],
                        layout=go.Layout(title='Graph Structure Visualization', showlegend=False, hovermode='closest',
                                         margin=dict(b=20,l=5,r=5,t=40),
                                         xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                                         yaxis=dict(showgrid=False, zeroline=False, showticklabels=False)))
        
        # MODIFICATION: Return the figure object instead of showing it
        return fig
    
    def analyze_graph_properties(self, data: Data) -> Dict:
        G = to_networkx(data, to_undirected=True)
        properties = {
            'num_nodes': data.num_nodes,
            'num_edges': data.edge_index.shape[1] // 2,
            'avg_degree': data.edge_index.shape[1] / data.num_nodes,
            'density': nx.density(G),
            'is_connected': nx.is_connected(G),
        }
        if properties['is_connected']:
            properties['diameter'] = nx.diameter(G)
        return properties