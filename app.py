# app.py

import streamlit as st
from converter_tool import MeshToGraphConverter # Import the class from the other file

# --- Page Configuration ---
st.set_page_config(
    layout="wide",
    page_title="Mesh-to-Graph Converter"
)

# --- App Title and Description ---
st.title("Interactive Mesh-to-Graph Converter 🧊")
st.markdown("""
This web app demonstrates the conversion of a scientific mesh into a graph structure suitable for Graph Neural Networks (GNNs). 
Use the controls in the sidebar to configure the process and see the results instantly.
""")

# --- Sidebar Controls ---
with st.sidebar:
    st.header("⚙️ Control Panel")
    
    st.subheader("Mesh Generation")
    nx = st.slider("Nodes in X-direction (nx)", 20, 100, 40, 5)
    ny = st.slider("Nodes in Y-direction (ny)", 20, 100, 40, 5)
    add_noise = st.checkbox("Add Noise to Coordinates", True)

    st.subheader("Graph Conversion")
    connectivity_radius = st.slider("Connectivity Radius", 0.05, 0.5, 0.15, 0.01)
    normalize_features = st.checkbox("Normalize Node Features", True)

# --- Main Logic and Display ---
if st.button("🚀 Generate and Convert Mesh"):
    
    # 1. Initialize converter with user-defined settings
    converter = MeshToGraphConverter(
        connectivity_radius=connectivity_radius,
        normalize_features=normalize_features
    )
    
    # 2. Run the conversion process with spinners for feedback
    with st.spinner("Generating synthetic mesh..."):
        mesh_data = converter.create_synthetic_ice_sheet_mesh(nx=nx, ny=ny, add_noise=add_noise)

    with st.spinner("Converting mesh to graph and analyzing..."):
        graph_data = converter.convert_to_pytorch_geometric(mesh_data)
        properties = converter.analyze_graph_properties(graph_data)

    st.success("✅ Conversion complete!")
    
    # 3. Display results in columns for a clean layout
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Graph Analysis Results")
        st.json(properties)
        
        st.subheader("Interactive Graph Visualization")
        st.info("You can zoom, pan, and hover over nodes.")
        graph_fig = converter.visualize_graph(graph_data, max_nodes=500)
        st.plotly_chart(graph_fig, use_container_width=True)

    with col2:
        st.subheader("Original Mesh Data")
        mesh_fig = converter.visualize_mesh(mesh_data)
        st.pyplot(mesh_fig)

else:
    st.info("Click the 'Generate and Convert Mesh' button to begin.")