import pandas as pd
import numpy as np
import pickle
import os
import warnings
warnings.filterwarnings('ignore')

from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import umap
from kneed import KneeLocator

from bokeh.plotting import figure, output_file, save
from bokeh.models import ColumnDataSource, HoverTool
from bokeh.palettes import Category10
from bokeh.models.layouts import Tabs, TabPanel

# ================
# CONFIGURATION
# ================
BASE_DIR = "/mnt/projects/dibio/dgx/u0070/classifier/CLE_dgx"

CONFIGS = {
    "ESM2": {
        "checkpoint_dir": os.path.join(BASE_DIR, "checkpoints"),
        "output_dir": os.path.join(BASE_DIR, "clustering_analysis_maps_correct")
    },
    "ProtT5": {
        "checkpoint_dir": os.path.join(BASE_DIR, "checkpoints_T5"),
        "output_dir": os.path.join(BASE_DIR, "clustering_analysis_maps_T5")
    }
}

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

palette = {
    "proteome": Category10[6][0],           # Blue (background)
    "CLE-like": Category10[6][1],   # Orange
    "GLV-like": Category10[6][2],   # Green
    "Nematodes": Category10[6][3],  # Red
    "Marchantia/Physcomitrium": Category10[6][4],  # Purple
    "Radish": Category10[6][5]  # Brown
}


def create_bokeh_panel(df, method):
    """Create a Bokeh panel for a given dimensionality reduction method"""
    
    x_col = f'x_{method}'
    y_col = f'y_{method}'
    
    source_data = df[[x_col, y_col, 'name', 'group', 'color']].copy()
    source_data = source_data.rename(columns={x_col: 'x', y_col: 'y'})
    source_proteome = ColumnDataSource(source_data[source_data['group'] == 'proteome'])
    source_positives = ColumnDataSource(source_data[source_data['group'] != 'proteome'])
    
    # Create figure
    p = figure(
        width=1000,
        height=800,
        title=f"{method} Projection - Colored by Positive Type",
        tools="pan,wheel_zoom,box_zoom,reset,save,tap",
        active_scroll="wheel_zoom"
    )
    
    scatter_proteome = p.circle(
        'x', 'y',
        source=source_proteome,
        size=4,
        alpha=0.3,
        color='color',
        legend_label="Proteome"
    )
    
    scatter_positives = p.circle(
        'x', 'y',
        source=source_positives,
        size=7,
        alpha=0.8,
        color='color',
        legend_field='group'
    )
    
    hover = HoverTool(
        renderers=[scatter_positives, scatter_proteome],
        tooltips=[
            ("Protein", "@name"),
            ("Group", "@group")
        ]
    )
    p.add_tools(hover)
    
    # Styling
    method_label = 't-SNE' if method == 'TSNE' else method
    p.xaxis.axis_label = f"{method_label} Dimension 1"
    p.yaxis.axis_label = f"{method_label} Dimension 2"
    p.legend.location = "top_right"
    p.legend.click_policy = "hide"
    p.legend.label_text_font_size = "9pt"
    p.legend.glyph_height = 10 
    p.legend.glyph_width = 10  
    p.legend.spacing = 1        
    p.legend.padding = 5      
    p.legend.margin = 5         
    
    return TabPanel(child=p, title=method_label)


def process_model(model_name, checkpoint_dir, output_dir):
    """Process a single model (ESM2 or ProtT5)"""
    
    print("\n" + "=" * 70)
    print(f"PROCESSING: {model_name}")
    print("=" * 70)
    
    os.makedirs(output_dir, exist_ok=True)
    
    # LOAD EMBEDDINGS FROM CHECKPOINTS
    print("Loading embeddings from checkpoints...")
    checkpoint_files = [f for f in os.listdir(checkpoint_dir) if f.endswith('_embeddings.pkl')]
    dfs = []
    for ckpt_file in checkpoint_files:
        with open(os.path.join(checkpoint_dir, ckpt_file), 'rb') as f:
            df = pickle.load(f)
            dfs.append(df)
            print(f"  Loaded {ckpt_file}: {len(df)} sequences")
    
    df_combined = pd.concat(dfs, ignore_index=True)
    print(f"\nTotal sequences: {len(df_combined)}")
    
    df_combined["group"] = df_combined["label"].map({
        0: "proteome",
        1: "CLE-like",
        2: "GLV-like",
        3: "Nematodes",
        4: "Marchantia/Physcomitrium",
        5: "Radish"
    })
    
    print(f"Group distribution:\n{df_combined['group'].value_counts()}")
    df_combined["color"] = df_combined["group"].map(palette)
    

    # DIMENSIONALITY REDUCTION
    X_embeddings = np.vstack(df_combined["embedding"].values)
    print(f"\nEmbeddings shape: {X_embeddings.shape}")
    
    print("\nStep 1: PCA with elbow detection...")
    n_components_max = min(X_embeddings.shape[1], X_embeddings.shape[0] - 1)
    pca_full = PCA(n_components=n_components_max, random_state=RANDOM_STATE)
    X_pca_full = pca_full.fit_transform(X_embeddings)
    
    cumvar = np.cumsum(pca_full.explained_variance_ratio_)
    kn = KneeLocator(
        range(1, len(cumvar) + 1), 
        cumvar, 
        curve='concave', 
        direction='increasing',
        S=1.0
    )
    n_components_auto = kn.elbow if kn.elbow else 50
    X_pca = X_pca_full[:, :n_components_auto]
    print(f"  Using {n_components_auto} PCA components (variance: {cumvar[n_components_auto-1]:.4f})")
    
    # PCA 2D
    print("\nStep 2: Computing 2D projections...")
    print("  - PCA...")
    pca_2d = PCA(n_components=2, random_state=RANDOM_STATE)
    X_pca_2d = pca_2d.fit_transform(X_pca)
    df_combined['x_PCA'] = X_pca_2d[:, 0]
    df_combined['y_PCA'] = X_pca_2d[:, 1]
    
    # t-SNE 
    print("  - t-SNE (this may take a while)...")
    tsne = TSNE(n_components=2, random_state=RANDOM_STATE, perplexity=30, n_jobs=-1)
    X_tsne = tsne.fit_transform(X_pca)
    df_combined['x_TSNE'] = X_tsne[:, 0]
    df_combined['y_TSNE'] = X_tsne[:, 1]
    
    # UMAP 
    print("  - UMAP...")
    reducer = umap.UMAP(n_components=2, random_state=RANDOM_STATE, n_neighbors=15, min_dist=0.1)
    X_umap = reducer.fit_transform(X_pca)
    df_combined['x_UMAP'] = X_umap[:, 0]
    df_combined['y_UMAP'] = X_umap[:, 1]
    print("  Done!")
    
    print("\nStep 3: Creating Bokeh panels...")
    pca_panel = create_bokeh_panel(df_combined, "PCA")
    tsne_panel = create_bokeh_panel(df_combined, "TSNE")
    umap_panel = create_bokeh_panel(df_combined, "UMAP")
    
    tabs = Tabs(tabs=[pca_panel, tsne_panel, umap_panel])

    output_html = os.path.join(output_dir, 'visualization_by_positive_type.html')
    output_file(output_html, title=f"{model_name} - Colored by Positive Type")
    save(tabs)
    
    print(f"\n✓ Saved: {output_html}")
    
    return df_combined

# ================
# MAIN
# ================
if __name__ == "__main__":
    print("=" * 70)
    print("CREATING VISUALIZATIONS COLORED BY POSITIVE TYPE")
    print("=" * 70)
    
    for model_name, config in CONFIGS.items():
        process_model(
            model_name,
            config["checkpoint_dir"],
            config["output_dir"]
        )
    
    # SUMMARY
    print("\n" + "=" * 70)
    print("COMPLETE")
    print("=" * 70)
    print("\nOutput files:")
    for model_name, config in CONFIGS.items():
        print(f"\n{model_name}:")
        print(f"  - {config['output_dir']}/visualization_by_positive_type.html")
