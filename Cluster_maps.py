import pandas as pd
import numpy as np
import pickle
import os
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from kneed import KneeLocator
from sklearn.decomposition import PCA
from sklearn.neighbors import kneighbors_graph
from sklearn.metrics import adjusted_rand_score
import igraph as ig
from scipy.stats import entropy
import warnings
warnings.filterwarnings('ignore')

from sklearn.manifold import TSNE
import umap
from bokeh.plotting import figure, output_file, save
from bokeh.models import ColumnDataSource, HoverTool
from bokeh.palettes import Category20, Greys256
from bokeh.models.layouts import Tabs, TabPanel

# ===========================
# CONFIGURATION
# ===========================
#CHECKPOINT_DIR = "/mnt/projects/dibio/dgx/u0070/classifier/CLE_dgx/checkpoints"
CHECKPOINT_DIR = "/mnt/projects/dibio/dgx/u0070/classifier/CLE_dgx/checkpoints_T5"
#OUTPUT_DIR = "/mnt/projects/dibio/dgx/u0070/classifier/CLE_dgx/clustering_analysis_maps_correct"
OUTPUT_DIR = "/mnt/projects/dibio/dgx/u0070/classifier/CLE_dgx/clustering_analysis_T5_maps"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Parameters
K_RANGE = [10, 15, 20, 30, 50, 100]
N_STABILITY_ITER = 20 
SUBSAMPLE_FRAC = 0.8 
RANDOM_STATE = 42
N_SUBSAMPLE_STABILITY = 50000

np.random.seed(RANDOM_STATE)

# ===========================
# LOAD DATA
# ===========================
print("=" * 60)
print("STEP 1: Loading preprocessed embeddings")
print("=" * 60)

# Load all checkpoints and combine
checkpoint_files = [f for f in os.listdir(CHECKPOINT_DIR) if f.endswith('_embeddings.pkl')]
dfs = []
for ckpt_file in checkpoint_files:
    with open(os.path.join(CHECKPOINT_DIR, ckpt_file), 'rb') as f:
        df = pickle.load(f)
        dfs.append(df)
        print(f"Loaded {ckpt_file}: {len(df)} sequences")

df_combined = pd.concat(dfs, ignore_index=True)
print(f"\nTotal sequences: {len(df_combined)}")
print(f"Label distribution:\n{df_combined['label'].value_counts()}")

# Create group labels
df_combined["group"] = df_combined["label"].map({
    0: "proteome",
    1: "CLE-like (known)",
    2: "GLV-like (known)",
    3: "Nematodes (known)",
    4: "Marchantia/Physcomitrium (known)",
    5: "Radish (known, test)"
})

# Extract embeddings matrix
X_embeddings = np.vstack(df_combined["embedding"].values)
print(f"Embeddings shape: {X_embeddings.shape}")

# ===========================
# STEP 2: PCA WITH ELBOW DETECTION
# ===========================
print("\n" + "=" * 60)
print("STEP 2: PCA and elbow detection")
print("=" * 60)

# Compute full PCA (up to min of 2560 or n_samples-1)
n_components_max = min(2560, X_embeddings.shape[0] - 1)
print(f"Computing PCA with up to {n_components_max} components...")

pca_full = PCA(n_components=n_components_max, random_state=RANDOM_STATE)
X_pca_full = pca_full.fit_transform(X_embeddings)

# Calculate cumulative variance
explained_var = pca_full.explained_variance_ratio_
cumvar = np.cumsum(explained_var)

# Automatic elbow detection with Kneedle
kn = KneeLocator(
    range(1, len(cumvar) + 1), 
    cumvar, 
    curve='concave', 
    direction='increasing',
    S=1.0
)
n_components_auto = kn.elbow if kn.elbow else 50  # fallback to 50 if no elbow found

print(f"Kneedle detected elbow at: {n_components_auto} components")
print(f"Variance explained at elbow: {cumvar[n_components_auto-1]:.4f}")

# Plot elbow
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Cumulative variance
axes[0].plot(range(1, len(cumvar) + 1), cumvar, 'b-', linewidth=2)
axes[0].axvline(n_components_auto, color='red', linestyle='--', 
                label=f'Elbow at PC{n_components_auto}')
axes[0].axhline(0.95, color='gray', linestyle=':', label='95% variance')
axes[0].set_xlabel('Number of Principal Components', fontsize=12)
axes[0].set_ylabel('Cumulative Explained Variance', fontsize=12)
axes[0].set_title('PCA Elbow Plot', fontsize=14, fontweight='bold')
axes[0].legend()
axes[0].grid(alpha=0.3)

# Individual variance (first 100 PCs)
n_show = min(100, len(explained_var))
axes[1].bar(range(1, n_show + 1), explained_var[:n_show], color='steelblue', alpha=0.7)
axes[1].set_xlabel('Principal Component', fontsize=12)
axes[1].set_ylabel('Explained Variance Ratio', fontsize=12)
axes[1].set_title(f'Individual PC Variance (first {n_show})', fontsize=14, fontweight='bold')
axes[1].grid(alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'pca_elbow_plot.png'), dpi=300, bbox_inches='tight')
print(f"Saved: {OUTPUT_DIR}/pca_elbow_plot.png")
plt.close()

# Use selected number of components
X_pca = X_pca_full[:, :n_components_auto]
print(f"\nUsing {n_components_auto} PCs for downstream analysis")
print(f"Final PCA shape: {X_pca.shape}")

# Nel tuo file cluster_cle.py, modifica solo lo STEP 3:

# ===========================
# STEP 3: CLUSTERING STABILITY ANALYSIS
# ===========================
print("\n" + "=" * 60)
print("STEP 3: Clustering stability analysis (Zappia method)")
print("=" * 60)

# Subsample for stability analysis if dataset is too large
if X_pca.shape[0] > N_SUBSAMPLE_STABILITY:
    print(f"Dataset has {X_pca.shape[0]} samples, subsampling to {N_SUBSAMPLE_STABILITY} for stability analysis...")
    idx_stability = np.random.choice(X_pca.shape[0], N_SUBSAMPLE_STABILITY, replace=False)
    X_pca_stability = X_pca[idx_stability]
    print(f"Using subsampled data of shape {X_pca_stability.shape} for stability analysis")
else:
    X_pca_stability = X_pca
    print(f"Using full dataset of shape {X_pca_stability.shape} for stability analysis")

def perform_leiden_clustering(X, k):
    """Perform Leiden clustering on k-NN graph"""
    # Build k-NN graph
    A = kneighbors_graph(X, k, mode='connectivity', include_self=False)
    
    # Convert to igraph
    sources, targets = A.nonzero()
    edgelist = list(zip(sources.tolist(), targets.tolist()))
    g = ig.Graph(n=X.shape[0], edges=edgelist, directed=False)
    
    # Leiden clustering
    partition = g.community_leiden(objective_function='modularity')
    
    return np.array(partition.membership)

def stability_analysis(X, k_values, n_iter=50, subsample_frac=0.8):
    """
    Perform clustering stability analysis following Zappia et al.
    For each k, subsample data multiple times and compute ARI between clusterings
    """
    results = []
    
    for k in k_values:
        print(f"\nTesting k={k}...")
        ari_scores = []
        
        # Perform multiple subsampling iterations
        for i in tqdm(range(n_iter), desc=f"Stability k={k}"):
            # Subsample indices
            n_samples = X.shape[0]
            n_subsample = int(n_samples * subsample_frac)
            
            # Two independent subsamples
            idx1 = np.random.choice(n_samples, n_subsample, replace=False)
            idx2 = np.random.choice(n_samples, n_subsample, replace=False)
            
            # Find intersection (proteins in both subsamples)
            idx_intersect = np.intersect1d(idx1, idx2)
            
            if len(idx_intersect) < 100:  # skip if too few overlapping samples
                continue
            
            # Cluster both subsamples
            clusters1 = perform_leiden_clustering(X[idx1], k)
            clusters2 = perform_leiden_clustering(X[idx2], k)
            
            # Map intersection indices back to subsample indices
            map1 = {orig: sub for sub, orig in enumerate(idx1)}
            map2 = {orig: sub for sub, orig in enumerate(idx2)}
            
            sub_idx1 = [map1[i] for i in idx_intersect]
            sub_idx2 = [map2[i] for i in idx_intersect]
            
            # Calculate ARI on intersection
            ari = adjusted_rand_score(clusters1[sub_idx1], clusters2[sub_idx2])
            ari_scores.append(ari)
        
        # Summary statistics
        median_ari = np.median(ari_scores)
        mean_ari = np.mean(ari_scores)
        std_ari = np.std(ari_scores)
        
        # Get one clustering for counting clusters
        full_clusters = perform_leiden_clustering(X, k)
        n_clusters = len(np.unique(full_clusters))
        
        results.append({
            'k': k,
            'median_ari': median_ari,
            'mean_ari': mean_ari,
            'std_ari': std_ari,
            'n_clusters': n_clusters
        })
        
        print(f"k={k}: median ARI={median_ari:.3f}, mean ARI={mean_ari:.3f}, "
              f"std={std_ari:.3f}, n_clusters={n_clusters}")
    
    return pd.DataFrame(results)

# Run stability analysis on subsampled data
print(f"Testing k values: {K_RANGE}")
print(f"Iterations per k: {N_STABILITY_ITER}")
print(f"Subsample fraction: {SUBSAMPLE_FRAC}")

stability_results = stability_analysis(X_pca_stability, K_RANGE, N_STABILITY_ITER, SUBSAMPLE_FRAC)

# Save results
stability_results.to_csv(os.path.join(OUTPUT_DIR, 'stability_results.csv'), index=False)
print(f"\nSaved: {OUTPUT_DIR}/stability_results.csv")

# Plot stability results
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# ARI vs k
axes[0].errorbar(stability_results['k'], stability_results['median_ari'], 
                 yerr=stability_results['std_ari'], 
                 marker='o', capsize=5, capthick=2, linewidth=2, markersize=8)
axes[0].set_xlabel('k (number of neighbors)', fontsize=12)
axes[0].set_ylabel('Median ARI', fontsize=12)
axes[0].set_title('Clustering Stability vs k', fontsize=14, fontweight='bold')
axes[0].grid(alpha=0.3)
axes[0].set_xscale('log')

# Number of clusters vs k
axes[1].plot(stability_results['k'], stability_results['n_clusters'], 
             marker='s', linewidth=2, markersize=8, color='steelblue')
axes[1].set_xlabel('k (number of neighbors)', fontsize=12)
axes[1].set_ylabel('Number of clusters', fontsize=12)
axes[1].set_title('Number of Clusters vs k', fontsize=14, fontweight='bold')
axes[1].grid(alpha=0.3)
axes[1].set_xscale('log')

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'stability_analysis.png'), dpi=300, bbox_inches='tight')
print(f"Saved: {OUTPUT_DIR}/stability_analysis.png")
plt.close()

# Select optimal k (highest median ARI)
optimal_k = stability_results.loc[stability_results['median_ari'].idxmax(), 'k']
print(f"\n{'='*60}")
print(f"OPTIMAL k selected: {optimal_k}")
print(f"{'='*60}")

# ===========================
# STEP 4: FINAL CLUSTERING WITH OPTIMAL k
# ===========================
print("\n" + "=" * 60)
print("STEP 4: Final Leiden clustering with optimal k")
print("=" * 60)

print(f"Performing Leiden clustering with k={optimal_k}...")
final_clusters = perform_leiden_clustering(X_pca, int(optimal_k))
df_combined['cluster'] = final_clusters

n_clusters_final = len(np.unique(final_clusters))
print(f"Number of clusters: {n_clusters_final}")
print(f"Cluster sizes:\n{pd.Series(final_clusters).value_counts().sort_index()}")

# ===========================
# STEP 5: CLUSTER CHARACTERIZATION
# ===========================
print("\n" + "=" * 60)
print("STEP 5: Cluster characterization and analysis")
print("=" * 60)

# 5.1 Contingency matrix: cluster × group
print("\n5.1 Creating contingency matrix...")
contingency = pd.crosstab(
    df_combined['cluster'], 
    df_combined['group'],
    normalize='index'  # row percentages
)

# Add raw counts
contingency_counts = pd.crosstab(
    df_combined['cluster'], 
    df_combined['group']
)

# Save
contingency.to_csv(os.path.join(OUTPUT_DIR, 'contingency_percentages.csv'))
contingency_counts.to_csv(os.path.join(OUTPUT_DIR, 'contingency_counts.csv'))
print(f"Saved contingency tables to {OUTPUT_DIR}")

# 5.2 Calculate enrichment metrics
print("\n5.2 Calculating cluster enrichment metrics...")

positive_groups = [g for g in df_combined['group'].unique() if 'known' in g]
# Exclude test set from enrichment calculation
positive_groups_training = [g for g in positive_groups if 'test' not in g]

enrichment_metrics = []
for cluster_id in sorted(df_combined['cluster'].unique()):
    cluster_data = df_combined[df_combined['cluster'] == cluster_id]
    total_in_cluster = len(cluster_data)
    
    # Count positives (excluding test)
    positives_training = cluster_data[cluster_data['group'].isin(positive_groups_training)]
    n_positives_training = len(positives_training)
    pct_positives_training = (n_positives_training / total_in_cluster) * 100
    
    # Count all positives (including test for validation)
    positives_all = cluster_data[cluster_data['group'].isin(positive_groups)]
    n_positives_all = len(positives_all)
    
    # Count proteome (negatives)
    n_proteome = len(cluster_data[cluster_data['label'] == 0])
    
    # Calculate entropy of positive categories (concentration measure)
    if n_positives_training > 0:
        pos_dist = positives_training['group'].value_counts(normalize=True)
        H = entropy(pos_dist)
    else:
        H = np.nan
    
    # Check for test set presence
    n_test = len(cluster_data[cluster_data['label'] == 5])
    
    enrichment_metrics.append({
        'cluster': cluster_id,
        'total_size': total_in_cluster,
        'n_proteome': n_proteome,
        'n_positives_training': n_positives_training,
        'pct_positives_training': pct_positives_training,
        'n_positives_all': n_positives_all,
        'n_test': n_test,
        'entropy': H
    })

enrichment_df = pd.DataFrame(enrichment_metrics).sort_values('pct_positives_training', ascending=False)
enrichment_df.to_csv(os.path.join(OUTPUT_DIR, 'cluster_enrichment.csv'), index=False)
print(f"Saved: {OUTPUT_DIR}/cluster_enrichment.csv")

print("\nTop 10 clusters by positive enrichment:")
print(enrichment_df.head(10).to_string())

# 5.3 Sanity check: proteome distribution
print("\n5.3 Sanity check: Proteome species distribution per cluster...")

proteome_data = df_combined[df_combined['label'] == 0]
proteome_dist = pd.crosstab(
    proteome_data['cluster'],
    proteome_data['type'],
    normalize='index'
) * 100

# Check for species-specific clusters (>80% from one proteome)
species_specific = (proteome_dist.max(axis=1) > 80).sum()
print(f"Clusters with >80% from single proteome: {species_specific}/{len(proteome_dist)}")

if species_specific > 0:
    print("⚠️  WARNING: Some clusters are species-specific!")
    problematic = proteome_dist[proteome_dist.max(axis=1) > 80]
    print(problematic)
else:
    print("✓ No strong species-specific clustering detected")

proteome_dist.to_csv(os.path.join(OUTPUT_DIR, 'proteome_distribution.csv'))

# ===========================
# STEP 6: IDENTIFY INTERESTING CLUSTERS
# ===========================
print("\n" + "=" * 60)
print("STEP 6: Identifying interesting clusters")
print("=" * 60)

# Define thresholds
ENRICHMENT_THRESHOLD = 5.0  # minimum % of positives
MIN_POSITIVES = 10  # minimum absolute number of positives
MAX_ENTROPY = 1.5  # maximum entropy (lower = more concentrated)

interesting_clusters = enrichment_df[
    (enrichment_df['pct_positives_training'] >= ENRICHMENT_THRESHOLD) &
    (enrichment_df['n_positives_training'] >= MIN_POSITIVES) &
    (enrichment_df['entropy'] <= MAX_ENTROPY)
]['cluster'].values

print(f"\nInteresting clusters (enriched & concentrated):")
print(f"Thresholds: ≥{ENRICHMENT_THRESHOLD}% positives, ≥{MIN_POSITIVES} positives, entropy ≤{MAX_ENTROPY}")
print(f"Found {len(interesting_clusters)} interesting clusters: {interesting_clusters}")

if len(interesting_clusters) > 0:
    print("\nDetails of interesting clusters:")
    print(enrichment_df[enrichment_df['cluster'].isin(interesting_clusters)].to_string())
else:
    print("⚠️  No clusters meet all criteria. Consider relaxing thresholds.")

# ===========================
# STEP 7: EXTRACT CANDIDATES
# ===========================
print("\n" + "=" * 60)
print("STEP 7: Extracting candidate proteins from interesting clusters")
print("=" * 60)

if len(interesting_clusters) > 0:
    # Extract proteome proteins from interesting clusters
    candidates = df_combined[
        (df_combined['cluster'].isin(interesting_clusters)) &
        (df_combined['label'] == 0)  # only proteome (negatives)
    ].copy()
    
    print(f"\nTotal candidate proteins: {len(candidates)}")
    print(f"Distribution by proteome:")
    print(candidates['type'].value_counts())
    
    # Save candidates
    candidates_output = candidates[['name', 'type', 'cluster', 'group']].copy()
    candidates_output.to_csv(os.path.join(OUTPUT_DIR, 'candidate_proteins.csv'), index=False)
    print(f"\nSaved: {OUTPUT_DIR}/candidate_proteins.csv")
    
    # Extract sequences for further analysis
    candidates_sequences = []
    for _, row in candidates.iterrows():
        # Extract sequence ID from name (assuming format like "sp|ID|NAME")
        seq_id = row['name'].split('|')[1] if '|' in row['name'] else row['name'].split()[0]
        candidates_sequences.append({
            'seq_id': seq_id,
            'full_name': row['name'],
            'cluster': row['cluster'],
            'proteome': row['type']
        })
    
    candidates_seq_df = pd.DataFrame(candidates_sequences)
    candidates_seq_df.to_csv(os.path.join(OUTPUT_DIR, 'candidate_sequences_ids.txt'), 
                            columns=['seq_id'], header=False, index=False)
    print(f"Saved sequence IDs: {OUTPUT_DIR}/candidate_sequences_ids.txt")
    
    # Summary by cluster
    print("\nCandidates per interesting cluster:")
    print(candidates.groupby('cluster').size().sort_values(ascending=False))
    
else:
    print("⚠️  No candidates extracted (no interesting clusters found)")

# ===========================
# STEP 8: VALIDATION WITH TEST SET
# ===========================
print("\n" + "=" * 60)
print("STEP 8: Validation with test set (Radish)")
print("=" * 60)

test_data = df_combined[df_combined['label'] == 5]
if len(test_data) > 0:
    print(f"Test set size: {len(test_data)}")
    print(f"Test set cluster distribution:")
    test_cluster_dist = test_data['cluster'].value_counts()
    print(test_cluster_dist)
    
    # Check overlap with interesting clusters
    test_in_interesting = test_data[test_data['cluster'].isin(interesting_clusters)]
    print(f"\nTest proteins in interesting clusters: {len(test_in_interesting)}/{len(test_data)} "
          f"({len(test_in_interesting)/len(test_data)*100:.1f}%)")
    
    if len(test_in_interesting) > 0:
        print("✓ Test set validation: PASSED (test positives found in interesting clusters)")
    else:
        print("⚠️  Test set validation: WARNING (no test positives in interesting clusters)")
else:
    print("No test set data found")

# ===========================
# STEP 9: INTERACTIVE VISUALIZATION
# ===========================
print("\n" + "=" * 60)
print("STEP 9: Creating interactive Bokeh visualization")
print("=" * 60)

# Save cluster assignments for future use
print("Saving cluster assignments...")
df_combined[['name', 'cluster', 'group', 'label', 'type']].to_csv(
    os.path.join(OUTPUT_DIR, 'all_sequences_with_clusters.csv'), 
    index=False
)
print(f"Saved: {OUTPUT_DIR}/all_sequences_with_clusters.csv")

# Identify cluster types for coloring
clusters_with_positives = enrichment_df[enrichment_df['n_positives_training'] > 0]['cluster'].values
clusters_no_positives = enrichment_df[enrichment_df['n_positives_training'] == 0]['cluster'].values

print(f"\nClusters with at least 1 positive: {len(clusters_with_positives)}")
print(f"Clusters with no positives: {len(clusters_no_positives)}")

# Create color mapping
n_positive_clusters = len(clusters_with_positives)
if n_positive_clusters <= 20:
    palette_positive = Category20[20][:n_positive_clusters]
else:
    palette_positive = [Category20[20][i % 20] for i in range(n_positive_clusters)]

cluster_color_map = {}
for i, cluster_id in enumerate(clusters_with_positives):
    cluster_color_map[cluster_id] = palette_positive[i]

gray_color = Greys256[150]
for cluster_id in clusters_no_positives:
    cluster_color_map[cluster_id] = gray_color

df_combined['cluster_type'] = df_combined['cluster'].apply(
    lambda x: 'has_positives' if x in clusters_with_positives else 'no_positives'
)
df_combined['cluster_color'] = df_combined['cluster'].map(cluster_color_map)

# Create cluster labels
cluster_labels = {}
for cluster_id in clusters_with_positives:
    n_pos = enrichment_df[enrichment_df['cluster'] == cluster_id]['n_positives_training'].values[0]
    pct_pos = enrichment_df[enrichment_df['cluster'] == cluster_id]['pct_positives_training'].values[0]
    cluster_labels[cluster_id] = f"Cluster {cluster_id} ({n_pos} pos, {pct_pos:.1f}%)"
for cluster_id in clusters_no_positives:
    cluster_labels[cluster_id] = "No positives"

df_combined['cluster_label'] = df_combined['cluster'].map(cluster_labels)

# Dimensionality reduction for visualization
# USE X_pca (already computed with n_components_auto PCs) instead of X_embeddings
print(f"\nComputing dimensionality reductions from {n_components_auto} PCA components...")

# PCA (2D) - from the already reduced space
print("  - PCA 2D...")
pca_2d = PCA(n_components=2, random_state=RANDOM_STATE)
X_pca_2d = pca_2d.fit_transform(X_pca)  
df_combined['x_PCA'] = X_pca_2d[:, 0]
df_combined['y_PCA'] = X_pca_2d[:, 1]
print(f"    Variance explained: {pca_2d.explained_variance_ratio_.sum():.2%}")

# t-SNE - from the PCA-reduced space
print("  - t-SNE (this may take a while)...")
tsne = TSNE(n_components=2, random_state=RANDOM_STATE, perplexity=30, n_jobs=-1)
X_tsne = tsne.fit_transform(X_pca)  
df_combined['x_TSNE'] = X_tsne[:, 0]
df_combined['y_TSNE'] = X_tsne[:, 1]

# UMAP - from the PCA-reduced space
print("  - UMAP...")
reducer = umap.UMAP(n_components=2, random_state=RANDOM_STATE, n_neighbors=15, min_dist=0.1)
X_umap = reducer.fit_transform(X_pca) 
df_combined['x_UMAP'] = X_umap[:, 0]
df_combined['y_UMAP'] = X_umap[:, 1]

print("Dimensionality reductions complete")

# Create Bokeh plots
def create_plot_panel(method, df):
    """Create a Bokeh panel for a given dimensionality reduction method"""
    
    source_data = df[[f'x_{method}', f'y_{method}', 'name', 'group', 'cluster', 
                      'cluster_label', 'cluster_type', 'cluster_color']].copy()
    source_data = source_data.rename(columns={
        f'x_{method}': 'x',
        f'y_{method}': 'y'
    })
    
    # Split sources for layering
    source_no_pos = ColumnDataSource(source_data[source_data['cluster_type'] == 'no_positives'])
    source_with_pos = ColumnDataSource(source_data[source_data['cluster_type'] == 'has_positives'])
    
    # Create figure
    p = figure(
        width=1000,
        height=800,
        title=f"{method} Projection - Colored by Cluster",
        tools="pan,wheel_zoom,box_zoom,reset,save,tap",
        active_scroll="wheel_zoom"
    )
    
    # Plot no positives (gray, background)
    scatter_no_pos = p.circle(
        'x', 'y',
        source=source_no_pos,
        size=4,
        alpha=0.3,
        color='cluster_color',
        legend_label="No positives"
    )
    
    # Plot with positives (colored, foreground)
    scatter_with_pos = p.circle(
        'x', 'y',
        source=source_with_pos,
        size=6,
        alpha=0.7,
        color='cluster_color',
        legend_field='cluster_label'
    )
    
    # Hover tool
    hover = HoverTool(
        renderers=[scatter_with_pos, scatter_no_pos],
        tooltips=[
            ("Protein", "@name"),
            ("Group", "@group"),
            ("Cluster", "@cluster"),
            ("Info", "@cluster_label")
        ]
    )
    p.add_tools(hover)
    
    # Styling
    p.xaxis.axis_label = f"{method} Dimension 1"
    p.yaxis.axis_label = f"{method} Dimension 2"
    p.legend.location = "top_right"
    p.legend.click_policy = "hide"
    p.legend.label_text_font_size = "8pt"
    p.legend.spacing = 1
    p.legend.padding = 5
    
    if len(clusters_with_positives) > 15:
        p.legend.max_height = 400
        p.legend.overflow = "auto"
    
    return TabPanel(child=p, title=method)

print("\nCreating Bokeh panels...")
pca_panel = create_plot_panel("PCA", df_combined)
tsne_panel = create_plot_panel("TSNE", df_combined)
umap_panel = create_plot_panel("UMAP", df_combined)

tabs = Tabs(tabs=[pca_panel, tsne_panel, umap_panel])

output_html = os.path.join(OUTPUT_DIR, 'clustering_visualization.html')
output_file(output_html, title="Clustering Visualization")
save(tabs)

print(f"\nSaved interactive visualization: {output_html}")


# ===========================
# FINAL SUMMARY
# ===========================
print("\n" + "=" * 80)

print(f"\nOutput files saved in: {OUTPUT_DIR}")
print(f"  - pca_elbow_plot.png")
print(f"  - stability_analysis.png")
print(f"  - stability_results.csv")
print(f"  - contingency_heatmap.png")
print(f"  - contingency_percentages.csv")
print(f"  - contingency_counts.csv")
print(f"  - cluster_enrichment.csv")
print(f"  - enrichment_analysis.png")
print(f"  - proteome_distribution.csv")
print(f"  - all_sequences_with_clusters.csv")
print(f"  - clustering_visualization.html")
if len(interesting_clusters) > 0:
    print(f"  - candidate_proteins.csv")
    print(f"  - candidate_sequences_ids.txt")
