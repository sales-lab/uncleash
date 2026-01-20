import pandas as pd
import numpy as np
import pickle
import os
import json
import re
from tqdm import tqdm
import matplotlib.pyplot as plt
from XGB_training import has_cle_related_in_name

# ===========================
# CONFIGURATION
# ===========================
BASE_DIR = "/mnt/projects/dibio/dgx/u0070/classifier/CLE_dgx"
#CLUSTERING_DIR = os.path.join(BASE_DIR, "clustering_analysis_maps_correct")
CLUSTERING_DIR = os.path.join(BASE_DIR, "clustering_analysis_T5_maps")
#XGB_DIR = os.path.join(BASE_DIR, "xgb_classifier_esm2_correct")
XGB_DIR = os.path.join(BASE_DIR, "xgb_classifier_T5_correct")
#PREDICTION_DIR = os.path.join(BASE_DIR, "esm2_cle_predictions_correct")
PREDICTION_DIR = os.path.join(BASE_DIR, "T5_cle_predictions_correct")
os.makedirs(PREDICTION_DIR, exist_ok=True)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

print("=" * 80)
print("NOVEL CLE PREDICTION ON CLUSTER 0")
print("=" * 80)
print(f"\nObjective: Apply trained XGBoost model to identify novel CLE candidates")
print(f"  - Target: All proteins in main cluster (cluster 0)")
print(f"  - Exclude: Known CLE/GLV proteins (identified by name)")
print(f"  - Filter: Word boundary regex to avoid false positives")

# ===========================
# STEP 1: LOAD TRAINED MODEL
# ===========================
print("\n" + "=" * 80)
print("STEP 1: Loading trained XGBoost model")
print("=" * 80)

model_path = os.path.join(XGB_DIR, 'xgb_model.pkl')
if not os.path.exists(model_path):
    raise FileNotFoundError(f"Model not found: {model_path}\nPlease train the model first!")

with open(model_path, 'rb') as f:
    model = pickle.load(f)

print(f"✓ Loaded model from: {model_path}")
print(f"  Model type: {type(model).__name__}")
print(f"  Number of trees: {model.n_estimators if hasattr(model, 'n_estimators') else 'N/A'}")

# Load training metadata to get main cluster ID
metadata_path = os.path.join(XGB_DIR, 'dataset_metadata.csv')
if os.path.exists(metadata_path):
    metadata = pd.read_csv(metadata_path)
    main_cluster = metadata[metadata['label'] == 'positive']['cluster'].mode()[0]
    print(f"✓ Main cluster (from training): {main_cluster}")
else:
    print("⚠️  Warning: Could not load training metadata, will determine main cluster from data")
    main_cluster = None

# ===========================
# STEP 2: LOAD CLUSTERING DATA
# ===========================
print("\n" + "=" * 80)
print("STEP 2: Loading clustering results")
print("=" * 80)

df_clusters = pd.read_csv(os.path.join(CLUSTERING_DIR, 'all_sequences_with_clusters.csv'))
print(f"✓ Loaded {len(df_clusters)} sequences with cluster assignments")

# Determine main cluster if not loaded from metadata
if main_cluster is None:
    positives = df_clusters[df_clusters['label'].isin([1, 2, 3, 4, 5])].copy()
    main_cluster = positives['cluster'].value_counts().idxmax()
    print(f"✓ Main cluster (determined from positives): {main_cluster}")

print(f"\nCluster distribution:")
cluster_counts = df_clusters['cluster'].value_counts().sort_index()
for cluster_id, count in cluster_counts.head(10).items():
    marker = " ← Main cluster" if cluster_id == main_cluster else ""
    print(f"  Cluster {cluster_id}: {count} sequences{marker}")
if len(cluster_counts) > 10:
    print(f"  ... and {len(cluster_counts) - 10} more clusters")

# ===========================
# STEP 3: IDENTIFY CANDIDATES
# ===========================
print("\n" + "=" * 80)
print("STEP 3: Identifying ALL candidate proteins in cluster {main_cluster}")
print("=" * 80)

# Get all proteins in main cluster
cluster_proteins = df_clusters[(df_clusters['cluster'] == main_cluster) &
                               (df_clusters['label'] == 0)].copy()
print(f"✓ Total proteome sequences in cluster {main_cluster}: {len(cluster_proteins)}")

# Distribution by proteome
print(f"\nDistribution by proteome:")
for ptype in sorted(cluster_proteins['type'].unique()):
    n = len(cluster_proteins[cluster_proteins['type'] == ptype])
    print(f"  {ptype}: {n}")

# Identify known CLE/GLV by name
print(f"\nApplying CLE-related name filter (with word boundaries)...")
cluster_proteins['has_cle_related'] = cluster_proteins['name'].apply(has_cle_related_in_name)
known_cle = cluster_proteins[cluster_proteins['has_cle_related']].copy()
candidates = cluster_proteins[~cluster_proteins['has_cle_related']].copy()

print(f"\n⚠️  Found {len(known_cle)} proteins with CLE-related in name (likely known):")
if len(known_cle) > 0:
    # Count by proteome
    known_by_proteome = known_cle['type'].value_counts()
    for ptype, count in known_by_proteome.items():
        print(f"    {ptype}: {count}")
    
    print(f"\n  Examples:")
    for name in known_cle['name'].head(10):
        print(f"    - {name[:100]}")
    if len(known_cle) > 10:
        print(f"    ... and {len(known_cle)-10} more")

print(f"\n✓ Candidate breakdown:")
print(f"  - Known CLE/GLV (in names): {len(known_cle)}")
print(f"  - Unknown candidates: {len(candidates)}")

print(f"\n✓ Final candidates for prediction: {len(candidates)}")
print(f"\nCandidates by proteome:")
for ptype in sorted(candidates['type'].unique()):
    n = len(candidates[candidates['type'] == ptype])
    print(f"  {ptype}: {n}")

# ===========================
# STEP 4: LOAD EMBEDDINGS
# ===========================
print("\n" + "=" * 80)
print("STEP 4: Loading embeddings for candidates")
print("=" * 80)

CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints_T5")
#CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")
checkpoint_files = sorted([f for f in os.listdir(CHECKPOINT_DIR) if f.endswith('_embeddings.pkl')])

print(f"Loading embeddings from {len(checkpoint_files)} checkpoint files...")
dfs_embeddings = []
for ckpt_file in tqdm(checkpoint_files, desc="Loading embeddings"):
    with open(os.path.join(CHECKPOINT_DIR, ckpt_file), 'rb') as f:
        df_emb = pickle.load(f)
        dfs_embeddings.append(df_emb)

df_embeddings = pd.concat(dfs_embeddings, ignore_index=True)
print(f"✓ Loaded {len(df_embeddings)} embeddings")

# Merge with candidates
candidates = candidates.merge(df_embeddings[['name', 'embedding']], on='name', how='left')

# Check for missing embeddings
n_missing = candidates['embedding'].isna().sum()
if n_missing > 0:
    print(f"⚠️  Warning: {n_missing} candidates missing embeddings, dropping...")
    candidates = candidates.dropna(subset=['embedding'])

print(f"✓ Final candidates with embeddings: {len(candidates)}")

# ===========================
# STEP 5: PREDICT
# ===========================
print("\n" + "=" * 80)
print("STEP 5: Predicting CLE probability for ALL cluster {main_cluster} candidates")
print("=" * 80)

# Extract embeddings
X_candidates = np.vstack(candidates['embedding'].values)
print(f"✓ Extracted embeddings: {X_candidates.shape}")

# Predict
print("Running predictions...")
y_pred_proba = model.predict_proba(X_candidates)[:, 1]
y_pred = model.predict(X_candidates)

print(f"\n✓ Predictions complete!")

# Add predictions to dataframe
candidates['cle_probability'] = y_pred_proba
candidates['predicted_cle'] = y_pred

# Summary statistics
print(f"\nPrediction summary:")
n_predicted_cle = (y_pred == 1).sum()
print(f"  - Predicted as CLE (threshold=0.5): {n_predicted_cle} ({n_predicted_cle/len(candidates)*100:.1f}%)")
print(f"  - Predicted as non-CLE: {(y_pred == 0).sum()} ({(y_pred == 0).sum()/len(candidates)*100:.1f}%)")

# Probability distribution
high_conf = (y_pred_proba >= 0.9).sum()
medium_conf = ((y_pred_proba >= 0.7) & (y_pred_proba < 0.9)).sum()
low_conf = ((y_pred_proba >= 0.5) & (y_pred_proba < 0.7)).sum()
very_low = (y_pred_proba < 0.5).sum()

print(f"\nProbability distribution:")
print(f"  - Very high (≥0.9): {high_conf}")
print(f"  - High (≥0.7): {medium_conf}")
print(f"  - Medium (0.5-0.7): {low_conf}")
print(f"  - Low (<0.5): {very_low}")

print(f"\nProbability statistics:")
print(f"  - Max: {y_pred_proba.max():.4f}")
print(f"  - Mean: {y_pred_proba.mean():.4f}")
print(f"  - Median: {np.median(y_pred_proba):.4f}")
print(f"  - Min: {y_pred_proba.min():.4f}")

# ===========================
# STEP 6: ANALYZE BY PROTEOME
# ===========================
print("\n" + "=" * 80)
print("STEP 6: Analyzing predictions by proteome")
print("=" * 80)

high_conf_candidates = candidates[candidates['cle_probability'] >= 0.9].copy()
medium_conf_candidates = candidates[(candidates['cle_probability'] >= 0.7) & 
                                   (candidates['cle_probability'] < 0.9)].copy()

print(f"\nHigh-confidence candidates (prob ≥ 0.9) by proteome:")
if len(high_conf_candidates) > 0:
    for ptype in sorted(high_conf_candidates['type'].unique()):
        n = len(high_conf_candidates[high_conf_candidates['type'] == ptype])
        print(f"  {ptype}: {n}")
else:
    print("  None found")

print(f"\nMedium-confidence candidates (prob 0.7-0.9) by proteome:")
if len(medium_conf_candidates) > 0:
    for ptype in sorted(medium_conf_candidates['type'].unique()):
        n = len(medium_conf_candidates[medium_conf_candidates['type'] == ptype])
        print(f"  {ptype}: {n}")
else:
    print("  None found")

# ===========================
# STEP 7: TOP CANDIDATES
# ===========================
print("\n" + "=" * 80)
print("STEP 7: Extracting top novel CLE candidates")
print("=" * 80)

print(f"\n✓ High confidence candidates (prob ≥ 0.9): {len(high_conf_candidates)}")

if len(high_conf_candidates) > 0:
    # Sort by probability
    top_candidates = high_conf_candidates.sort_values('cle_probability', ascending=False)
    
    print(f"\nTop 20 high-confidence candidates:")
    print(f"{'Rank':<6}{'Probability':<12}{'Proteome':<30}{'Protein Name':<80}")
    print("-" * 128)
    
    for rank, (idx, row) in enumerate(top_candidates.head(20).iterrows(), 1):
        proteome = row['type'].replace('fasta_file_', '').replace('fasta:', '')
        name_short = row['name'][:80] + ('...' if len(row['name']) > 80 else '')
        print(f"{rank:<6}{row['cle_probability']:<12.4f}{proteome:<30}{name_short:<80}")

print(f"\n✓ Medium confidence candidates (prob 0.7-0.9): {len(medium_conf_candidates)}")

# ===========================
# STEP 8: SAVE RESULTS
# ===========================
print("\n" + "=" * 80)
print("STEP 8: Saving prediction results")
print("=" * 80)

# Save all predictions
output_cols = ['name', 'cluster', 'type', 'cle_probability', 'predicted_cle']
candidates[output_cols].to_csv(os.path.join(PREDICTION_DIR, 'all_predictions.csv'), index=False)
print(f"✓ Saved: all_predictions.csv ({len(candidates)} candidates)")

# Save high confidence candidates
if len(high_conf_candidates) > 0:
    high_conf_candidates[output_cols].sort_values('cle_probability', ascending=False).to_csv(
        os.path.join(PREDICTION_DIR, 'high_confidence_candidates.csv'), index=False
    )
    print(f"✓ Saved: high_confidence_candidates.csv ({len(high_conf_candidates)} candidates)")
    
    # Save just IDs for easy extraction
    with open(os.path.join(PREDICTION_DIR, 'high_confidence_ids.txt'), 'w') as f:
        for name in high_conf_candidates['name']:
            f.write(f"{name}\n")
    print(f"✓ Saved: high_confidence_ids.txt")
    
    # Save by proteome
    for ptype in sorted(high_conf_candidates['type'].unique()):
        proteome_data = high_conf_candidates[high_conf_candidates['type'] == ptype]
        if len(proteome_data) > 0:
            proteome_name = ptype.replace('fasta_file_', '').replace('fasta:', '')
            proteome_data[output_cols].sort_values('cle_probability', ascending=False).to_csv(
                os.path.join(PREDICTION_DIR, f'high_conf_{proteome_name}.csv'), index=False
            )
            print(f"  ✓ Saved: high_conf_{proteome_name}.csv ({len(proteome_data)} candidates)")

# Save medium confidence candidates
if len(medium_conf_candidates) > 0:
    medium_conf_candidates[output_cols].sort_values('cle_probability', ascending=False).to_csv(
        os.path.join(PREDICTION_DIR, 'medium_confidence_candidates.csv'), index=False
    )
    print(f"✓ Saved: medium_confidence_candidates.csv ({len(medium_conf_candidates)} candidates)")

# Validate on known CLE/GLV
if len(known_cle) > 0:
    print(f"\n[Validation] Predicting on {len(known_cle)} known CLE/GLV in cluster {main_cluster}...")
    
    # Merge embeddings
    known_cle = known_cle.merge(df_embeddings[['name', 'embedding']], on='name', how='left')
    known_cle = known_cle.dropna(subset=['embedding'])
    
    if len(known_cle) > 0:
        X_known = np.vstack(known_cle['embedding'].values)
        y_known_proba = model.predict_proba(X_known)[:, 1]
        known_cle['cle_probability'] = y_known_proba
        
        print(f"  Known CLE/GLV probability statistics:")
        print(f"    - Mean: {y_known_proba.mean():.4f}")
        print(f"    - Median: {np.median(y_known_proba):.4f}")
        print(f"    - Min: {y_known_proba.min():.4f}")
        print(f"    - Max: {y_known_proba.max():.4f}")
        print(f"    - % with prob ≥ 0.9: {(y_known_proba >= 0.9).sum() / len(y_known_proba) * 100:.1f}%")
        print(f"    - % with prob ≥ 0.7: {(y_known_proba >= 0.7).sum() / len(y_known_proba) * 100:.1f}%")
        
        # Save validation results
        known_cle[['name', 'type', 'cle_probability']].sort_values('cle_probability', ascending=False).to_csv(
            os.path.join(PREDICTION_DIR, 'known_cle_validation.csv'), index=False
        )
        print(f"  ✓ Saved: known_cle_validation.csv")

# ===========================
# STEP 9: VISUALIZATIONS
# ===========================
print("\n" + "=" * 80)
print("STEP 9: Creating visualizations")
print("=" * 80)

# Create comprehensive visualization
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# 1. Probability distribution
axes[0, 0].hist(candidates['cle_probability'], bins=50, color='steelblue', alpha=0.7, edgecolor='black')
axes[0, 0].axvline(0.5, color='red', linestyle='--', linewidth=2, label='Threshold=0.5')
axes[0, 0].axvline(0.9, color='orange', linestyle='--', linewidth=2, label='High conf=0.9')
axes[0, 0].set_xlabel('CLE Probability', fontsize=12, fontweight='bold')
axes[0, 0].set_ylabel('Count', fontsize=12, fontweight='bold')
axes[0, 0].set_title(f'Probability Distribution\n(N={len(candidates)} candidates)', 
                     fontsize=14, fontweight='bold')
axes[0, 0].legend(fontsize=10)
axes[0, 0].grid(alpha=0.3, axis='y')

# 2. Cumulative distribution
sorted_probs = np.sort(candidates['cle_probability'])[::-1]
cumsum = np.arange(1, len(sorted_probs) + 1)
axes[0, 1].plot(sorted_probs, cumsum, linewidth=2.5, color='steelblue')
axes[0, 1].axvline(0.9, color='orange', linestyle='--', linewidth=2, label=f'0.9 ({high_conf} candidates)')
axes[0, 1].axvline(0.7, color='red', linestyle='--', linewidth=2, label=f'0.7 ({high_conf + medium_conf} candidates)')
axes[0, 1].set_xlabel('Probability Threshold', fontsize=12, fontweight='bold')
axes[0, 1].set_ylabel('Number of Candidates', fontsize=12, fontweight='bold')
axes[0, 1].set_title('Cumulative Candidate Count', fontsize=14, fontweight='bold')
axes[0, 1].legend(fontsize=10)
axes[0, 1].grid(alpha=0.3)

# 3. High-confidence by proteome
if len(high_conf_candidates) > 0:
    proteome_counts = high_conf_candidates['type'].value_counts()
    proteome_names = [p.replace('fasta_file_', '').replace('fasta:', '') for p in proteome_counts.index]
    
    axes[1, 0].barh(range(len(proteome_counts)), proteome_counts.values, 
                   color='steelblue', alpha=0.7, edgecolor='black')
    axes[1, 0].set_yticks(range(len(proteome_counts)))
    axes[1, 0].set_yticklabels(proteome_names, fontsize=10)
    axes[1, 0].set_xlabel('Number of Candidates', fontsize=12, fontweight='bold')
    axes[1, 0].set_title(f'High-Confidence Candidates by Proteome (prob≥0.9)\nTotal: {len(high_conf_candidates)}', 
                        fontsize=14, fontweight='bold')
    axes[1, 0].invert_yaxis()
    axes[1, 0].grid(alpha=0.3, axis='x')
    
    # Add counts on bars
    for i, v in enumerate(proteome_counts.values):
        axes[1, 0].text(v + 0.5, i, str(v), va='center', fontweight='bold')
else:
    axes[1, 0].text(0.5, 0.5, 'No high-confidence candidates', 
                   ha='center', va='center', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlim([0, 1])
    axes[1, 0].set_ylim([0, 1])
    axes[1, 0].axis('off')

# 4. Validation: Known CLE distribution
if len(known_cle) > 0 and 'cle_probability' in known_cle.columns:
    axes[1, 1].hist(known_cle['cle_probability'], bins=20, color='green', alpha=0.7, edgecolor='black',
                   label=f'Known CLE/GLV (n={len(known_cle)})')
    axes[1, 1].hist(candidates['cle_probability'], bins=20, color='steelblue', alpha=0.5, edgecolor='black',
                   label=f'Novel candidates (n={len(candidates)})')
    axes[1, 1].axvline(0.9, color='orange', linestyle='--', linewidth=2)
    axes[1, 1].set_xlabel('CLE Probability', fontsize=12, fontweight='bold')
    axes[1, 1].set_ylabel('Count', fontsize=12, fontweight='bold')
    axes[1, 1].set_title('Validation: Known CLE vs Novel Candidates', fontsize=14, fontweight='bold')
    axes[1, 1].legend(fontsize=10)
    axes[1, 1].grid(alpha=0.3, axis='y')
else:
    # Just show novel candidates
    axes[1, 1].hist(candidates['cle_probability'], bins=50, color='steelblue', alpha=0.7, edgecolor='black')
    axes[1, 1].axvline(0.9, color='orange', linestyle='--', linewidth=2, label='High conf=0.9')
    axes[1, 1].set_xlabel('CLE Probability', fontsize=12, fontweight='bold')
    axes[1, 1].set_ylabel('Count', fontsize=12, fontweight='bold')
    axes[1, 1].set_title('Novel Candidates Probability', fontsize=14, fontweight='bold')
    axes[1, 1].legend(fontsize=10)
    axes[1, 1].grid(alpha=0.3, axis='y')

# ===========================
# STEP 10: SAVE SUMMARY
# ===========================
print("\n" + "=" * 80)
print("STEP 10: Summary statistics")
print("=" * 80)

summary = {
    'input_data': {
        'total_cluster_sequences': int(len(cluster_proteins)),
        'known_cle_glv': int(len(known_cle)),
        'unknown_candidates': int(len(candidates)),
        'main_cluster': int(main_cluster)
    },
    'predictions': {
        'high_confidence_0.9': int(high_conf),
        'medium_confidence_0.7-0.9': int(medium_conf),
        'low_confidence_0.5-0.7': int(low_conf),
        'below_threshold': int(very_low),
        'probability_stats': {
            'mean': float(y_pred_proba.mean()),
            'median': float(np.median(y_pred_proba)),
            'min': float(y_pred_proba.min()),
            'max': float(y_pred_proba.max())
        }
    },
    'by_proteome': {
        'high_confidence': high_conf_candidates['type'].value_counts().to_dict() if len(high_conf_candidates) > 0 else {},
        'medium_confidence': medium_conf_candidates['type'].value_counts().to_dict() if len(medium_conf_candidates) > 0 else {}
    }
}

# Add validation stats if available
if len(known_cle) > 0 and 'cle_probability' in known_cle.columns:
    summary['validation'] = {
        'n_known_cle': int(len(known_cle)),
        'mean_probability': float(known_cle['cle_probability'].mean()),
        'median_probability': float(known_cle['cle_probability'].median()),
        'percent_above_0.9': float((known_cle['cle_probability'] >= 0.9).sum() / len(known_cle) * 100),
        'percent_above_0.7': float((known_cle['cle_probability'] >= 0.7).sum() / len(known_cle) * 100)
    }

with open(os.path.join(PREDICTION_DIR, 'prediction_summary.json'), 'w') as f:
    json.dump(summary, f, indent=2)
print(f"✓ Saved: prediction_summary.json")

# ===========================
# FINAL SUMMARY
# ===========================
print("\n" + "=" * 80)
print("PREDICTION COMPLETE")
print("=" * 80)

print(f"\nInput data:")
print(f"  - Total sequences in cluster {main_cluster}: {len(cluster_proteins)}")
print(f"  - Known CLE/GLV (with names): {len(known_cle)}")
print(f"  - Unknown candidates: {len(candidates)}")

print(f"\nPrediction results:")
print(f"  - High confidence (≥0.9): {high_conf} ({high_conf/len(candidates)*100:.1f}%)")
print(f"  - Medium confidence (0.7-0.9): {medium_conf} ({medium_conf/len(candidates)*100:.1f}%)")
print(f"  - Low confidence (<0.7): {len(candidates) - high_conf - medium_conf}")

if len(high_conf_candidates) > 0:
    print(f"\nTop 5 proteomes with high-confidence candidates:")
    proteome_counts = high_conf_candidates['type'].value_counts()
    for i, (ptype, count) in enumerate(proteome_counts.head(5).items(), 1):
        proteome_name = ptype.replace('fasta_file_', '').replace('fasta:', '')
        print(f"  {i}. {proteome_name}: {count}")

if len(known_cle) > 0 and 'cle_probability' in known_cle.columns:
    print(f"\nValidation on known CLE/GLV:")
    print(f"  - Total known: {len(known_cle)}")
    print(f"  - Mean probability: {known_cle['cle_probability'].mean():.4f}")
    print(f"  - % with prob ≥ 0.9: {(known_cle['cle_probability'] >= 0.9).sum() / len(known_cle) * 100:.1f}%")
    if known_cle['cle_probability'].mean() > 0.95:
        print(f"  ✅ Model correctly identifies known CLE/GLV with high confidence!")
    else:
        print(f"  ⚠️  Some known CLE/GLV have lower probability - check known_cle_validation.csv")

print(f"\nOutput files saved in: {PREDICTION_DIR}/")
print(f"  Main results:")
print(f"    ├─ all_predictions.csv (all {len(candidates)} candidates)")
if len(high_conf_candidates) > 0:
    print(f"    ├─ high_confidence_candidates.csv ({len(high_conf_candidates)} candidates)")
    print(f"    ├─ high_confidence_ids.txt (protein IDs only)")
if len(medium_conf_candidates) > 0:
    print(f"    ├─ medium_confidence_candidates.csv ({len(medium_conf_candidates)} candidates)")
print(f"    └─ prediction_summary.json (statistics)")

if len(high_conf_candidates) > 0:
    print(f"\n  By proteome:")
    proteome_counts = high_conf_candidates['type'].value_counts()
    for ptype in sorted(proteome_counts.index):
        proteome_name = ptype.replace('fasta_file_', '').replace('fasta:', '')
        count = proteome_counts[ptype]
        print(f"    └─ high_conf_{proteome_name}.csv ({count} candidates)")

print(f"\n  Visualizations:")
print(f"    ├─ prediction_summary.png (4 panels)")
print(f"    └─ ranked_probabilities.png")

if len(known_cle) > 0 and 'cle_probability' in known_cle.columns:
    print(f"\n  Validation:")
    print(f"    └─ known_cle_validation.csv ({len(known_cle)} known CLE/GLV)")

print("\n" + "=" * 80)
print("NEXT STEPS")
print("=" * 80)
print("1. Review high_confidence_candidates.csv for top novel CLE candidates")
print("2. Extract sequences using high_confidence_ids.txt")
print("3. Perform motif analysis (MEME Suite) on high-confidence candidates")
print("4. Check for signal peptides (SignalP)")
print("5. Validate length distribution (~100-200 aa for CLE precursors)")
print("6. Prioritize candidates for experimental validation")

if len(high_conf_candidates) > 0:
    print("\nRecommended cutoffs for experimental validation:")
    n_95 = (candidates['cle_probability'] >= 0.95).sum()
    n_97 = (candidates['cle_probability'] >= 0.97).sum()
    n_99 = (candidates['cle_probability'] >= 0.99).sum()
    print(f"  - Probability ≥ 0.95: {n_95} candidates (more comprehensive)")
    print(f"  - Probability ≥ 0.97: {n_97} candidates (balanced)")
    print(f"  - Probability ≥ 0.99: {n_99} candidates (most confident)")
else:
    print("\n⚠️  No high-confidence candidates found!")
    print("   Consider:")
    print("   - Lowering threshold to 0.7")
    print("   - Checking model performance on test set")
    print("   - Reviewing training data quality")

print("=" * 80)
