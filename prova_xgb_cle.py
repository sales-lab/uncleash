import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report, confusion_matrix, roc_auc_score, 
                             precision_recall_curve, auc, roc_curve)
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import os
import json
import re
from tqdm import tqdm

# ===========================
# CONFIGURATION
# ===========================
BASE_DIR = "/mnt/projects/dibio/dgx/u0070/classifier/CLE_dgx"
#CLUSTERING_DIR = os.path.join(BASE_DIR, "clustering_analysis_maps_correct")
CLUSTERING_DIR = os.path.join(BASE_DIR, "clustering_analysis_T5_maps")
#XGB_DIR = os.path.join(BASE_DIR, "xgb_classifier_esm2_correct")
XGB_DIR = os.path.join(BASE_DIR, "xgb_classifier_T5_correct")
os.makedirs(XGB_DIR, exist_ok=True)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# Dataset parameters
N_NEGATIVES_HARD = 550  # from cluster 0 (Arabidopsis, no CLE/GLV names) for TRAINING
N_NEGATIVES_EASY = 500  # from distant clusters (all 13 proteomes) for TRAINING
# N_NEGATIVES_TEST_HARD will be ALL remaining hard negatives (automatically calculated)

print("=" * 80)
print("XGBoost CLE CLASSIFIER")
print("=" * 80)
print(f"\nStrategy:")
print(f"  - Positives: All known CLE/GLV (~548 training)")
print(f"  - Hard negatives (training): {N_NEGATIVES_HARD} from Arabidopsis cluster 0")
print(f"  - Easy negatives (training): {N_NEGATIVES_EASY} from distant clusters (all 13 proteomes)")
print(f"  - Hard negatives (test): ALL remaining from Arabidopsis cluster 0")
print(f"  - Test positives: Radish CLE")
print(f"  - Features: ESM2 embeddings (1024-dim)")
print(f"  - CLE-related filter: Applied to BOTH hard AND easy negatives (with word boundaries)")
print(f"  - Expected ratio: ~1:2 (positives:negatives)")

# ===========================
# CLE-RELATED NAME FILTER
# ===========================
def has_cle_related_in_name(name):
    """
    Check if protein name contains CLE or related peptide signal families.
    Uses word boundaries and context to avoid false positives.
    
    Examples that SHOULD match:
      - "CLE45", "CLE-like", "CLAVATA3/ESR (CLE)-related"
      - "GLV10", "GOLVEN 10"
      - "RGF3", "Root growth factor"
      - "CEP1", "Precursor of CEP"
      - "IDA", "IDA-LIKE 3", "Inflorescence Deficient in Abscission"
      - "EPF2", "Epidermal Patterning Factor"
    
    Examples that should NOT match:
      - "Nuclear protein" (contains 'cle' but not CLE)
      - "Peptidase" (contains 'ida' but not IDA)
      - "Receptor kinase" (contains 'cep' but not CEP)
    """
    name_lower = str(name).lower()
    
    # Patterns with word boundaries to avoid false positives
    patterns = [
        # CLE family
        r'\bcle\b',              # CLE as whole word
        r'\bcle\d',              # CLE followed by digit (CLE1, CLE45)
        r'\bcle-',               # CLE-like, CLE-related
        r'\(cle\)',              # (CLE) in names
        r'/cle\b',               # /CLE (as in CLAVATA3/CLE)
        
        # GLV/GOLVEN
        r'\bglv\b',              # GLV
        r'\bglv\d',              # GLV10
        r'\bgolven\b',           # GOLVEN spelled out
        
        # CLAVATA
        r'\bclavata',            # CLAVATA (any variant)
        r'\bclv\b',              # CLV abbreviation
        r'\bclv\d',              # CLV3
        
        # RGF family
        r'\brgf\b',              # RGF
        r'\brgf\d',              # RGF1, RGF3
        r'\brgf-',               # RGF-like
        r'root.*growth.*factor', # "Root growth factor" spelled out
        
        # CIF family
        r'\bcif1\b',             # CIF1
        r'\bcif2\b',             # CIF2
        r'\bcif-',               # CIF-like
        
        # IDA/IDL family - with word boundaries to avoid peptidase, oxidase
        r'\bida\b',              # IDA as whole word
        r'\bida\d',              # IDA1
        r'\bida-',               # IDA-like
        r'\bidl\b',              # IDL as whole word
        r'\bidl\d',              # IDL2, IDL3
        r'\bidl-',               # IDL-like
        r'inflorescence.*deficient.*abscission',  # Spelled out
        
        # CEP family - with word boundaries to avoid receptor
        r'\bcep\b',              # CEP as whole word
        r'\bcep\d',              # CEP1, CEP5
        r'\bcep-',               # CEP-like
        r'\bcepr\b',             # CEPR (CEP Receptor)
        r'c-terminally.*encoded.*peptide',  # Spelled out
        
        # EPF/EPL family
        r'\bepf\b',              # EPF
        r'\bepf\d',              # EPF1, EPF2
        r'\bepf-',               # EPF-like
        r'\bepl\b',              # EPL
        r'\bepl\d',              # EPL1
        r'\bepfl\b',             # EPFL variant
        r'epidermal.*patterning.*factor'  # Spelled out
    ]
    
    # Check if any pattern matches
    for pattern in patterns:
        if re.search(pattern, name_lower):
            return True
    
    return False

print("\n✓ CLE-related name filter defined (with word boundaries)")
print("  Filtering: CLE, GLV, CLAVATA, RGF, CIF1/2, IDA, IDL, CEP, EPF, EPL")
print("  Using regex patterns to avoid false positives (nuclear, peptidase, receptor, etc.)")

# ===========================
# STEP 1: LOAD DATA
# ===========================
print("\n" + "=" * 80)
print("STEP 1: Loading data")
print("=" * 80)

# Load clustering results
df_clusters = pd.read_csv(os.path.join(CLUSTERING_DIR, 'all_sequences_with_clusters.csv'))
print(f"✓ Loaded {len(df_clusters)} sequences with cluster assignments")

# Load embeddings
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

# Merge
df = df_clusters.merge(df_embeddings[['name', 'embedding']], on='name', how='left')
print(f"✓ Merged data: {len(df)} sequences")

# Check for missing embeddings
n_missing = df['embedding'].isna().sum()
if n_missing > 0:
    print(f"⚠️  Warning: {n_missing} sequences missing embeddings, dropping...")
    df = df.dropna(subset=['embedding'])

print(f"\nData summary:")
print(f"  Total sequences: {len(df)}")
print(f"  Embedding dimension: {df['embedding'].iloc[0].shape[0]}")
print(f"  Unique clusters: {df['cluster'].nunique()}")
print(f"  Unique types: {df['type'].nunique()}")

# ===========================
# STEP 2: IDENTIFY POSITIVES
# ===========================
print("\n" + "=" * 80)
print("STEP 2: Identifying positives")
print("=" * 80)

# All known CLE/GLV (labels 1-4, excluding test set label 5)
positives = df[df['label'].isin([1, 2, 3, 4])].copy()
print(f"✓ Total training positives: {len(positives)}")
print(f"  Distribution by group:")
for group in sorted(positives['group'].unique()):
    n = len(positives[positives['group'] == group])
    print(f"    {group}: {n}")

# Test set (Radish)
test_positives = df[df['label'] == 5].copy()
print(f"\n✓ Test positives (Radish): {len(test_positives)}")

# Find main cluster with positives
positive_cluster_counts = positives['cluster'].value_counts()
main_cluster = positive_cluster_counts.idxmax()
n_positives_in_main = positive_cluster_counts.max()
pct_positives_in_main = (n_positives_in_main / len(positives)) * 100

print(f"\n✓ Main cluster containing positives:")
print(f"  Cluster ID: {main_cluster}")
print(f"  N positives: {n_positives_in_main}/{len(positives)} ({pct_positives_in_main:.1f}%)")

# ===========================
# STEP 3: IDENTIFY NEGATIVES
# ===========================
print("\n" + "=" * 80)
print("STEP 3: Identifying negatives")
print("=" * 80)

# --- HARD NEGATIVES: Arabidopsis in main cluster ---
print(f"\n[1] Hard negatives from Arabidopsis cluster {main_cluster}")

# Filter by both label=0 AND type='fasta_file_Arabidopsis'
arabidopsis = df[(df['label'] == 0) & (df['type'] == 'fasta_file_Arabidopsis')].copy()
print(f"  Total Arabidopsis proteome (label=0, type=Arabidopsis): {len(arabidopsis)}")

arabidopsis_main_cluster = arabidopsis[arabidopsis['cluster'] == main_cluster].copy()
print(f"  Arabidopsis in cluster {main_cluster}: {len(arabidopsis_main_cluster)}")

# Filter out proteins with CLE-related names
print(f"  Applying CLE-related name filter (with word boundaries)...")
arabidopsis_main_cluster['has_cle_related'] = arabidopsis_main_cluster['name'].apply(has_cle_related_in_name)
n_with_cle_hard = arabidopsis_main_cluster['has_cle_related'].sum()

if n_with_cle_hard > 0:
    print(f"  ⚠️  Found {n_with_cle_hard} proteins with CLE-related names:")
    cle_names = arabidopsis_main_cluster[arabidopsis_main_cluster['has_cle_related']]['name'].tolist()
    for name in cle_names[:10]:
        print(f"      - {name[:100]}")
    if len(cle_names) > 10:
        print(f"      ... and {len(cle_names)-10} more")
    print(f"  Excluding these from negative pool...")

hard_negative_pool = arabidopsis_main_cluster[~arabidopsis_main_cluster['has_cle_related']].copy()
print(f"  ✓ Hard negative pool (after filtering): {len(hard_negative_pool)}")

# Check if we have enough
if len(hard_negative_pool) < N_NEGATIVES_HARD:
    print(f"  ⚠️  WARNING: Not enough hard negatives for training!")
    print(f"     Need: {N_NEGATIVES_HARD}, Have: {len(hard_negative_pool)}")
    print(f"     Using 70% for training, 30% for test")
    N_NEGATIVES_HARD = int(len(hard_negative_pool) * 0.7)
    print(f"     Adjusted: {N_NEGATIVES_HARD} train, {len(hard_negative_pool) - N_NEGATIVES_HARD} test")

# --- EASY NEGATIVES: Distant clusters from all proteomes ---
print(f"\n[2] Easy negatives from distant clusters (all 13 proteomes)")

# All proteomes (label 0), excluding main cluster
all_proteomes = df[df['label'] == 0].copy()
distant_pool = all_proteomes[all_proteomes['cluster'] != main_cluster].copy()

print(f"  Total proteome sequences: {len(all_proteomes)}")
print(f"  Sequences in distant clusters (before filter): {len(distant_pool)}")

# Apply CLE-related name filter to easy negatives
print(f"  Applying CLE-related name filter (with word boundaries)...")
distant_pool['has_cle_related'] = distant_pool['name'].apply(has_cle_related_in_name)
n_with_cle_easy = distant_pool['has_cle_related'].sum()

if n_with_cle_easy > 0:
    print(f"  ⚠️  Found {n_with_cle_easy} proteins with CLE-related names:")
    cle_names_easy = distant_pool[distant_pool['has_cle_related']]['name'].tolist()
    for name in cle_names_easy[:10]:
        print(f"      - {name[:100]}")
    if len(cle_names_easy) > 10:
        print(f"      ... and {len(cle_names_easy)-10} more")
    print(f"  Excluding these from negative pool...")

easy_negative_pool = distant_pool[~distant_pool['has_cle_related']].copy()
print(f"  ✓ Easy negative pool (after filtering): {len(easy_negative_pool)}")

# Distribution by proteome
print(f"  Distribution by proteome:")
for ptype in sorted(easy_negative_pool['type'].unique()):
    n = len(easy_negative_pool[easy_negative_pool['type'] == ptype])
    print(f"    {ptype}: {n}")

if len(easy_negative_pool) < N_NEGATIVES_EASY:
    print(f"  ⚠️  WARNING: Not enough easy negatives!")
    print(f"     Need: {N_NEGATIVES_EASY}, Have: {len(easy_negative_pool)}")
    N_NEGATIVES_EASY = len(easy_negative_pool)
    print(f"     Using all {N_NEGATIVES_EASY} available")

# --- SAMPLE NEGATIVES ---
print(f"\n[3] Sampling negatives")

# Hard negatives: sample N_NEGATIVES_HARD for training, ALL remaining for test
hard_negatives_train = hard_negative_pool.sample(n=N_NEGATIVES_HARD, random_state=RANDOM_STATE)
remaining_hard = hard_negative_pool.drop(hard_negatives_train.index)
hard_negatives_test = remaining_hard.copy()  # ALL remaining

N_NEGATIVES_TEST_HARD = len(hard_negatives_test)  # Calculate automatically

print(f"  Strategy:")
print(f"    - Hard train: {N_NEGATIVES_HARD} from Arabidopsis cluster {main_cluster}")
print(f"    - Hard test: {N_NEGATIVES_TEST_HARD} (ALL remaining) from Arabidopsis cluster {main_cluster}")
print(f"    - Easy train: {N_NEGATIVES_EASY} from distant clusters (all proteomes)")

# Easy negatives: sample for training
easy_negatives_train = easy_negative_pool.sample(n=N_NEGATIVES_EASY, random_state=RANDOM_STATE)

print(f"\n✓ Final negative samples:")
print(f"  Hard train: {len(hard_negatives_train)}")
print(f"  Hard test: {len(hard_negatives_test)} (all remaining)")
print(f"  Easy train: {len(easy_negatives_train)}")
print(f"    Easy train proteome distribution:")
for ptype in sorted(easy_negatives_train['type'].unique()):
    n = len(easy_negatives_train[easy_negatives_train['type'] == ptype])
    print(f"      {ptype}: {n}")

# ===========================
# STEP 4: CREATE TRAIN/TEST SETS
# ===========================
print("\n" + "=" * 80)
print("STEP 4: Creating train/test datasets")
print("=" * 80)

# Training set
train_positives = positives.copy()
train_negatives = pd.concat([hard_negatives_train, easy_negatives_train], ignore_index=True)

print(f"\nExtracting embeddings...")
X_train_pos = np.vstack(train_positives['embedding'].values)
y_train_pos = np.ones(len(train_positives))

X_train_neg = np.vstack(train_negatives['embedding'].values)
y_train_neg = np.zeros(len(train_negatives))

X_train = np.vstack([X_train_pos, X_train_neg])
y_train = np.concatenate([y_train_pos, y_train_neg])

# Shuffle
shuffle_idx = np.random.permutation(len(X_train))
X_train = X_train[shuffle_idx]
y_train = y_train[shuffle_idx]

print(f"\n✓ Training set:")
print(f"  Total samples: {len(X_train)}")
print(f"  Positives: {len(train_positives)} ({y_train.mean()*100:.1f}%)")
print(f"  Negatives: {len(train_negatives)} ({(1-y_train.mean())*100:.1f}%)")
print(f"    - Hard (cluster {main_cluster}): {len(hard_negatives_train)}")
print(f"    - Easy (distant): {len(easy_negatives_train)}")
print(f"  Feature dimension: {X_train.shape[1]}")
print(f"  Pos:Neg ratio: 1:{len(train_negatives)/len(train_positives):.2f}")

# Test set
test_negatives = hard_negatives_test.copy()

X_test_pos = np.vstack(test_positives['embedding'].values)
y_test_pos = np.ones(len(test_positives))

X_test_neg = np.vstack(test_negatives['embedding'].values)
y_test_neg = np.zeros(len(test_negatives))

X_test = np.vstack([X_test_pos, X_test_neg])
y_test = np.concatenate([y_test_pos, y_test_neg])

print(f"\n✓ Test set:")
print(f"  Total samples: {len(X_test)}")
print(f"  Positives: {len(test_positives)} (Radish) ({y_test.mean()*100:.1f}%)")
print(f"  Negatives: {len(test_negatives)} (hard, cluster {main_cluster}) ({(1-y_test.mean())*100:.1f}%)")

# Save metadata
print("\nSaving dataset metadata...")
train_metadata = pd.concat([
    train_positives[['name', 'group', 'cluster', 'type']].assign(set='train', label='positive'),
    train_negatives[['name', 'group', 'cluster', 'type']].assign(set='train', label='negative')
], ignore_index=True)
train_metadata['negative_type'] = train_metadata.apply(
    lambda x: 'hard' if x['label'] == 'negative' and x['cluster'] == main_cluster else 
              ('easy' if x['label'] == 'negative' else None), axis=1
)

test_metadata = pd.concat([
    test_positives[['name', 'group', 'cluster', 'type']].assign(set='test', label='positive'),
    test_negatives[['name', 'group', 'cluster', 'type']].assign(set='test', label='negative')
], ignore_index=True)
test_metadata['negative_type'] = 'hard'

metadata = pd.concat([train_metadata, test_metadata], ignore_index=True)
metadata.to_csv(os.path.join(XGB_DIR, 'dataset_metadata.csv'), index=False)
print(f"✓ Saved: dataset_metadata.csv")

# ===========================
# STEP 5: TRAIN XGBOOST
# ===========================
print("\n" + "=" * 80)
print("STEP 5: Training XGBoost classifier")
print("=" * 80)

# XGBoost parameters
xgb_params = {
    'objective': 'binary:logistic',
    'eval_metric': 'logloss',
    'max_depth': 6,
    'learning_rate': 0.1,
    'n_estimators': 200,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'random_state': RANDOM_STATE,
    'device': 'cuda',
    'tree_method': 'hist',
    'scale_pos_weight': len(train_negatives) / len(train_positives)  # Handle class imbalance
}

print("XGBoost parameters:")
for k, v in xgb_params.items():
    print(f"  {k}: {v}")

# Train with early stopping
X_train_split, X_val, y_train_split, y_val = train_test_split(
    X_train, y_train, test_size=0.2, random_state=RANDOM_STATE, stratify=y_train
)

print(f"\nValidation split for early stopping:")
print(f"  Train: {len(X_train_split)} ({y_train_split.mean()*100:.1f}% positive)")
print(f"  Validation: {len(X_val)} ({y_val.mean()*100:.1f}% positive)")

model = xgb.XGBClassifier(**xgb_params)

print("\nTraining with early stopping...")
model.fit(
    X_train_split, y_train_split,
    eval_set=[(X_val, y_val)],
    verbose=False
)

print(f"✓ Training complete!")
best_iteration = model.best_iteration if hasattr(model, 'best_iteration') else xgb_params['n_estimators']
print(f"  Best iteration: {best_iteration}")

# Re-train on full training set
print(f"\nRe-training on full training set with {best_iteration} trees...")
model_final = xgb.XGBClassifier(**{**xgb_params, 'n_estimators': best_iteration})
model_final.fit(X_train, y_train, verbose=False)

# Save model
model_path = os.path.join(XGB_DIR, 'xgb_model.pkl')
with open(model_path, 'wb') as f:
    pickle.dump(model_final, f)
print(f"✓ Saved model: {model_path}")

# ===========================
# STEP 6: EVALUATE
# ===========================
print("\n" + "=" * 80)
print("STEP 6: Model evaluation")
print("=" * 80)

# Predictions
y_train_pred = model_final.predict(X_train)
y_train_proba = model_final.predict_proba(X_train)[:, 1]

y_test_pred = model_final.predict(X_test)
y_test_proba = model_final.predict_proba(X_test)[:, 1]

# --- Training metrics ---
print("\n" + "="*50)
print("TRAINING SET PERFORMANCE")
print("="*50)
print(classification_report(y_train, y_train_pred, target_names=['Negative', 'Positive'], digits=4))
train_auc = roc_auc_score(y_train, y_train_proba)
print(f"AUC-ROC: {train_auc:.4f}")

# --- Test metrics ---
print("\n" + "="*50)
print("TEST SET PERFORMANCE")
print("="*50)
print(classification_report(y_test, y_test_pred, target_names=['Negative', 'Positive'], digits=4))
test_auc = roc_auc_score(y_test, y_test_proba)
print(f"AUC-ROC: {test_auc:.4f}")

# Detailed test set analysis
print("\nDetailed test set results:")
test_results = pd.DataFrame({
    'name': list(test_positives['name']) + list(test_negatives['name']),
    'true_label': ['Positive']*len(test_positives) + ['Negative']*len(test_negatives),
    'predicted_label': ['Positive' if p == 1 else 'Negative' for p in y_test_pred],
    'probability': y_test_proba,
    'correct': y_test == y_test_pred
})
test_results.to_csv(os.path.join(XGB_DIR, 'test_predictions.csv'), index=False)
print(f"✓ Saved detailed predictions: test_predictions.csv")

# Misclassified samples
misclassified = test_results[~test_results['correct']]
fp = pd.DataFrame()
fn = pd.DataFrame()

if len(misclassified) > 0:
    print(f"\n⚠️  Misclassified test samples: {len(misclassified)}")
    fp = misclassified[(misclassified['true_label']=='Negative') & (misclassified['predicted_label']=='Positive')]
    fn = misclassified[(misclassified['true_label']=='Positive') & (misclassified['predicted_label']=='Negative')]
    print(f"  False Positives: {len(fp)}")
    print(f"  False Negatives: {len(fn)}")
    
    if len(fn) > 0:
        print(f"\n  False Negative details:")
        for _, row in fn.iterrows():
            print(f"    - {row['name'][:80]}: prob={row['probability']:.4f}")
    
    if len(fp) > 0:
        print(f"\n  False Positive examples (first 5):")
        for _, row in fp.head(5).iterrows():
            print(f"    - {row['name'][:80]}: prob={row['probability']:.4f}")
else:
    print(f"\n✓ Perfect test set classification!")

# ===========================
# STEP 7: VISUALIZATIONS
# ===========================
print("\n" + "=" * 80)
print("STEP 7: Creating visualizations")
print("=" * 80)

# Confusion matrices
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

cm_train = confusion_matrix(y_train, y_train_pred)
sns.heatmap(cm_train, annot=True, fmt='d', cmap='Blues', ax=axes[0],
            xticklabels=['Negative', 'Positive'],
            yticklabels=['Negative', 'Positive'],
            cbar_kws={'label': 'Count'})
axes[0].set_title(f'Training Set\nAUC-ROC={train_auc:.4f}', fontweight='bold', fontsize=14)
axes[0].set_ylabel('True Label', fontsize=12)
axes[0].set_xlabel('Predicted Label', fontsize=12)

cm_test = confusion_matrix(y_test, y_test_pred)
sns.heatmap(cm_test, annot=True, fmt='d', cmap='Oranges', ax=axes[1],
            xticklabels=['Negative', 'Positive'],
            yticklabels=['Negative', 'Positive'],
            cbar_kws={'label': 'Count'})
axes[1].set_title(f'Test Set (Radish + Hard Negatives)\nAUC-ROC={test_auc:.4f}', 
                  fontweight='bold', fontsize=14)
axes[1].set_ylabel('True Label', fontsize=12)
axes[1].set_xlabel('Predicted Label', fontsize=12)

plt.tight_layout()
plt.savefig(os.path.join(XGB_DIR, 'confusion_matrices.png'), dpi=300, bbox_inches='tight')
print(f"✓ Saved: confusion_matrices.png")
plt.close()

# ROC curves
fpr_train, tpr_train, _ = roc_curve(y_train, y_train_proba)
fpr_test, tpr_test, _ = roc_curve(y_test, y_test_proba)

fig, ax = plt.subplots(figsize=(8, 8))
ax.plot(fpr_train, tpr_train, label=f'Training (AUC={train_auc:.4f})', linewidth=2.5, color='steelblue')
ax.plot(fpr_test, tpr_test, label=f'Test (AUC={test_auc:.4f})', linewidth=2.5, color='darkorange')
ax.plot([0, 1], [0, 1], 'k--', label='Random Classifier', linewidth=1.5, alpha=0.5)
ax.set_xlabel('False Positive Rate', fontsize=13, fontweight='bold')
ax.set_ylabel('True Positive Rate', fontsize=13, fontweight='bold')
ax.set_title('ROC Curves: CLE Classification', fontsize=15, fontweight='bold')
ax.legend(fontsize=12, loc='lower right')
ax.grid(alpha=0.3)
ax.set_xlim([0, 1])
ax.set_ylim([0, 1])

plt.tight_layout()
plt.savefig(os.path.join(XGB_DIR, 'roc_curves.png'), dpi=300, bbox_inches='tight')
print(f"✓ Saved: roc_curves.png")
plt.close()

# Precision-Recall curves
precision_train, recall_train, _ = precision_recall_curve(y_train, y_train_proba)
precision_test, recall_test, _ = precision_recall_curve(y_test, y_test_proba)

pr_auc_train = auc(recall_train, precision_train)
pr_auc_test = auc(recall_test, precision_test)

fig, ax = plt.subplots(figsize=(8, 8))
ax.plot(recall_train, precision_train, label=f'Training (AUC={pr_auc_train:.4f})', 
        linewidth=2.5, color='steelblue')
ax.plot(recall_test, precision_test, label=f'Test (AUC={pr_auc_test:.4f})', 
        linewidth=2.5, color='darkorange')
ax.axhline(y_train.mean(), color='k', linestyle='--', 
          label=f'Baseline (prevalence={y_train.mean():.2%})', linewidth=1.5, alpha=0.5)
ax.set_xlabel('Recall', fontsize=13, fontweight='bold')
ax.set_ylabel('Precision', fontsize=13, fontweight='bold')
ax.set_title('Precision-Recall Curves: CLE Classification', fontsize=15, fontweight='bold')
ax.legend(fontsize=12, loc='lower left')
ax.grid(alpha=0.3)
ax.set_xlim([0, 1])
ax.set_ylim([0, 1])

plt.tight_layout()
plt.savefig(os.path.join(XGB_DIR, 'pr_curves.png'), dpi=300, bbox_inches='tight')
print(f"✓ Saved: pr_curves.png")
plt.close()

# Probability distributions
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Training
axes[0].hist(y_train_proba[y_train == 1], bins=50, alpha=0.7, label='Positive', color='green', edgecolor='black')
axes[0].hist(y_train_proba[y_train == 0], bins=50, alpha=0.7, label='Negative', color='red', edgecolor='black')
axes[0].axvline(0.5, color='black', linestyle='--', linewidth=2, label='Threshold=0.5')
axes[0].set_xlabel('Predicted Probability', fontsize=12, fontweight='bold')
axes[0].set_ylabel('Count', fontsize=12, fontweight='bold')
axes[0].set_title('Training Set: Probability Distribution', fontsize=14, fontweight='bold')
axes[0].legend(fontsize=11)
axes[0].grid(alpha=0.3, axis='y')

# Test
axes[1].hist(y_test_proba[y_test == 1], bins=20, alpha=0.7, label='Positive (Radish)', color='green', edgecolor='black')
axes[1].hist(y_test_proba[y_test == 0], bins=20, alpha=0.7, label='Negative (Hard)', color='red', edgecolor='black')
axes[1].axvline(0.5, color='black', linestyle='--', linewidth=2, label='Threshold=0.5')
axes[1].set_xlabel('Predicted Probability', fontsize=12, fontweight='bold')
axes[1].set_ylabel('Count', fontsize=12, fontweight='bold')
axes[1].set_title('Test Set: Probability Distribution', fontsize=14, fontweight='bold')
axes[1].legend(fontsize=11)
axes[1].grid(alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig(os.path.join(XGB_DIR, 'probability_distributions.png'), dpi=300, bbox_inches='tight')
print(f"✓ Saved: probability_distributions.png")
plt.close()

# Feature importance (top 50)
feature_importance = model_final.feature_importances_

fig, ax = plt.subplots(figsize=(10, 8))
importance_df = pd.DataFrame({
    'feature_idx': range(len(feature_importance)),
    'importance': feature_importance
}).sort_values('importance', ascending=False).head(50)

ax.barh(range(len(importance_df)), importance_df['importance'], color='steelblue', alpha=0.8, edgecolor='black')
ax.set_yticks(range(len(importance_df)))
ax.set_yticklabels([f"ESM2-{idx}" for idx in importance_df['feature_idx']], fontsize=8)
ax.set_xlabel('Importance (Gain)', fontsize=12, fontweight='bold')
ax.set_title('Top 50 Most Important ESM2 Embedding Dimensions', fontsize=14, fontweight='bold')
ax.invert_yaxis()
ax.grid(alpha=0.3, axis='x')

plt.tight_layout()
plt.savefig(os.path.join(XGB_DIR, 'feature_importance.png'), dpi=300, bbox_inches='tight')
print(f"✓ Saved: feature_importance.png")
plt.close()

# ===========================
# STEP 8: SAVE SUMMARY
# ===========================
print("\n" + "=" * 80)
print("STEP 8: Saving results summary")
print("=" * 80)

results_summary = {
    'dataset': {
        'n_positives_train': int(len(train_positives)),
        'n_negatives_train': int(len(train_negatives)),
        'n_negatives_hard_train': int(len(hard_negatives_train)),
        'n_negatives_easy_train': int(len(easy_negatives_train)),
        'n_positives_test': int(len(test_positives)),
        'n_negatives_test': int(len(test_negatives)),
        'main_cluster': int(main_cluster),
        'embedding_dim': int(X_train.shape[1]),
        'pos_neg_ratio': f"1:{len(train_negatives)/len(train_positives):.2f}",
        'cle_filter_applied': 'both_hard_and_easy_with_word_boundaries',
        'filter_stats': {
            'hard_negatives_filtered': int(n_with_cle_hard),
            'easy_negatives_filtered': int(n_with_cle_easy)
        }
    },
    'model': {
        'type': 'XGBoost',
        'n_trees': int(best_iteration),
        'max_depth': int(xgb_params['max_depth']),
        'learning_rate': float(xgb_params['learning_rate']),
        'subsample': float(xgb_params['subsample']),
        'colsample_bytree': float(xgb_params['colsample_bytree']),
        'scale_pos_weight': float(xgb_params['scale_pos_weight'])
    },
    'performance': {
        'train': {
            'n_samples': int(len(y_train)),
            'auc_roc': float(train_auc),
            'auc_pr': float(pr_auc_train),
            'accuracy': float((y_train == y_train_pred).mean())
        },
        'test': {
            'n_samples': int(len(y_test)),
            'auc_roc': float(test_auc),
            'auc_pr': float(pr_auc_test),
            'accuracy': float((y_test == y_test_pred).mean()),
            'n_correct': int((y_test == y_test_pred).sum()),
            'n_incorrect': int((y_test != y_test_pred).sum()),
            'n_fp': int(len(fp)),
            'n_fn': int(len(fn))
        }
    }
}

with open(os.path.join(XGB_DIR, 'results_summary.json'), 'w') as f:
    json.dump(results_summary, f, indent=2)
print(f"✓ Saved: results_summary.json")

# ===========================
# FINAL SUMMARY
# ===========================
print("\n" + "=" * 80)
print("XGBoost TRAINING COMPLETE")
print("=" * 80)

print(f"\nDataset composition:")
print(f"  Training set ({len(X_train)} samples):")
print(f"    ├─ Positives: {len(train_positives)} ({len(train_positives)/len(X_train)*100:.1f}%)")
print(f"    └─ Negatives: {len(train_negatives)} ({len(train_negatives)/len(X_train)*100:.1f}%)")
print(f"       ├─ Hard (Arabidopsis cluster {main_cluster}): {len(hard_negatives_train)}")
print(f"       └─ Easy (distant clusters, all proteomes): {len(easy_negatives_train)}")
print(f"    Pos:Neg ratio: 1:{len(train_negatives)/len(train_positives):.2f}")

print(f"\n  Test set ({len(X_test)} samples):")
print(f"    ├─ Positives (Radish): {len(test_positives)} ({len(test_positives)/len(X_test)*100:.1f}%)")
print(f"    └─ Negatives (hard, Arabidopsis cluster {main_cluster}): {len(test_negatives)} ({len(test_negatives)/len(X_test)*100:.1f}%)")

print(f"\nCLE-related name filter (with word boundaries):")
print(f"  ✓ Applied to BOTH hard and easy negatives")
print(f"  ✓ Using regex patterns to avoid false positives")
print(f"  Hard negatives filtered: {n_with_cle_hard}")
print(f"  Easy negatives filtered: {n_with_cle_easy}")

print(f"\nModel performance:")
print(f"  Training:")
print(f"    ├─ AUC-ROC: {train_auc:.4f}")
print(f"    ├─ AUC-PR:  {pr_auc_train:.4f}")
print(f"    └─ Accuracy: {(y_train == y_train_pred).mean()*100:.1f}%")

print(f"\n  Test:")
print(f"    ├─ AUC-ROC: {test_auc:.4f}")
print(f"    ├─ AUC-PR:  {pr_auc_test:.4f}")
print(f"    └─ Accuracy: {(y_test == y_test_pred).sum()}/{len(y_test)} ({(y_test == y_test_pred).mean()*100:.1f}%)")

if len(misclassified) > 0:
    print(f"\n  Misclassified test samples: {len(misclassified)}")
    print(f"    ├─ False Positives: {len(fp)}")
    print(f"    └─ False Negatives: {len(fn)}")
    
    if len(fn) > 0:
        print(f"\n  ⚠️  {len(fn)} Radish CLE misclassified as negative")
        print(f"  Review these in test_predictions.csv")
else:
    print(f"\n  ✅ PERFECT TEST SET CLASSIFICATION!")

print(f"\nOutput files saved in: {XGB_DIR}/")
print(f"  Model:")
print(f"    └─ xgb_model.pkl")
print(f"\n  Data:")
print(f"    ├─ dataset_metadata.csv")
print(f"    ├─ test_predictions.csv")
print(f"    └─ results_summary.json")
print(f"\n  Visualizations:")
print(f"    ├─ confusion_matrices.png")
print(f"    ├─ roc_curves.png")
print(f"    ├─ pr_curves.png")
print(f"    ├─ probability_distributions.png")
print(f"    └─ feature_importance.png")

print("\n" + "=" * 80)
print("NEXT STEPS")
print("=" * 80)
print("1. Review test_predictions.csv to analyze misclassified samples")
print("2. Check probability_distributions.png to see class separation")
print("3. Verify that name filter worked correctly (check filtered proteins)")
print("4. If performance is good (test AUC > 0.95), proceed to predict on cluster 0")
print("5. Apply model to all cluster 0 proteins to identify novel CLE candidates")
print("6. Use high-confidence predictions (prob > 0.95) for motif analysis (MEME Suite)")
print("=" * 80)

print("\n" + "=" * 80)
print("RECOMMENDED: Test the name filter")
print("=" * 80)
print("Run this to verify the filter is working correctly:")
print("")
print("# Test cases")
print("test_names = [")
print('    "sp|B3H5J1|GLV10_ARATH Protein GOLVEN 10",')
print('    "sp|O49519|CLE2_ARATH CLAVATA3/ESR (CLE)-related",')
print('    "tr|F4J5G8| Nuclear protein",  # Should be False')
print('    "sp|Q9LV66| Peptidase family protein",  # Should be False')
print("]")
print("for name in test_names:")
print("    print(f'{has_cle_related_in_name(name):5} - {name}')")
print("=" * 80)