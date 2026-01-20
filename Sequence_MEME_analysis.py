import pandas as pd
import os
import json
from Bio import SeqIO
from tqdm import tqdm
import matplotlib.pyplot as plt

# ===========================
# CONFIGURATION
# ===========================
BASE_DIR = "/mnt/projects/dibio/dgx/u0070/classifier/CLE_dgx"
#PREDICTION_DIR = os.path.join(BASE_DIR, "esm2_cle_predictions_correct")
PREDICTION_DIR = os.path.join(BASE_DIR, "T5_cle_predictions_correct")
#MOTIF_DIR = os.path.join(BASE_DIR, "motif_analysis_export_esm2_correct")
MOTIF_DIR = os.path.join(BASE_DIR, "motif_analysis_export_T5_correct")
os.makedirs(MOTIF_DIR, exist_ok=True)

# FASTA files (SAME AS WORKING SCRIPT)
FASTA_FILES = {
    "fasta_file_tomatoes": "/mnt/projects/dibio/dgx/u0070/classifier/CLE_dgx/uniprotkb_proteome_UP000004994_2025_04_29.fasta",
    "fasta_file_Arabidopsis": "/mnt/projects/dibio/dgx/u0070/classifier/CLE_dgx/uniprotkb_proteome_UP000006548_2025_05_20.fasta",
    "fasta_file_prunus": "/mnt/projects/dibio/dgx/u0070/classifier/CLE_dgx/uniprotkb_proteome_UP000006882_2025_05_20.fasta",
    "fasta_file_vitis": "/mnt/projects/dibio/dgx/u0070/classifier/CLE_dgx/uniprotkb_proteome_UP000009183_2025_05_20.fasta",
    "fasta_file_mays": "/mnt/projects/dibio/dgx/u0070/classifier/CLE_dgx/uniprotkb_proteome_UP000007305_2025_05_20.fasta",
    "fasta_file_strawberry": "/mnt/projects/dibio/dgx/u0070/classifier/CLE_dgx/Fragaria_vesca_v4.0.a1_makerStandard_proteins.fasta",
    "fasta_file_bean": "/mnt/projects/dibio/dgx/u0070/classifier/CLE_dgx/uniprotkb_proteome_UP000000226_2025_06_04.fasta",
    "fasta_file_lotus": "/mnt/projects/dibio/dgx/u0070/classifier/CLE_dgx/Ljaponicus_571_Lj1.0v1.protein.fa",
    "fasta_file_melon": "/mnt/projects/dibio/dgx/u0070/classifier/CLE_dgx/uniprotkb_proteome_UP000089565_2025_06_04.fasta",
    "fasta_file_soybean": "/mnt/projects/dibio/dgx/u0070/classifier/CLE_dgx/uniprotkb_proteome_UP000008827_2025_06_04.fasta",
    "fasta_file_marchantia": "/mnt/projects/dibio/dgx/u0070/classifier/CLE_dgx/uniprotkb_proteome_UP000244005_2025_06_04.fasta",
    "fasta_file_physcomitrium": "/mnt/projects/dibio/dgx/u0070/classifier/CLE_dgx/uniprotkb_proteome_UP000006727_2025_06_04.fasta",
    "fasta_file_Radish": "/mnt/projects/dibio/dgx/u0070/classifier/CLE_dgx/uniprotkb_proteome_UP000504610_2025_09_24.fasta",
}

# Parameters
TOP_N = 100
MIN_LENGTH = 40
MAX_LENGTH = 300

print("=" * 80)
print("SEQUENCE EXTRACTION FOR MOTIF ANALYSIS")
print("=" * 80)
print(f"\nObjective: Extract and prepare sequences for local MEME analysis")
print(f"  - Top candidates: {TOP_N}")
print(f"  - All high-confidence: included")
print(f"  - Length filter: {MIN_LENGTH}-{MAX_LENGTH} aa")
print(f"  - Output for: R memes package")

# ===========================
# STEP 1: BUILD SEQUENCE DICTIONARY
# ===========================
print("\n" + "=" * 80)
print("STEP 1: Building sequence dictionary from FASTA files")
print("=" * 80)

seq_dict = {}
for proteome_type, fasta_file in tqdm(FASTA_FILES.items(), desc="Reading FASTA"):
    if os.path.exists(fasta_file):
        for record in SeqIO.parse(fasta_file, "fasta"):
            seq_dict[record.description] = str(record.seq)
    else:
        print(f"⚠️  Warning: {fasta_file} not found")

print(f"✓ Loaded {len(seq_dict)} sequences")

# ===========================
# STEP 2: LOAD PREDICTIONS
# ===========================
print("\n" + "=" * 80)
print("STEP 2: Loading high-confidence predictions")
print("=" * 80)

predictions_file = os.path.join(PREDICTION_DIR, 'high_confidence_candidates.csv')
if not os.path.exists(predictions_file):
    raise FileNotFoundError(f"Predictions not found: {predictions_file}")

candidates = pd.read_csv(predictions_file)
print(f"✓ Loaded {len(candidates)} high-confidence candidates")

# Sort by probability
candidates = candidates.sort_values('cle_probability', ascending=False).reset_index(drop=True)

print(f"\nProbability distribution:")
print(f"  - Min: {candidates['cle_probability'].min():.4f}")
print(f"  - Max: {candidates['cle_probability'].max():.4f}")
print(f"  - Mean: {candidates['cle_probability'].mean():.4f}")
print(f"  - Median: {candidates['cle_probability'].median():.4f}")

# ===========================
# STEP 3: MATCH SEQUENCES
# ===========================
print("\n" + "=" * 80)
print("STEP 3: Matching sequences")
print("=" * 80)

print("Matching sequences using record.description as key...")
sequences = []
for _, row in tqdm(candidates.iterrows(), total=len(candidates), desc="Matching"):
    name = row['name']
    sequences.append(seq_dict.get(name, None))

candidates['sequence'] = sequences

# Stats
n_found = candidates['sequence'].notna().sum()
n_missing = candidates['sequence'].isna().sum()

print(f"\n✓ Sequences matched: {n_found}/{len(candidates)} ({n_found/len(candidates)*100:.1f}%)")

if n_missing > 0:
    print(f"⚠️  Warning: {n_missing} candidates missing sequences")
    
    # Show examples
    print(f"\n  Examples of unmatched proteins:")
    missing = candidates[candidates['sequence'].isna()]
    for i in range(min(3, len(missing))):
        print(f"    - {missing['name'].iloc[i][:80]}")
        print(f"      Type: {missing['type'].iloc[i]}")
    
    # Drop missing
    print(f"\n  Dropping {n_missing} candidates without sequences...")
    candidates = candidates.dropna(subset=['sequence'])

if len(candidates) == 0:
    raise ValueError("No sequences could be matched!")

# Calculate lengths
candidates['length'] = candidates['sequence'].apply(len)

print(f"\n✓ Final candidates with sequences: {len(candidates)}")
print(f"\nSequence length statistics:")
print(f"  - Min: {candidates['length'].min()} aa")
print(f"  - Max: {candidates['length'].max()} aa")
print(f"  - Mean: {candidates['length'].mean():.1f} aa")
print(f"  - Median: {candidates['length'].median():.0f} aa")

# ===========================
# STEP 4: FILTER BY LENGTH
# ===========================
print("\n" + "=" * 80)
print("STEP 4: Filtering by length")
print("=" * 80)

candidates_filtered = candidates[
    (candidates['length'] >= MIN_LENGTH) & 
    (candidates['length'] <= MAX_LENGTH)
].copy()

print(f"✓ After length filter ({MIN_LENGTH}-{MAX_LENGTH} aa): {len(candidates_filtered)}")
print(f"  Removed: {len(candidates) - len(candidates_filtered)} sequences")

if len(candidates_filtered) == 0:
    print(f"\n❌ ERROR: All sequences filtered out by length!")
    print(f"\nLength distribution:")
    print(candidates['length'].describe())
    raise ValueError("Adjust MIN_LENGTH/MAX_LENGTH parameters")

# Top N
top_candidates_filtered = candidates_filtered.head(TOP_N).copy()
print(f"\n✓ Top {len(top_candidates_filtered)} after filtering")

print(f"\nTop {TOP_N} length statistics:")
print(f"  - Min: {top_candidates_filtered['length'].min()} aa")
print(f"  - Max: {top_candidates_filtered['length'].max()} aa")
print(f"  - Mean: {top_candidates_filtered['length'].mean():.1f} aa")
print(f"  - Median: {top_candidates_filtered['length'].median():.0f} aa")

# ===========================
# STEP 5: SAVE FASTA FILES
# ===========================
print("\n" + "=" * 80)
print("STEP 5: Saving FASTA files for export")
print("=" * 80)

# Top N candidates
top_fasta = os.path.join(MOTIF_DIR, f'top_{TOP_N}_candidates.fasta')
with open(top_fasta, 'w') as f:
    for idx, row in top_candidates_filtered.iterrows():
        # Use name as header (exactly as it appears)
        header = f">{row['name']}"
        f.write(f"{header}\n")
        f.write(f"{row['sequence']}\n")

print(f"✓ Saved: top_{TOP_N}_candidates.fasta ({len(top_candidates_filtered)} sequences)")

# All high-confidence candidates
all_fasta = os.path.join(MOTIF_DIR, 'all_high_confidence.fasta')
with open(all_fasta, 'w') as f:
    for idx, row in candidates_filtered.iterrows():
        header = f">{row['name']}"
        f.write(f"{header}\n")
        f.write(f"{row['sequence']}\n")

print(f"✓ Saved: all_high_confidence.fasta ({len(candidates_filtered)} sequences)")

# Save by proteome
print(f"\nSaving by proteome:")
for proteome in sorted(candidates_filtered['type'].unique()):
    proteome_data = candidates_filtered[candidates_filtered['type'] == proteome]
    if len(proteome_data) > 0:
        proteome_short = proteome.replace('fasta_file_', '').replace('fasta:', '')
        proteome_fasta = os.path.join(MOTIF_DIR, f'candidates_{proteome_short}.fasta')
        
        with open(proteome_fasta, 'w') as f:
            for idx, row in proteome_data.iterrows():
                header = f">{row['name']}"
                f.write(f"{header}\n")
                f.write(f"{row['sequence']}\n")
        
        print(f"  ✓ {proteome_short}: {len(proteome_data)} sequences")

# ===========================
# STEP 6: SAVE METADATA
# ===========================
print("\n" + "=" * 80)
print("STEP 6: Saving detailed metadata")
print("=" * 80)

# Candidates with full info
candidates_export = candidates_filtered[['name', 'cluster', 'type', 'cle_probability', 'length', 'sequence']].copy()
candidates_export.to_csv(os.path.join(MOTIF_DIR, 'candidates_with_sequences.csv'), index=False)
print(f"✓ Saved: candidates_with_sequences.csv")

# Top N with full info
top_export = top_candidates_filtered[['name', 'cluster', 'type', 'cle_probability', 'length', 'sequence']].copy()
top_export.to_csv(os.path.join(MOTIF_DIR, f'top_{TOP_N}_with_sequences.csv'), index=False)
print(f"✓ Saved: top_{TOP_N}_with_sequences.csv")

# Mapping file
mapping = candidates_filtered[['name', 'type', 'cle_probability', 'length']].copy()
mapping['proteome'] = mapping['type'].str.replace('fasta_file_', '').str.replace('fasta:', '')
mapping.to_csv(os.path.join(MOTIF_DIR, 'protein_metadata.csv'), index=False)
print(f"✓ Saved: protein_metadata.csv")

# Summary statistics
summary = {
    'filtering': {
        'total_high_confidence': int(len(candidates)),
        'sequences_found': int(n_found),
        'sequences_missing': int(n_missing),
        'length_range': [int(MIN_LENGTH), int(MAX_LENGTH)],
        'after_length_filter': int(len(candidates_filtered)),
        'top_n': int(TOP_N),
        'top_n_after_filter': int(len(top_candidates_filtered))
    },
    'candidates': {
        'total': int(len(candidates_filtered)),
        'length_stats': {
            'min': int(candidates_filtered['length'].min()),
            'max': int(candidates_filtered['length'].max()),
            'mean': float(candidates_filtered['length'].mean()),
            'median': float(candidates_filtered['length'].median())
        },
        'probability_stats': {
            'min': float(candidates_filtered['cle_probability'].min()),
            'max': float(candidates_filtered['cle_probability'].max()),
            'mean': float(candidates_filtered['cle_probability'].mean()),
            'median': float(candidates_filtered['cle_probability'].median())
        },
        'by_proteome': candidates_filtered['type'].value_counts().to_dict()
    },
    'files': {
        'top_fasta': f'top_{TOP_N}_candidates.fasta',
        'all_fasta': 'all_high_confidence.fasta',
        'metadata': 'candidates_with_sequences.csv',
        'mapping': 'protein_metadata.csv'
    }
}

with open(os.path.join(MOTIF_DIR, 'export_summary.json'), 'w') as f:
    json.dump(summary, f, indent=2)
print(f"✓ Saved: export_summary.json")

# ===========================
# FINAL SUMMARY
# ===========================
print("\n" + "=" * 80)
print("EXPORT COMPLETE")
print("=" * 80)

print(f"\nExported to: {MOTIF_DIR}/")
print(f"\nFiles ready for local MEME analysis:")
print(f"  ├─ top_{TOP_N}_candidates.fasta ({len(top_candidates_filtered)} seqs)")
print(f"  ├─ all_high_confidence.fasta ({len(candidates_filtered)} seqs)")
print(f"  ├─ candidates_with_sequences.csv")
print(f"  ├─ protein_metadata.csv")
print(f"  └─ export_summary.json")
