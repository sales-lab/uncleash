import pandas as pd
import os
from Bio import SeqIO
from tqdm import tqdm

# ===============
# CONFIGURATION
# ===============
BASE_DIR = "/mnt/projects/dibio/dgx/u0070/classifier/CLE_dgx"


PREDICTION_CONFIGS = {
    "ESM2": {
        "prediction_dir": os.path.join(BASE_DIR, "esm2_cle_predictions_correct"),
        "output_dir": os.path.join(BASE_DIR, "motif_analysis_export_esm2_all_candidates")
    },
    "ProtT5": {
        "prediction_dir": os.path.join(BASE_DIR, "T5_cle_predictions_correct"),
        "output_dir": os.path.join(BASE_DIR, "motif_analysis_export_T5_all_candidates")
    }
}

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

MIN_LENGTH = 40
MAX_LENGTH = 300

print("=" * 80)
print("SEQUENCE EXTRACTION FOR CANDIDATES")
print("=" * 80)

# ===============
# STEP 1: BUILD SEQUENCE DICTIONARY
# ===============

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


def process_predictions(model_name, prediction_dir, output_dir):
    print("\n" + "=" * 80)
    print(f"PROCESSING: {model_name}")
    print("=" * 80)
    
    os.makedirs(output_dir, exist_ok=True)
    
    predictions_file = os.path.join(prediction_dir, 'all_predictions.csv')
    if not os.path.exists(predictions_file):
        raise FileNotFoundError(f"Predictions not found: {predictions_file}")
    
    all_candidates = pd.read_csv(predictions_file)
    print(f"✓ Loaded {len(all_candidates)} total candidates")
    
    print(f"\nProbability distribution:")
    print(f"  - Very high (≥0.9): {(all_candidates['cle_probability'] >= 0.9).sum()}")
    print(f"  - High (0.7-0.9): {((all_candidates['cle_probability'] >= 0.7) & (all_candidates['cle_probability'] < 0.9)).sum()}")
    print(f"  - Medium (0.5-0.7): {((all_candidates['cle_probability'] >= 0.5) & (all_candidates['cle_probability'] < 0.7)).sum()}")
    print(f"  - Low (<0.5): {(all_candidates['cle_probability'] < 0.5).sum()}")
    
    # Filter >= 0.5
    candidates_all = all_candidates[all_candidates['cle_probability'] >= 0.5].copy()
    candidates_all = candidates_all.sort_values('cle_probability', ascending=False).reset_index(drop=True)
    
    # Filter 0.5 to 0.9 (high + medium, excluding very high)
    candidates_hm = all_candidates[
        (all_candidates['cle_probability'] >= 0.5) & 
        (all_candidates['cle_probability'] < 0.9)
    ].copy()
    candidates_hm = candidates_hm.sort_values('cle_probability', ascending=False).reset_index(drop=True)
    
    print(f"\n✓ Candidates >= 0.5: {len(candidates_all)}")
    print(f"✓ Candidates 0.5 to 0.9: {len(candidates_hm)}")
    
    print(f"\n[{model_name}] Matching sequences...")
    for df in [candidates_all, candidates_hm]:
        sequences = []
        for _, row in tqdm(df.iterrows(), total=len(df), desc="Matching", leave=False):
            sequences.append(seq_dict.get(row['name'], None))
        df['sequence'] = sequences
    
    candidates_all = candidates_all.dropna(subset=['sequence'])
    candidates_hm = candidates_hm.dropna(subset=['sequence'])
    candidates_all['length'] = candidates_all['sequence'].apply(len)
    candidates_hm['length'] = candidates_hm['sequence'].apply(len)
    
    # Filter by length
    candidates_all_filtered = candidates_all[
        (candidates_all['length'] >= MIN_LENGTH) & 
        (candidates_all['length'] <= MAX_LENGTH)
    ].copy()
    
    candidates_hm_filtered = candidates_hm[
        (candidates_hm['length'] >= MIN_LENGTH) & 
        (candidates_hm['length'] <= MAX_LENGTH)
    ].copy()
    
    filtered_out = candidates_all[
        (candidates_all['length'] < MIN_LENGTH) | 
        (candidates_all['length'] > MAX_LENGTH)
    ]
    
    if len(filtered_out) > 0:
        print(f"\n⚠️  Proteins filtered out by length ({len(filtered_out)}):")
        for _, row in filtered_out.iterrows():
            print(f"    - {row['name'][:70]}... | len={row['length']} aa | prob={row['cle_probability']:.4f}")
    
    print(f"\n✓ After length filter ({MIN_LENGTH}-{MAX_LENGTH} aa):")
    print(f"  - All >= 0.5: {len(candidates_all_filtered)}")
    print(f"  - 0.5 to 0.9: {len(candidates_hm_filtered)}")
    
    # Save CSV with metadata and FASTA files
    csv_all = os.path.join(output_dir, 'candidates_above_0.5_all.csv')
    candidates_all_filtered.to_csv(csv_all, index=False)
    print(f"✓ Saved: candidates_above_0.5_all.csv ({len(candidates_all_filtered)} rows)")
    
    csv_hm = os.path.join(output_dir, 'candidates_0.5_to_0.9_high_medium.csv')
    candidates_hm_filtered.to_csv(csv_hm, index=False)
    print(f"✓ Saved: candidates_0.5_to_0.9_high_medium.csv ({len(candidates_hm_filtered)} rows)")
    
    fasta_all = os.path.join(output_dir, 'candidates_above_0.5_all.fasta')
    with open(fasta_all, 'w') as f:
        for _, row in candidates_all_filtered.iterrows():
            f.write(f">{row['name']}\n{row['sequence']}\n")
    print(f"✓ Saved: candidates_above_0.5_all.fasta ({len(candidates_all_filtered)} sequences)")
    
    fasta_hm = os.path.join(output_dir, 'candidates_0.5_to_0.9_high_medium.fasta')
    with open(fasta_hm, 'w') as f:
        for _, row in candidates_hm_filtered.iterrows():
            f.write(f">{row['name']}\n{row['sequence']}\n")
    print(f"✓ Saved: candidates_0.5_to_0.9_high_medium.fasta ({len(candidates_hm_filtered)} sequences)")
    
    print(f"\nLength statistics (all >= 0.5):")
    print(f"  - Min: {candidates_all_filtered['length'].min()} aa")
    print(f"  - Max: {candidates_all_filtered['length'].max()} aa")
    print(f"  - Mean: {candidates_all_filtered['length'].mean():.1f} aa")
    print(f"  - Median: {candidates_all_filtered['length'].median():.0f} aa")
    
    return {
        'model': model_name,
        'all_above_05': len(candidates_all_filtered),
        'hm_05_to_09': len(candidates_hm_filtered)
    }

# ===============
results = {}
for model_name, config in PREDICTION_CONFIGS.items():
    results[model_name] = process_predictions(
        model_name, 
        config['prediction_dir'], 
        config['output_dir']
    )

# ===============
# FINAL SUMMARY
# ===============
print("\n" + "=" * 80)
print("EXTRACTION COMPLETE")
print("=" * 80)

print(f"\n{'Model':<10} {'All ≥0.5':<15} {'0.5 to 0.9':<15}")
print("-" * 40)
for model, res in results.items():
    print(f"{model:<10} {res['all_above_05']:<15} {res['hm_05_to_09']:<15}")

print(f"\nOutput files:")
for model_name, config in PREDICTION_CONFIGS.items():
    print(f"  {model_name}:")
    print(f"    - {config['output_dir']}/candidates_above_0.5_all.csv")
    print(f"    - {config['output_dir']}/candidates_0.5_to_0.9_high_medium.csv")

print("\n" + "=" * 80)
