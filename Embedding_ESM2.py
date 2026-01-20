import torch
import pandas as pd
from tqdm import tqdm
from transformers import EsmTokenizer, EsmModel
from Bio import SeqIO
import pickle
import os


# Create checkpoint directory
CHECKPOINT_DIR = "/mnt/projects/dibio/dgx/u0070/classifier/CLE_dgx/checkpoints"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

data = {
    "fasta_file_tomatoes" : "/mnt/projects/dibio/dgx/u0070/classifier/CLE_dgx/uniprotkb_proteome_UP000004994_2025_04_29.fasta",
    "fasta_file_Arabidopsis" : "//mnt/projects/dibio/dgx/u0070/classifier/CLE_dgx/uniprotkb_proteome_UP000006548_2025_05_20.fasta",
    "fasta_file_prunus" : "/mnt/projects/dibio/dgx/u0070/classifier/CLE_dgx/uniprotkb_proteome_UP000006882_2025_05_20.fasta",
    "fasta_file_vitis" : "/mnt/projects/dibio/dgx/u0070/classifier/CLE_dgx/uniprotkb_proteome_UP000009183_2025_05_20.fasta",
    "fasta_file_mays" : "/mnt/projects/dibio/dgx/u0070/classifier/CLE_dgx/uniprotkb_proteome_UP000007305_2025_05_20.fasta",
    "fasta_file_strawberry" : "/mnt/projects/dibio/dgx/u0070/classifier/CLE_dgx/Fragaria_vesca_v4.0.a1_makerStandard_proteins.fasta",
    "fasta_file_bean" : "/mnt/projects/dibio/dgx/u0070/classifier/CLE_dgx/uniprotkb_proteome_UP000000226_2025_06_04.fasta",
    "fasta_file_lotus" : "/mnt/projects/dibio/dgx/u0070/classifier/CLE_dgx/Ljaponicus_571_Lj1.0v1.protein.fa",
    "fasta_file_melon" : "/mnt/projects/dibio/dgx/u0070/classifier/CLE_dgx/uniprotkb_proteome_UP000089565_2025_06_04.fasta",
    "fasta_file_soybean" : "/mnt/projects/dibio/dgx/u0070/classifier/CLE_dgx/uniprotkb_proteome_UP000008827_2025_06_04.fasta",
    "fasta_file_marchantia" : "/mnt/projects/dibio/dgx/u0070/classifier/CLE_dgx/uniprotkb_proteome_UP000244005_2025_06_04.fasta",
    "fasta_file_physcomitrium" : "/mnt/projects/dibio/dgx/u0070/classifier/CLE_dgx/uniprotkb_proteome_UP000006727_2025_06_04.fasta",
    "fasta_file_Radish" : "/mnt/projects/dibio/dgx/u0070/classifier/CLE_dgx/uniprotkb_proteome_UP000504610_2025_09_24.fasta",
}

# Helper functions for checkpointing
def get_checkpoint_path(file_type):
    return os.path.join(CHECKPOINT_DIR, f"{file_type}_embeddings.pkl")

def save_checkpoint(df, file_type):
    checkpoint_path = get_checkpoint_path(file_type)
    with open(checkpoint_path, 'wb') as f:
        pickle.dump(df, f)
    print(f"Checkpoint saved for {file_type}")

def load_checkpoint(file_type):
    checkpoint_path = get_checkpoint_path(file_type)
    if os.path.exists(checkpoint_path):
        with open(checkpoint_path, 'rb') as f:
            df = pickle.load(f)
        print(f"Loaded checkpoint for {file_type} with {len(df)} sequences")
        return df
    return None

# -------------------------
# Load ESM-2 model
# -------------------------
MODEL_NAME = "facebook/esm2_t36_3B_UR50D"
print("Loading ESM-2 model...")
tokenizer = EsmTokenizer.from_pretrained(MODEL_NAME)
model = EsmModel.from_pretrained(MODEL_NAME)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()
        
# -------------------------
# Embedding Extraction Function for all FASTA files
# -------------------------
def get_ESM2_embeddings(fasta_file, type, label=None):
    # Check if checkpoint exists first
    df_checkpoint = load_checkpoint(type)
    if df_checkpoint is not None:
        return df_checkpoint
    
    sequences = [(record.description, str(record.seq)) for record in SeqIO.parse(fasta_file, "fasta")]
    
    all_embeddings, names, type_list, label_list = [], [], [], []

    for i in tqdm(range(0, len(sequences), 2), desc=f"Embedding {fasta_file}"):
        batch = sequences[i:i+2]
        names_batch = [name for name, _ in batch]
        seqs_batch = [seq for _, seq in batch]

        inputs = tokenizer(seqs_batch, return_tensors="pt", padding=True, truncation=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.inference_mode():
            outputs = model(**inputs)
            cls_embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
        
        if device.type == 'cuda':
            torch.cuda.empty_cache()  # Clear GPU memory after each batch

        all_embeddings.extend(cls_embeddings)
        names.extend(names_batch)
        type_list.extend([type] * len(names_batch))
        label_list.extend([label] * len(names_batch))

    print(f"Returning {len(names)} names, {len(all_embeddings)} embeddings, {len(type_list)} types.")

    df = pd.DataFrame({
        "name": names,
        "embedding": all_embeddings,
        "type": type_list,
        "label": label_list
    })
    
    save_checkpoint(df, type)
    
    return df

# -------------------------
# Load and process all FASTA files
# -------------------------
dfs = []
for type, fasta_file in data.items():
    df = get_ESM2_embeddings(fasta_file, type, label=0)
    dfs.append(df)

# Combine all
df_all = pd.concat(dfs, ignore_index=True)
print(f"Total sequences processed: {len(df_all)}")

# -------------------------
# positive data
# -------------------------
df_pos = get_ESM2_embeddings("/mnt/projects/dibio/dgx/u0070/classifier/CLE_dgx/240730_Positive Peptides CLE.txt", type="pos_multi", label=1)
df_pos_glv = get_ESM2_embeddings("/mnt/projects/dibio/dgx/u0070/classifier/CLE_dgx/240725_GLV_test.txt", type="pos_multi_GLV", label=2)
df_pos_vitis = get_ESM2_embeddings("/mnt/projects/dibio/dgx/u0070/classifier/CLE_dgx/VIT_CLE_Wang2019.txt", type="pos_Vitis", label=1)
df_pos_prunus = get_ESM2_embeddings("/mnt/projects/dibio/dgx/u0070/classifier/CLE_dgx/Prunus_persica_Francese2020.txt", type="pos_Prunus", label=1)
df_pos_mays = get_ESM2_embeddings("/mnt/projects/dibio/dgx/u0070/classifier/CLE_dgx/ZeaMays_Goad2016.txt", type="pos_Mays", label=1)
df_pos_bean = get_ESM2_embeddings("/mnt/projects/dibio/dgx/u0070/classifier/CLE_dgx/Phaseolus vulgaris Hastwell2015 REVISIONATO.txt", type="pos_bean", label=1)
df_pos_lotus = get_ESM2_embeddings("/mnt/projects/dibio/dgx/u0070/classifier/CLE_dgx/Lotus japonica Okamoto 2009 annotati sul proteoma di phytozome REVISIONATO.txt", type="pos_lotus", label=1)
df_pos_melon = get_ESM2_embeddings("/mnt/projects/dibio/dgx/u0070/classifier/CLE_dgx/Cucumis melo Qinetal2021.txt", type="pos_melon", label=1)
df_pos_soybean = get_ESM2_embeddings("/mnt/projects/dibio/dgx/u0070/classifier/CLE_dgx/Glycine max Hastwell2015 REVISIONATO.txt", type="pos_soybean", label=1)
df_nematodes_1 = get_ESM2_embeddings("/mnt/projects/dibio/dgx/u0070/classifier/CLE_dgx/HgCLE.fasta", type="pos_nematodes", label=3)
df_nematodes_2 = get_ESM2_embeddings("/mnt/projects/dibio/dgx/u0070/classifier/CLE_dgx/HsCLE.fasta", type="pos_nematodes_2", label=3)
df_nematodes_3 = get_ESM2_embeddings("/mnt/projects/dibio/dgx/u0070/classifier/CLE_dgx/GrCLE.fasta", type="pos_nematodes_3", label=3)
df_nematodes_4 = get_ESM2_embeddings("/mnt/projects/dibio/dgx/u0070/classifier/CLE_dgx/RrCLE.fasta", type="pos_nematodes_4", label=3)
df_pos_marchantia = get_ESM2_embeddings("/mnt/projects/dibio/dgx/u0070/classifier/CLE_dgx/Marchantia_Hirakawa2019.txt", type="pos_marchantia", label=4)
df_pos_physcomitrium = get_ESM2_embeddings("/mnt/projects/dibio/dgx/u0070/classifier/CLE_dgx/Physco_Whitewoods2018.txt", type="pos_physcomitrium", label=4)
df_pos_radish = get_ESM2_embeddings("/mnt/projects/dibio/dgx/u0070/classifier/CLE_dgx/Raphanus_sativus_CLE.txt", type="pos_radish", label=5)

df_pos = pd.concat([df_pos, df_pos_glv, df_pos_vitis, df_pos_prunus, df_pos_mays, df_pos_bean, df_pos_lotus, df_pos_melon, df_pos_soybean, 
                    df_pos_marchantia, df_pos_physcomitrium, df_pos_radish, df_nematodes_1, df_nematodes_2, df_nematodes_3, df_nematodes_4], ignore_index=True)
print(df_pos.type.value_counts())
