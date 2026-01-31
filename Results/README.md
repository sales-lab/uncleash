## 📁 Results Folder — File Contents Description

This directory contains model prediction outputs generated on Cluster 0 using ESM2- and ProtT5-based classifiers. Files are grouped by confidence thresholds and validation purpose.

### 🔹 Top-ranked candidates

- **top_100_candidates_ESM2_2026.fasta**  
  Top 100 highest-scoring CLE candidates predicted by the ESM2-based model.

- **top_100_candidates_T5_2026.fasta**  
  Top 100 highest-scoring CLE candidates predicted by the ProtT5-based model.

---

### 🔹 High-confidence predictions (≥ 0.90)

- **all_high_confidence_ESM2_2026.fasta**  
  Sequences predicted as CLE with probability ≥ 0.90 using the ESM2-based model.

- **all_high_confidence_T5_2026.fasta**  
  Sequences predicted as CLE with probability ≥ 0.90 using the ProtT5-based model.

---

### 🔹 Medium-to-high confidence predictions (0.50–0.90)

- **candidates_0.5_to_0.9_high_medium_ESM2.fasta**  
  Sequences predicted as CLE with probability between 0.50 and 0.90 using the ESM2-based model.

- **candidates_0.5_to_0.9_high_medium_T5.fasta**  
  Sequences predicted as CLE with probability between 0.50 and 0.90 using the ProtT5-based model.

---

### 🔹 Above 0.5 confidence predictions

- **candidates_above_0.5_all_T5.csv**  
  Sequences predicted as CLE with probability ≥ 0.50 using the ESM2-based model.

- **candidates_above_0.5_all_esm2.csv**  
  Sequences predicted as CLE with probability ≥ 0.50 using the ProtT5-based model.

- **union_above_0.5.fasta**  
  Union of sequences predicted as CLE with probability ≥ 0.50 using both model.

---

### 🔹 0.9 confidence predictions

- **intersection_p09.xlsx**  
  Intersection of sequences predicted as CLE with probability ≥ 0.90 using both model.

- **union_above_0.9.fasta**  
  Union of sequences predicted as CLE with probability ≥ 0.90 using both model.

---

### 🔹 Full model predictions on Cluster 0

- **all_predictions_ESM2.csv**  
- **all_predictions_T5.csv**  

CSV files containing predictions for all Cluster 0 proteins with the following columns:

| Column | Description |
|--------|-------------|
| `name` | Protein identifier |
| `cluster` | Cluster assignment |
| `type` | FASTA origin (species) |
| `cle_probability` | Predicted CLE probability |
| `predicted_cle` | Binary CLE prediction (threshold-based) |

---

### 🔹 Known CLE validation set

- **known_cle_validation_ESM2.csv**  
- **known_cle_validation_T5.csv**  

Predictions on proteins from Cluster 0 identified as CLE-related by name matching and excluded from training.  
Columns:

| Column | Description |
|--------|-------------|
| `name` | Protein identifier |
| `type` | FASTA origin (species) |
| `cle_probability` | Predicted CLE probability |

**Context (as reported in the manuscript):**  
As an additional validation, the trained models were applied to proteins within Cluster 0 including in their textual description a term matching the CLE family (these proteins were excluded from both training and candidate sets, as discussed in the Materials and Methods section). For ESM2, 438 proteins were evaluated: 51.6% achieved high confidence, with a probability ≥0.90. In the case of ProtT5, 463 proteins were evaluated, with 54.4% reaching the same threshold. These moderate detection rates do not represent a limit of the classification model. Rather, they reflect the broad scope of our name filter, which retrieved not only CLE peptides but also members of related families (such as CEP, EPF, IDA, and RGF/GLV/CLEL). While these peptides share structural similarities with CLEs, the models correctly distinguished them by assigning lower probabilities. This selectivity is a desirable property, indicating that the classifiers learned CLE-specific features rather than general small-peptide characteristics.

---
