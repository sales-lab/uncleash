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

Predictions on proteins from Cluster 0 identified as CLE-related by name matching and excluded from both training and candidate sets.  
Columns:

| Column | Description |
|--------|-------------|
| `name` | Protein identifier |
| `type` | Sequence type |
| `cle_probability` | Predicted CLE probability |

**Context (as reported in the manuscript):**  
As additional validation, the trained models were applied to proteins within Cluster 0 identified as CLE-related by name matching (excluded from both training and candidate sets). For ESM2, 438 proteins were evaluated, of which 51.6% achieved probability ≥ 0.90 and 55.5% achieved probability ≥ 0.70. For ProtT5, 463 proteins were evaluated, of which 54.4% achieved probability ≥ 0.90 and 55.5% achieved probability ≥ 0.70. The moderate detection rates reflect the broad scope of our name filter, which captured not only CLE peptides but also related families (CEP, EPF, IDA, RGF) that share structural features but are not classified as CLE by the models. This specificity indicates that both classifiers learned CLE-specific features rather than general small peptide characteristics.

---

