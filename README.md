# Toxicology Prediction — Baseline MLP (MACCS / FP1–FP166)

Baseline **chem-only** model for predicting mitochondrial toxicity (`assay_outcome`) from **MACCS 166-bit vectors (FP1–FP166)** using a **Multi-Layer Perceptron (MLP)** implemented in PyTorch.  
This repository establishes a reproducible baseline prior to mechanism-based models such as **DTox** or **PathRegNet**.

---

## Scientific Context and Objectives

This project is **inspired by the DTox framework** (*Liu et al., 2022, Patterns, Cell Press*) which introduced a mechanism-based, interpretable deep learning model for toxicity prediction.  
DTox combines molecular fingerprints, inferred target-binding profiles, and pathway-level biological constraints to achieve both strong predictive performance and biological interpretability.

In this work, we aim to **explore alternative and potentially simpler approaches** to the same problem.  
Rather than directly reproducing the full DTox pipeline, we begin by evaluating **different modeling strategies** to understand their behavior and establish a solid baseline.

As a **first step**, we implemented a **Multi-Layer Perceptron (MLP)** trained solely on **chemical structure features** (the 166-bit MACCS fingerprints).  
This MLP-based model serves as a **reference baseline**, allowing us to later compare it with more complex architectures such as target-based networks (TargetTox) and biologically regularized pathway models (PathRegNet).  

Ultimately, this step-by-step approach aims to **assess the trade-off between model complexity, interpretability, and predictive accuracy** in mechanism-based toxicology.

---

## Setup and Usage

### 1. Create a virtual environment and install dependencies
```bash
conda create -n dtox python=3.10 -y
conda activate dtox
conda install -c conda-forge rdkit
pip install -r requirements.txt
```

### 2. Place the dataset in the data/example folder

data/
  example/
    mitotox_example_input_train.tsv
    mitotox_example_input_test.tsv

### 3. Configuration (configs/chem_only_mitotox.yaml)

train_path: data/example/mitotox_example_input_train.tsv
test_path:  data/example/mitotox_example_input_test.tsv
sep: '\t'

smiles_col: null
label_cols: ['assay_outcome']

val_frac: 0.15
stratify_val: true

featurizer: 'maccs'
batch_size: 256
epochs: 50
lr: 0.0003
weight_decay: 0.0001
dropout: 0.2
hidden: [1024, 512, 256]
num_workers: 0
seed: 42

### 4. Train and evaluate

python run_chem.py --config configs/chem_only_mitotox.yaml


You should see output similar to:

Epoch 042 | val ROC-AUC=0.7357 | val AUPR=0.4388
...
TEST | ROC-AUC=0.7581 | AUPR=0.4573


## Model Overview
Element	Description
Input features	FP1–FP166 (MACCS keys)
Model	MLP (166 → 1024 → 512 → 256 → 1)
Loss	Binary Cross Entropy with logits
Metrics	ROC-AUC and AUPR
Validation	15% split from training set (stratified)
Test set	Independent evaluation after best validation model

## Interpretation of Metrics

ROC-AUC (~0.75): Good discrimination between toxic and non-toxic compounds.

AUPR (~0.45): Moderate precision/recall balance, typical for imbalanced toxicity datasets.

These scores provide a realistic baseline for simple chemical-only models.

## Interpretation Summary

The model uses MACCS fingerprints (166 bits) as chemical descriptors.
Each bit corresponds to a predefined substructure pattern, making the representation interpretable.
The MLP learns non-linear combinations of these features to estimate toxicity probabilities.

## Future Work

Add target-binding prediction module (TargetTox-like)

Integrate pathway-level regularization (PathRegNet)

Include interpretability methods (Layer-wise Relevance Propagation, Integrated Gradients)

Explore ECFP4 and GNN-based chemical encoders for improved performance
