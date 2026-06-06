# Multimodal T-Cell Immunogenicity Prediction

## Overview

This project develops a multimodal machine learning framework for predicting T-cell immunogenicity by integrating experimentally validated immune response data, MHC binding information, and population-level HLA frequency data.

The model aims to identify peptide epitopes that are likely to trigger a T-cell immune response, supporting applications in vaccine design, immunotherapy, and computational immunology.


## Datasets Used

### 1. Immune Epitope Database (IEDB)
Source: https://www.iedb.org/

#### T-Cell Assays
- Experimentally validated T-cell immune responses
- Positive and negative immunogenicity labels
- Epitope sequences
- HLA restriction information

#### MHC Binding Assays
- Peptide-MHC binding interactions
- Qualitative binding measurements
- Quantitative binding measurements
- HLA allele information

---

### 2. Allele Frequency Net Database (AFND)
Source: https://www.allelefrequencies.net/

Used for:

- HLA allele frequency information
- Population coverage estimation
- Population-level immune diversity features

---

## Model Architecture

The framework combines information from multiple biological sources:

### Input Features

#### Epitope Features
- Amino acid sequence
- Sequence embeddings

#### MHC Features
- HLA allele information
- Binding affinity features
- Binding strength information

#### Population Features
- HLA population frequencies
- Population coverage metrics

---

## Models Implemented

### Classical Machine Learning
- XGBoost
- Support Vector Machine (SVM)

### Deep Learning
- CNN
- CNN + LSTM
- BiLSTM + Attention
- CNN + BiLSTM + Attention

---

## Data Processing Pipeline

1. Data collection from IEDB and AFND
2. Data cleaning and preprocessing
3. HLA standardization
4. Feature engineering
5. Dataset integration
6. Model training
7. Model evaluation
8. Epitope ranking and prediction

---

## What Does the Model Predict?

Given:

- A peptide sequence
- HLA allele information
- MHC binding characteristics
- Population coverage features

The prediction represents the likelihood that a peptide can trigger a T-cell immune response.



## Applications

- Vaccine Design
- Immunotherapy
- Neoantigen Discovery
- Computational Immunology
- Personalized Medicine

---

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- PyTorch
- XGBoost
- Matplotlib
- Seaborn







## Author

Manaswitha

M.Sc. Bioinformatics

Interests:
- Machine Learning
- AI in Healthcare
- Immunoinformatics
- Computational Biology