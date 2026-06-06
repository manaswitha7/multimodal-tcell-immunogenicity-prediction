
import pandas as pd
import numpy as np

data = pd.read_csv("tcell_full_v3/tcell_full_v3.csv",
                   header=[0, 1], low_memory=False)

print("Dataset shape:", data.shape)

print("\nColumns:\n", data.columns)

print("\nFirst rows:\n", data.head())

#data cleaning

data.columns = [
    f"{col[0]}_{col[1]}" if col[1] else col[0]
    for col in data.columns
]

print(data.columns.to_list())


data = data[
    [
        'Epitope_Name',
        'Host_Name',
        'MHC Restriction_Name',
        'Assay_Qualitative Measurement'
    ]
]

# create label
data.columns = ['Epitope', 'Host', 'HLA', 'Label_raw']
data = data[data['Host'].str.contains('sapiens', case=False, na=False)]
data['Label'] = data['Label_raw'].apply(
    lambda x: 1 if 'positive' in str(x).lower()
    else (0 if 'negative' in str(x).lower() else None)
)

# Remove invalid rows
data = data.dropna(subset=['Label'])

# Optional cleanup
data.drop('Label_raw', axis=1, inplace=True)


data.to_csv("cleaned_tcell_data.csv", index=False)
data.to_csv("cleaned_tcell_data.csv", index=False)


import pandas as pd
import numpy as np
import re

print("Starting FINAL upgraded cleaning pipeline...")

# ============================================================
# STEP 1: LOAD MHC DATASET
# ============================================================

mhc_file = r"D:\t-cell epitope\mhc_ligand_full_single_file\mhc_ligand_full.csv"

mhc_df = pd.read_csv(
    mhc_file,
    low_memory=False
)

print("Original MHC Shape:", mhc_df.shape)

# ============================================================
# STEP 2: KEEP IMPORTANT COLUMNS
# ============================================================

required_columns = [
    "Epitope Name",
    "MHC Restriction Name",
    "Quantitative Measure",
    "Qualitative Measure",
    "Host Name"
]

mhc_df = mhc_df[required_columns]

mhc_df.columns = [
    "Epitope",
    "HLA",
    "Quantitative",
    "Qualitative",
    "Host"
]

print("After selecting columns:", mhc_df.shape)

# ============================================================
# STEP 3: HUMAN ONLY
# ============================================================

mhc_df = mhc_df[
    mhc_df["Host"].astype(str).str.contains(
        "Homo sapiens",
        case=False,
        na=False
    )
]

print("After human filtering:", mhc_df.shape)

# ============================================================
# STEP 4: CLEAN TEXT
# ============================================================

for col in ["Epitope", "HLA", "Qualitative"]:
    mhc_df[col] = (
        mhc_df[col]
        .astype(str)
        .str.strip()
        .str.upper()
    )

# ============================================================
# STEP 5: KEEP HLA CLASS I ONLY
# ============================================================

mhc_df = mhc_df[
    mhc_df["HLA"].str.contains(
        r"HLA-A|HLA-B|HLA-C",
        na=False
    )
]

print("After HLA Class I filtering:", mhc_df.shape)

# ============================================================
# STEP 6: ADVANCED HLA NORMALIZATION
# ============================================================

print("Applying better HLA normalization...")


def standardize_hla(hla):
    hla = str(hla).upper().strip()
    hla = re.sub(r"\s+", "", hla)

    

    pattern1 = r"(HLA-[ABC])\*?(\d{2})(\d{2})"
    match1 = re.match(pattern1, hla)

    if match1:
        gene = match1.group(1)
        first = match1.group(2)
        second = match1.group(3)
        return f"{gene}*{first}:{second}"

    pattern2 = r"(HLA-[ABC])(\d)$"
    match2 = re.match(pattern2, hla)

    if match2:
        gene = match2.group(1)
        num = match2.group(2)
        return f"{gene}*0{num}:01"

    return hla


mhc_df["HLA"] = mhc_df["HLA"].apply(standardize_hla)

# ============================================================
# STEP 7: PEPTIDE LENGTH FILTER
# ============================================================

mhc_df["Pep_Length"] = mhc_df["Epitope"].str.len()

mhc_df = mhc_df[
    (mhc_df["Pep_Length"] >= 8) &
    (mhc_df["Pep_Length"] <= 20)
]

print("After peptide length filtering:", mhc_df.shape)

# ============================================================
# STEP 8: VALID AMINO ACID FILTER
# ============================================================

valid_aa_pattern = r"^[ACDEFGHIKLMNPQRSTVWY]+$"

mhc_df = mhc_df[
    mhc_df["Epitope"].str.match(
        valid_aa_pattern,
        na=False
    )
]

print("After amino acid filtering:", mhc_df.shape)

# ============================================================
# STEP 9: CLEAN QUANTITATIVE
# ============================================================

mhc_df["Quantitative"] = pd.to_numeric(
    mhc_df["Quantitative"],
    errors="coerce"
)

mhc_df["Quantitative"] = mhc_df["Quantitative"].clip(
    upper=50000
)

# ============================================================
# STEP 10: QUALITATIVE → NUMERIC
# ============================================================

qualitative_map = {
    "POSITIVE-HIGH": 50,
    "POSITIVE-INTERMEDIATE": 300,
    "POSITIVE-LOW": 1000,
    "POSITIVE": 500,
    "NEGATIVE": 50000
}

mhc_df["Qualitative_Score"] = (
    mhc_df["Qualitative"].map(qualitative_map)
)

# ============================================================
# STEP 11: FINAL BINDING SCORE
# ============================================================

mhc_df["Binding_Score"] = (
    mhc_df["Quantitative"].fillna(
        mhc_df["Qualitative_Score"]
    )
)

mhc_df = mhc_df.dropna(
    subset=["Epitope", "HLA", "Binding_Score"]
)

print("After final score creation:", mhc_df.shape)

# ============================================================
# STEP 12: KEEP STRONGEST BINDER
# ============================================================

mhc_df = (
    mhc_df
    .sort_values("Binding_Score")
    .drop_duplicates(
        subset=["Epitope", "HLA"],
        keep="first"
    )
)

print("After strongest binder selection:", mhc_df.shape)

# ============================================================
# STEP 13: LOG TRANSFORMATION
# ============================================================

mhc_df["Binding_Score_Log"] = np.log1p(
    mhc_df["Binding_Score"]
)

# ============================================================
# STEP 14: HLA POPULATION FREQUENCY SCORE
# ============================================================

print("Adding HLA population frequency score...")

# Example approximate frequencies
# You can improve later using IMGT/HLA real data

hla_frequency_map = {
    "HLA-A*02:01": 0.45,
    "HLA-A*01:01": 0.18,
    "HLA-A*03:01": 0.22,
    "HLA-B*07:02": 0.15,
    "HLA-B*08:01": 0.12,
    "HLA-C*07:01": 0.10
}

mhc_df["HLA_Frequency"] = (
    mhc_df["HLA"].map(hla_frequency_map)
)

# default small value if unknown
mhc_df["HLA_Frequency"] = mhc_df[
    "HLA_Frequency"
].fillna(0.05)

# ============================================================
# STEP 15: FINAL CLEANED MHC
# ============================================================

mhc_df = mhc_df[
    [
        "Epitope",
        "HLA",
        "Binding_Score",
        "Binding_Score_Log",
        "Qualitative",
        "HLA_Frequency"
    ]
]

print("Final Cleaned MHC Shape:", mhc_df.shape)
print(mhc_df.head())

# ============================================================
# STEP 16: SAVE CLEANED MHC
# ============================================================

cleaned_mhc_file = r"D:\t-cell epitope\cleaned_mhc.csv"

mhc_df.to_csv(
    cleaned_mhc_file,
    index=False
)

print("Cleaned MHC saved:", cleaned_mhc_file)

# ============================================================
# STEP 17: LOAD T-CELL DATASET
# ============================================================

tcell_file = r"D:\t-cell epitope\cleaned_tcell_data.csv"

tcell_df = pd.read_csv(
    tcell_file
).drop_duplicates()

for col in ["Epitope", "HLA"]:
    tcell_df[col] = (
        tcell_df[col]
        .astype(str)
        .str.strip()
        .str.upper()
    )

# Apply same HLA normalization
tcell_df["HLA"] = tcell_df["HLA"].apply(standardize_hla)

print("T-cell Shape:", tcell_df.shape)

# ============================================================
# STEP 18: MERGE
# ============================================================

final_df = pd.merge(
    tcell_df,
    mhc_df,
    on=["Epitope", "HLA"],
    how="inner"
)

print("Final merged shape:", final_df.shape)
print(final_df.head())

# ============================================================
# STEP 19: SAVE FINAL DATASET
# ============================================================

final_file = r"D:\t-cell epitope\final_merged_dataset.csv"

final_df.to_csv(
    final_file,
    index=False
)

print("Final merged dataset saved:", final_file)

print("\nPipeline completed successfully.")
print("Next step → Train XGBoost + Population-Aware Ranking")


# ============================================================
# FINAL WORKING CODE
# MERGE HLA-A, HLA-B, HLA-C FILES
# ============================================================

import pandas as pd


# ============================================================
# STEP 1: FILE PATHS
# ============================================================

hla_a_path = r"D:\t-cell epitope\A.csv"

hla_b_path = r"D:\t-cell epitope\B.csv"

hla_c_path = r"D:\t-cell epitope\C.csv"


# ============================================================
# STEP 2: LOAD FILES
# ============================================================

print("Loading HLA files...")

hla_a = pd.read_csv(hla_a_path)

hla_b = pd.read_csv(hla_b_path)

hla_c = pd.read_csv(hla_c_path)

print("Files loaded successfully.")


# ============================================================
# STEP 3: CLEAN COLUMN NAMES
# ============================================================

hla_a.columns = (
    hla_a.columns
    .str.replace("\n", " ")
    .str.strip()
)

hla_b.columns = (
    hla_b.columns
    .str.replace("\n", " ")
    .str.strip()
)

hla_c.columns = (
    hla_c.columns
    .str.replace("\n", " ")
    .str.strip()
)


# ============================================================
# STEP 4: PRINT COLUMNS
# ============================================================

print("\nHLA-A Columns:")
print(hla_a.columns)

print("\nHLA-B Columns:")
print(hla_b.columns)

print("\nHLA-C Columns:")
print(hla_c.columns)


# ============================================================
# STEP 5: KEEP REQUIRED COLUMNS
# ============================================================

required_columns = [

    "Allele",

    "Allele Frequency"
]

hla_a = hla_a[required_columns]

hla_b = hla_b[required_columns]

hla_c = hla_c[required_columns]


# ============================================================
# STEP 6: RENAME COLUMNS
# ============================================================

hla_a.columns = [
    "HLA",
    "Population_Frequency"
]

hla_b.columns = [
    "HLA",
    "Population_Frequency"
]

hla_c.columns = [
    "HLA",
    "Population_Frequency"
]


# ============================================================
# STEP 7: CONVERT FREQUENCY TO NUMERIC
# ============================================================

hla_a["Population_Frequency"] = pd.to_numeric(
    hla_a["Population_Frequency"],
    errors="coerce"
)

hla_b["Population_Frequency"] = pd.to_numeric(
    hla_b["Population_Frequency"],
    errors="coerce"
)

hla_c["Population_Frequency"] = pd.to_numeric(
    hla_c["Population_Frequency"],
    errors="coerce"
)


# ============================================================
# STEP 8: ADD HLA PREFIX
# ============================================================

hla_a["HLA"] = (
    "HLA-" +
    hla_a["HLA"].astype(str)
)

hla_b["HLA"] = (
    "HLA-" +
    hla_b["HLA"].astype(str)
)

hla_c["HLA"] = (
    "HLA-" +
    hla_c["HLA"].astype(str)
)


# ============================================================
# STEP 9: REMOVE MISSING VALUES
# ============================================================

hla_a = hla_a.dropna()

hla_b = hla_b.dropna()

hla_c = hla_c.dropna()


# ============================================================
# STEP 10: MERGE FILES
# ============================================================

print("\nMerging datasets...")

merged_hla = pd.concat(

    [
        hla_a,
        hla_b,
        hla_c
    ],

    ignore_index=True
)

print("Merge completed.")


# ============================================================
# STEP 11: REMOVE DUPLICATES
# ============================================================

merged_hla = merged_hla.drop_duplicates()

print("\nAfter duplicate removal:")
print(merged_hla.shape)


# ============================================================
# STEP 12: REMOVE INVALID FREQUENCIES
# ============================================================

merged_hla = merged_hla[
    merged_hla["Population_Frequency"] > 0
]


# ============================================================
# STEP 13: SORT BY FREQUENCY
# ============================================================

merged_hla = merged_hla.sort_values(

    by="Population_Frequency",

    ascending=False
)


# ============================================================
# STEP 14: SAVE FINAL FILE
# ============================================================

output_path = (
    r"D:\t-cell epitope\final_hla_population_frequency.csv"
)

merged_hla.to_csv(

    output_path,

    index=False
)


# ============================================================
# STEP 15: OUTPUT
# ============================================================

print("\n")
print("=" * 60)
print("FINAL HLA POPULATION DATASET CREATED")
print("=" * 60)

print("\nFinal Shape:")
print(merged_hla.shape)

print("\nTop Rows:")
print(merged_hla.head())

print("\nSaved at:")
print(output_path)

print("\nProject completed successfully.")


# ============================================================
# MERGE POPULATION DATASET WITH FINAL MERGED DATASET
# + LOG STANDARDIZATION
# + Z-SCORE NORMALIZATION
# ============================================================

import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler


# ============================================================
# STEP 1: LOAD DATASETS
# ============================================================

print("Loading datasets...")


# Main dataset
main_df = pd.read_csv(
    r"D:\t-cell epitope\final_merged_dataset.csv"
)

# Population frequency dataset
freq_df = pd.read_csv(
    r"D:\t-cell epitope\final_hla_population_frequency.csv"
)

print("Datasets loaded successfully.")


# ============================================================
# STEP 2: CHECK SHAPES
# ============================================================

print("\nMain Dataset Shape:")
print(main_df.shape)

print("\nPopulation Dataset Shape:")
print(freq_df.shape)


# ============================================================
# STEP 3: CLEAN HLA NAMES
# ============================================================

print("\nCleaning HLA names...")


main_df["HLA"] = (
    main_df["HLA"]
    .astype(str)
    .str.strip()
)

freq_df["HLA"] = (
    freq_df["HLA"]
    .astype(str)
    .str.strip()
)


# ============================================================
# STEP 4: REMOVE DUPLICATES
# ============================================================

print("\nRemoving duplicate HLA rows...")


freq_df = freq_df.drop_duplicates(
    subset=["HLA"]
)

print("After duplicate removal:")
print(freq_df.shape)


# ============================================================
# STEP 5: MERGE DATASETS
# ============================================================

print("\nMerging datasets...")


merged_df = main_df.merge(

    freq_df,

    on="HLA",

    how="left"
)

print("Merge completed.")


# ============================================================
# STEP 6: CHECK MISSING VALUES
# ============================================================

print("\nMissing frequency values:")

missing = merged_df[
    "Population_Frequency"
].isna().sum()

print(missing)


# ============================================================
# STEP 7: FILL MISSING VALUES
# ============================================================

print("\nFilling missing values...")


merged_df["Population_Frequency"] = (

    merged_df["Population_Frequency"]

    .fillna(0.01)
)

print("Missing values filled.")


# ============================================================
# STEP 8: LOG TRANSFORMATION
# ============================================================

print("\nApplying log transformation...")


merged_df["Population_Frequency"] = np.log1p(

    merged_df["Population_Frequency"]
)

print("Log transformation completed.")


# ============================================================
# STEP 9: STANDARDIZATION
# ============================================================

print("\nApplying z-score standardization...")


scaler = StandardScaler()

merged_df["Population_Frequency"] = (

    scaler.fit_transform(

        merged_df[["Population_Frequency"]]

    )
)

print("Standardization completed.")


# ============================================================
# STEP 10: VERIFY STANDARDIZATION
# ============================================================

print("\nFrequency Statistics After Standardization:")

print(

    merged_df["Population_Frequency"]

    .describe()
)


# ============================================================
# STEP 11: SAVE FINAL DATASET
# ============================================================

output_path = (
    r"D:\t-cell epitope\final_dataset_with_population.csv"
)

merged_df.to_csv(

    output_path,

    index=False
)

print("\nFinal dataset saved successfully.")


# ============================================================
# STEP 12: OUTPUT
# ============================================================

print("\n")
print("=" * 60)
print("FINAL DATASET CREATED SUCCESSFULLY")
print("=" * 60)

print("\nFinal Shape:")
print(merged_df.shape)

print("\nTop Rows:")
print(merged_df.head())

print("\nSaved at:")
print(output_path)

print("\nProject completed successfully.")
