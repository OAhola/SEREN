import pandas as pd
import os

def define_subjects_to_use(filepath):
    note_headers = ['p2_MEG_Rest','p2_MEG_SMT_passive','p2_MEG_general_notes','p2_MEG_SMT']
    df = pd.read_csv(filepath, sep="\t")
    subset = df[(df['p2_age'].between(18, 50, inclusive='both'))]
    mask = subset[note_headers].apply(lambda col:
            col.str.contains("sleep|drows|nois|magnetic|hpi|sigh|message|sensor|echo|glasses|sound|not watching|tired|colour|color|ear",
            case=False, na=False, regex=True)).any(axis=1)
    cleaned_subset = subset[~mask]
    #save the cleaned subset
    cleaned_subset_path = r"D:\Response_identifier\metadata\camcan_subjects_cleaned.tsv"
    if not os.path.exists(cleaned_subset_path):
        cleaned_subset.to_csv(cleaned_subset_path, sep="\t")
    else:
        raise ValueError("The subset of subjects tsv file already exists.")

define_subjects_to_use(r"D:\camcan\cc700\meg\pipeline\release005\BIDSsep\passive\participants.tsv")