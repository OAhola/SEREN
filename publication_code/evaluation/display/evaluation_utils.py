import mne
import os
import pandas as pd
from mne import Label
from sklearn.cluster import KMeans


def load_post_calibration_eeg_tms(subject, subjects_dir, post_tmin_tmax):
    # define filepaths
    subject_dir = os.path.join(subjects_dir, subject)
    epochs_post_filepath = os.path.join(subject_dir, f"{subject}_fixedprep_post.fif")

    # read the post-stimulus data and crop to the range of interest
    epochs_post = mne.read_epochs(epochs_post_filepath, verbose=False)
    epochs_post.crop(post_tmin_tmax[0], post_tmin_tmax[1])

    return epochs_post

def load_pre_calibration_eeg_tms(subject, subjects_dir, post_tmin_tmax):
    # define filepaths
    subject_dir = os.path.join(subjects_dir, subject)
    epochs_post_filepath = os.path.join(subject_dir, f"{subject}_calibration_post.fif")

    # read the post-stimulus data and crop to the range of interest
    epochs_post = mne.read_epochs(epochs_post_filepath, verbose=False)
    epochs_post.crop(post_tmin_tmax[0], post_tmin_tmax[1])

    return epochs_post






# ------------------------------------------------------------------------------------------------------------------------ #
# ------------------- Functions for aiding in creating summary measures for tables and plots ----------------------------- #

def count_vals_in_ranges(values, ranges):
    counts = [] # init list for counts
    for r0, r1 in ranges:
        n = sum((v >= r0) & (v < r1) for v in values) # number of values in the range
        counts.append(n) # counts for the current range
    return counts


def df_counts_in_ranges(df, time_ranges):
    df_counts = df.apply(lambda x: count_vals_in_ranges(x, time_ranges))
    df_counts = pd.DataFrame(df_counts.tolist(), columns=[f"[{r[0]}, {r[1]})" for r in time_ranges])
    summary = (df_counts.agg(['mean','std']).T.apply(lambda row: f"{row['mean']:.1f} ± {row['std']:.1f}",axis=1).to_frame(name='mean ± std'))
    return summary


def get_source_labels(vertex_inds, vertex_hemis, labels):
    nearest_labels = []
    for vertex_ind, hemi in zip(vertex_inds, vertex_hemis):
        # iterate through labels until a match is found
        match = next((label.name for label in labels if vertex_ind in label.vertices and label.hemi == hemi), None)
        nearest_labels.append(match)

    if None in nearest_labels:
        raise ValueError("All labels not properly found")
    return nearest_labels


def get_color(value, max_value, min_value, colormap):
    normalized_value = (value-min_value)/(max_value-min_value)
    color=colormap(normalized_value)
    return color


def get_adjusted_labels(labels_fsaverage, parts):
    """
    Splits the "unknown" labels into "parts" parts
    """
    unknown_labels = [label for label in labels_fsaverage if "unknown" in label.name.lower()] #unknown labels
    known_labels = [label for label in labels_fsaverage if "unknown" not in label.name.lower()] #known labels

    labels_new = []
    for label in unknown_labels:
        coords = label.pos #positions in the label
        kmeans = KMeans(n_clusters=parts, random_state=42).fit(coords) #KMeans clustering with parts clusters
        # create new labels
        for k in range(parts):
            idx = kmeans.labels_ == k
            labels_new.append(Label(label.vertices[idx], label.pos[idx], hemi=label.hemi, name= str(k) + "-" + label.name, subject='fsaverage'))

    labels_new += known_labels #update the full labels list
    return labels_new

def get_labels(subject, stimtype, labels_fsaverage):
        
    if stimtype == "TMS": #then use regular fsaverage
        labels = labels_fsaverage
    else:
        #morph labels from fsaverage to the "subject"
        labels = mne.morph_labels(labels_fsaverage, subject_to=subject, subject_from='fsaverage', verbose=False)

    return labels


def get_label_sizes(labels, src):
    #get the number of sources in each label after restricting to the respective source space
    label_sizes = {label.name: label.restrict(src).vertices.shape[0] for label in labels}
    return label_sizes



