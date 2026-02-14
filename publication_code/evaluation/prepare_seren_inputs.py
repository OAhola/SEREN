import numpy as np
import mne
import os
from collections import Counter

# ----------------------------------------------------------------------------------------------------------------------- #
# ----- Functions for preparing SEREN inputs --------- #

def calculate_snr(evoked_post, evoked_pre, allowed_channel_types):
    # Assumes that both evoked_post and evoked_pre have been baseline-corrected in some way!

    ch_types_post = evoked_post.get_channel_types()
    ch_types_pre = evoked_pre.get_channel_types()

    # check the channel structures
    if ch_types_post != ch_types_pre or evoked_post.ch_names != evoked_pre.ch_names:
        raise ValueError("Different channels in evoked_pre and evoked_post")
    ch_types = list(set(ch_types_pre)) # unique channel types
    all_valid = all(item in allowed_channel_types for item in ch_types) # check that only valid channels are present
    if not all_valid:
        raise ValueError("Only eeg, mag, or grad channel types are valid for SNR determination.")
    
    # extract the data structures from the evoked structures
    data_post = evoked_post.data
    data_pre = evoked_pre.data

    # determine scalars for calculating snr contributions for different sensors
    counts = Counter(ch_types_pre)
    total = np.sum(list(counts.values()))
    snr = 0 # initialize the snr as 0
    for ch_type in ch_types:
        indices = np.where(np.array(ch_types_pre) == ch_type)[0] # channel indices of this channel type
        # subselection of pre and post data
        noise = data_pre[indices,:]
        signal = data_post[indices,:]
        # calculate the mean root mean squared values
        mrms_noise = np.mean(np.sqrt(np.mean(noise**2, axis=1)))
        mrms_signal = np.mean(np.sqrt(np.mean(signal**2, axis=1)))
        # calculate the ratios to add to the SNR
        snr += (counts[ch_type] / total) * (mrms_signal / mrms_noise)

    return snr

def positions_from_src(src_filepath):
    src = mne.read_source_spaces(src_filepath, verbose=False)
    # positions
    in_use_left = np.where(src[0]['inuse'])[0]
    in_use_right = np.where(src[1]['inuse'])[0]
    positions_left  = src[0]['rr'][in_use_left]
    positions_right = src[1]['rr'][in_use_right]

    #geodensic distances for surface source spaces
    distances_left = src[0]['dist'][np.ix_(in_use_left, in_use_left)].toarray()
    distances_right = src[1]['dist'][np.ix_(in_use_right, in_use_right)].toarray()

    return [positions_left, positions_right], [distances_left, distances_right]


def prepare_for_seren_meg_audiovis(subject, subjects_dir_meg, pre_timerange, post_timerange, cov_method, inverse_method, stimtype, return_pre=False):
    # define filepaths
    subject_dir_meg = os.path.join(subjects_dir_meg, subject)
    epochs_path = os.path.join(subject_dir_meg,f"{subject}_processed_passive-epo.fif")
    forward_filepath = fr"D:\Response_identifier\subjects_dir_fsaverage\{subject}\{subject}_passive_fsaverage-fwd.fif"
    src_filepath = fr"D:\Response_identifier\subjects_dir_fsaverage\{subject}\{subject}-fsaverage-ico4-src.fif"
    try:
        epochs = mne.read_epochs(epochs_path, verbose=False)
    except FileNotFoundError:
        return None
    epochs.apply_baseline((pre_timerange[0], pre_timerange[1]), verbose=False)
    epochs_pre = epochs.copy().crop(pre_timerange[0], pre_timerange[1])

    # compute the covariance from the pre-stim epochs using cov_method (and get the rank from info)
    cov = mne.compute_covariance(epochs_pre, rank='info', method=cov_method, verbose=False)
    epochs = epochs[stimtype] #pick the current stimtype
    epochs_post = epochs.copy().crop(post_timerange[0],post_timerange[1])
    evoked = epochs.copy().average() # get the average responses to the stimulation type
    snr = calculate_snr(epochs_post.copy().average(), epochs_pre.copy().average(), allowed_channel_types=['mag', 'grad'])
    lambda2 = 1/(snr**2)
    # read the forward solution and compute the inverse operator
    forward = mne.read_forward_solution(forward_filepath, verbose=False)
    inverse_operator = mne.minimum_norm.make_inverse_operator(evoked.info, forward, cov, fixed=False, loose=0.2, depth=0.8, verbose=False)

    # compute the source time courses using inverse_method and regularize with lambda2
    stc = mne.minimum_norm.apply_inverse(evoked, inverse_operator, lambda2=lambda2, method=inverse_method, pick_ori='vector', verbose=False)

    #crop the source time courses to the time ranges
    stc_evoked = stc.copy().crop(post_timerange[0], post_timerange[1])
    stc_baseline = stc.copy().crop(pre_timerange[0], pre_timerange[1])

    positions, distances = positions_from_src(src_filepath)
    if return_pre:
        return epochs_post, forward, cov, inverse_operator, stc_evoked, stc_baseline, snr, positions, distances, epochs_pre[stimtype]
    return epochs_post, forward, cov, inverse_operator, stc_evoked, stc_baseline, snr, positions, distances



def prepare_for_seren_eeg_tms(subject, subjects_dir_tmseeg, post_tmin_tmax, pre_tmin_tmax, cov_method, inverse_method, return_pre=False):
    # define filepaths
    subject_dir = os.path.join(subjects_dir_tmseeg, subject)
    epochs_post_filepath = os.path.join(subject_dir, f"{subject}_calibration_post.fif")
    epochs_pre_filepath = os.path.join(subject_dir, f"{subject}_calibration_pre.fif")
    forward_filepath = r"D:\Response_identifier\subjects_dir_fsaverage\fsaverage\fsaverage_eeg-fwd.fif"
    src_filepath = r"D:\Response_identifier\subjects_dir_fsaverage\fsaverage\fsaverage-ico4-src.fif"

    #read the post-stimulus data and crop to the range of interest
    epochs_post = mne.read_epochs(epochs_post_filepath, verbose=False)
    epochs_post.crop(post_tmin_tmax[0], post_tmin_tmax[1]).set_eeg_reference(projection=True, verbose=False)

    #read the pre-stimulus data and crop to the range of interest and baseline correct
    epochs_pre = mne.read_epochs(epochs_pre_filepath, verbose=False)
    epochs_pre.crop(pre_tmin_tmax[0], pre_tmin_tmax[1]).apply_baseline((None,None),verbose=False).set_eeg_reference(projection=True, verbose=False)
    snr = calculate_snr(epochs_post.copy().average(), epochs_pre.copy().average(), allowed_channel_types=['eeg'])
    lambda2 = 1.5/(snr**2)

    #compute the "noise covariance" from the pre-stimulus epochs using the given cov_method
    cov = mne.compute_covariance(epochs_pre, method=cov_method, verbose=False)

    # get the average "responses" in pre- and post
    evoked_post = epochs_post.copy().average()
    evoked_pre = epochs_pre.copy().average()

    #read the forward operator
    forward = mne.read_forward_solution(forward_filepath, verbose=False)

    #create the inverse operator
    inverse_operator = mne.minimum_norm.make_inverse_operator(evoked_post.info, forward, cov, fixed=False, loose=0.2, depth=0.8, verbose=False)

    # compute the source time courses using inverse_method and regularize with lambda2
    stc_evoked = mne.minimum_norm.apply_inverse(evoked_post, inverse_operator, lambda2=lambda2, method=inverse_method, pick_ori='vector', verbose=False)
    stc_baseline = mne.minimum_norm.apply_inverse(evoked_pre, inverse_operator, lambda2=lambda2, method=inverse_method, pick_ori='vector', verbose=False)

    positions, distances = positions_from_src(src_filepath)

    if return_pre:
        return epochs_post, forward, cov, inverse_operator, stc_evoked, stc_baseline, snr, positions, distances, epochs_pre
    return epochs_post, forward, cov, inverse_operator, stc_evoked, stc_baseline, snr, positions, distances
