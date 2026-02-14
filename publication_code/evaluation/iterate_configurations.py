import numpy as np
import os
import shutil
import sys
import multiprocessing as mp
import time
from prepare_seren_inputs import prepare_for_seren_eeg_tms, prepare_for_seren_meg_audiovis
sys.path.append(r"D:\Response_identifier\seren_code")
from seren import SEREN



def perform_seren_with_params(subject, stimtype):

    # determine params to iterate through
    temporal_bw_scales = [0.025, 0.05, 0.1, 0.2, 0.4, 'silverman', 'scott']
    spatial_sigmas = np.array([20, 30, 40, 50, 60, 70, 80])*1e-3 #in meters, spatial sigmas = spatial_radius in this case

    #determine subjects_dir and read the data from the respective directories
    if stimtype == 'TMS':
        subjects_dir = r"D:\Response_identifier\reftep_processed"
        out = prepare_for_seren_eeg_tms(subject, subjects_dir_tmseeg=subjects_dir, post_tmin_tmax=[0, 0.5], pre_tmin_tmax=[-0.5, -0.05], cov_method="diagonal_fixed", inverse_method="dSPM")
    else:
        subjects_dir = r"D:\Response_identifier\camcan_processed"
        out = prepare_for_seren_meg_audiovis(subject, subjects_dir_meg=subjects_dir, pre_timerange=[None, -0.03], post_timerange=[0, 0.5], cov_method="oas", inverse_method="dSPM", stimtype=stimtype)

    split_hemi = True if stimtype == 'visual' else False #define if to split hemis or not
    lower_peak_lim = 20 if stimtype == 'TMS' else 0

    epochs_post, forward, cov, inverse_operator, stc_evoked, stc_baseline, snr, positions, distances = out

    #define paths for seren instances to save to, remove if existing already
    serens_path = os.path.join(subjects_dir, subject, "serens_" + stimtype)
    if os.path.exists(serens_path):
        shutil.rmtree(serens_path)
    os.mkdir(serens_path)
    
    #iterate through different options
    start = time.perf_counter()
    print(f"Starting to perform SERENs for {subject} for stimtype {stimtype}...")
    n_clusters_serens = np.empty(shape=(len(temporal_bw_scales), len(spatial_sigmas)))
    for ind1, temporal_bw_scale in enumerate(temporal_bw_scales):
        for ind2, spatial_sigma in enumerate(spatial_sigmas):
            seren = SEREN(positions, bw_scale_sample=temporal_bw_scale, spatial_sigma=spatial_sigma, spatial_radius=spatial_sigma, split_hemi=split_hemi, lower_peak_lim=lower_peak_lim, max_sample_std=8)
            seren.fit_temporal_clusters(x=stc_evoked.data, x_baseline=stc_baseline.data)
            seren.fit_spatiotemporal_clusters()
            seren_filepath = os.path.join(serens_path, f"{subject}_seren_tbws_{temporal_bw_scale}_ss_{spatial_sigma}.pkl")
            if temporal_bw_scale == 0.05 and spatial_sigma == 40*1e-3:
                seren.save(seren_filepath)
            n_clusters_serens[ind1, ind2] = len(seren.get_cluster_info('spatiotemporal'))
    filepath_n_clusters =  os.path.join(serens_path, f"{subject}_n_clusters.npy")
    np.save(filepath_n_clusters, n_clusters_serens)
    end = time.perf_counter()
    print(f"Done performing SERENs for {subject} for stimtype {stimtype}.\n Took {end - start} seconds for {len(temporal_bw_scales)*len(spatial_sigmas)} configurations.")




# perform seren for multiple subjects using multiprocessing
if __name__ == "__main__":
    for stimtype in ['auditory', 'visual', 'TMS']:
        if stimtype == 'TMS':
            subjects_dir = r"D:\Response_identifier\reftep_processed"
        else:
            subjects_dir= r"D:\Response_identifier\camcan_processed"
        subjects = os.listdir(subjects_dir) #all subjects to use
        args = [(subject_id, stimtype) for subject_id in subjects] #define arguments for the starmap
        with mp.Pool(processes=20) as pool:
            pool.starmap(perform_seren_with_params, args)
        
            