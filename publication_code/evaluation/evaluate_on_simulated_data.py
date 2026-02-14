import mne
import numpy as np
import sys
sys.path.append(r"D:\Response_identifier\seren_code")
from seren import SEREN
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
import os
import multiprocessing as mp
import shutil

def random_with_fixed_mean_std(n, mean, std, rng):
    # random numbers
    x = rng.normal(loc=0.0, scale=1.0, size=n)
    # zero mean
    x -= x.mean()
    # scale to desired std
    x *= std / x.std()
    # shift to desired mean
    x += mean
    return x

def amplitudes_with_decays(positions, peak_amplitude, centroid_pos, k):
    distances =  np.linalg.norm(positions - centroid_pos, axis=1)
    # adjust decay rate so that amplitude at max distance = k * peak
    max_dist = distances.max() #maximum distance
    decay_rate = -np.log(k) / max_dist
    # exponential decay
    amplitudes = peak_amplitude * np.exp(-decay_rate * distances)
    return amplitudes

def evaluate(labels_pred, labels_gt):
    labels_gt_flat = labels_gt.reshape(-1)
    labels_pred_flat = labels_pred.reshape(-1)

    ari = adjusted_rand_score(labels_gt_flat, labels_pred_flat)
    nmi = normalized_mutual_info_score(labels_gt_flat, labels_pred_flat)
    mask = labels_gt > 0
    ari_active = adjusted_rand_score(
    labels_gt[mask].flatten(),
    labels_pred[mask].flatten()
    )
    nmi_active = normalized_mutual_info_score(
    labels_gt[mask].flatten(),
    labels_pred[mask].flatten()
    )
    results = {'ari':ari, 'nmi':nmi, 'ari_active':ari_active, 'nmi_active':nmi_active}
    #print(results)
    return results



def evaluate_on_simulated_stc(times, src, rng, seeds, extents, hemis, peak_amplitudes, peak_stds, peak_times, decays, all_positions, all_normals, percentile):
    labels = mne.grow_labels('fsaverage', seeds, extents, hemis, overlap=True)
    labels = [label.restrict(src) for label in labels] #restrict to the src
    sort_idx = np.argsort(extents)
    peak_amplitudes_sorted = peak_amplitudes[sort_idx]
    peak_stds_sorted = peak_stds[sort_idx]

    stc_data = np.zeros(shape=(all_normals.shape[0], len(times))) #init stc data
    gt_labels = np.zeros(shape=(all_normals.shape[0], len(times))) #init stc data ground truth

    for cluster_id, (label, peak_amplitude, peak_std, peak_time, k) in enumerate(zip(labels, peak_amplitudes_sorted, peak_stds_sorted, peak_times, decays)):
        com = label.center_of_mass(subject='fsaverage', restrict_vertices=True, surf='sphere')
        where = np.where(label.vertices==com)[0] #within label vertex id to map to positions
        pos_of_com = label.pos[where, :] #position of the center of mass
        peak_times_now = random_with_fixed_mean_std(len(label.vertices), peak_time, peak_std, rng) #randomize peak times
        amplitudes = amplitudes_with_decays(label.pos, peak_amplitude, pos_of_com, k) #amplitude values of sources
        width = 2*peak_std
        for amplitude, vert, peak_time_now in zip(amplitudes, label.vertices, peak_times_now):
            peak_time_now = np.round(peak_time_now).astype(int) #make sure peak time is an integer (sample)
            if peak_time_now < 0 or peak_time_now >= len(times):
                print(f"peak_time_now was {peak_time_now}. Skipping...")
                continue #dont take into account if the peak time exceeds bounds
            if label.hemi == "rh":
                vertnow = vert + all_positions[0].shape[0]
            else:
                vertnow = vert
            if np.sum(amplitudes <= amplitude) / len(amplitudes) >= percentile:
                gt_labels[vertnow, peak_time_now] = cluster_id + 1
            peak_source_tc = amplitude * np.exp(-((times - peak_time_now)**2) / (2 * width**2))
            stc_data[vertnow, :] += peak_source_tc
    stc_data = all_normals[:, :, None] * stc_data[:, None, :] #make the stcs normal to the cortical surface

    seren = SEREN(all_positions, bw_scale_sample=0.05, spatial_sigma=40*1e-3, spatial_radius=40*1e-3, local_percentile=percentile*100,
                temporal_prune_z_threshold=3, split_hemi=True, z_thresh_baseline=None, max_sample_std=8,
                min_cluster_size=0.005, min_inter_hemispheric_ratio=0.1,
                lower_peak_lim=0, upper_peak_lim=np.inf, temporal_amplitude_weight=False)
    fake_baseline = np.zeros_like(stc_data)
    seren.fit_temporal_clusters(x=stc_data, x_baseline=fake_baseline)
    seren.fit_spatiotemporal_clusters()
    spatiotemporal_clusters = seren.get_cluster_info('spatiotemporal')
    seren_labels = np.zeros(shape=(all_normals.shape[0], len(times))) #init seren labels
    for cluster in spatiotemporal_clusters:
        for source_index, peak_time in zip(cluster.source_indices, cluster.source_peak_samples):
            seren_labels[source_index, peak_time] = cluster.id + 1

    return evaluate(seren_labels, gt_labels)

def perform_simulations(n_responses, src, results_dir):
    #source positions as SEREN requires them
    in_use_left = np.where(src[0]['inuse'])[0]
    in_use_right = np.where(src[1]['inuse'])[0]
    positions_left  = src[0]['rr'][in_use_left]
    positions_right = src[1]['rr'][in_use_right]
    all_positions = [positions_left, positions_right]
    #normals
    normals_left  = src[0]['nn'][in_use_left]
    normals_right = src[1]['nn'][in_use_right]
    all_normals = [normals_left, normals_right]
    all_normals = np.concatenate((all_normals[0], all_normals[1]))
    all_normals = all_normals / np.linalg.norm(all_normals, axis=1, keepdims=True)
    percentiles = [0, 0.3, 0.6, 0.9] #percentile of amplitudes
    extents = np.arange(35, 81, step=1) #spatial radii of the responses (geodensic distances)
    possible_peak_amplitudes = np.arange(3, 11, step=1) #possible peak amplitudes
    possible_peak_stds = np.arange(2, 9, step=1) #possible tempooral stds of clusters
    times = np.arange(0, 501, step=1) #time range
    peak_times = np.arange(30, 451, step=15)
    rng = np.random.default_rng(42)
    possible_hemis = [0, 1] #left or right hemisphere
    possible_decays = [0.2, 0.35, 0.5] #min max amplitude relations based on distance
    trials = {}
    seeds = rng.integers(low=0, high=len(src[0]['inuse']), size=n_responses, endpoint=True)
    for percentile_ind, percentile in enumerate(percentiles):
        for n in range(1000):
            trials[f'{n_responses}_iter_{n}_perc_{percentile_ind}'] = {
                "extents": rng.choice(extents, size=n_responses, replace=True),
                "peak_amplitudes": rng.choice(possible_peak_amplitudes, size=n_responses, replace=True),
                "peak_stds": rng.choice(possible_peak_stds, size=n_responses, replace=True),
                "peak_times": rng.choice(peak_times, size=n_responses, replace=False),
                "hemis": rng.choice(possible_hemis, size=n_responses, replace=True),
                "decays": rng.choice(possible_decays, size=n_responses, replace=True),
                "percentile": percentile,
            }
            s = trials[f'{n_responses}_iter_{n}_perc_{percentile_ind}']
            results = evaluate_on_simulated_stc(times, src, rng, seeds, s['extents'], s['hemis'],
                                s['peak_amplitudes'], s['peak_stds'], s['peak_times'],
                                    s['decays'], all_positions, all_normals, percentile)
            trials[f'{n_responses}_iter_{n}_perc_{percentile_ind}']['results'] = results
    np.save(os.path.join(results_dir, f'{n_responses}_eval'), trials)

if __name__ == "__main__":
    os.environ['SUBJECTS_DIR'] = r"D:\Response_identifier\subjects_dir_fsaverage"
    src = mne.read_source_spaces(r"D:\Response_identifier\subjects_dir_fsaverage\fsaverage\fsaverage-ico4-src.fif", verbose=False)
    if len(src[0]['inuse']) != len(src[1]['inuse']):
        raise ValueError("check counts for both hemis")
    simulated_res_path = r"D:\Response_identifier\seren_code\evaluation\simulated_seren_results2"
    if os.path.exists(simulated_res_path):
        shutil.rmtree(simulated_res_path)
    os.mkdir(simulated_res_path)

    n_responses_arr = np.arange(1,21,step=1)
    overall_res = []
    args = [(n, src, simulated_res_path) for n in n_responses_arr] #define arguments for the starmap
    with mp.Pool(processes=20) as pool:
        pool.starmap(perform_simulations, args)
           





