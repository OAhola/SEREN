import numpy as np # hepful for fast vectorized calculations
from scipy.signal import find_peaks # for finding local maxima
from scipy.stats import gaussian_kde # kernel density estimation
from scipy.spatial import cKDTree # for neighborhood searching
import matplotlib.pyplot as plt # plotting tools
import pickle # for aiding loading and saving
import warnings
import os # path management



class SEREN:
    def __init__(self, positions, spatial_sigma, spatial_radius, bw_scale_sample,
                local_percentile=30, temporal_prune_z_threshold=3, split_hemi=False,
                z_thresh_baseline=4, max_sample_std=None, min_cluster_size=0.02, min_inter_hemispheric_ratio=0.1,
                lower_peak_lim=0, upper_peak_lim=np.inf, temporal_amplitude_weight=False):
        
        """
        Spatiotemporal Event Response ENcoding ("SEREN")
        Spatiotemporal clustering of cortical activity.
        

        Parameters
        ----------
        positions : list of np.ndarray
            List of 3D coordinate arrays (R³), one per hemisphere. 
            Each array should have shape (N_hemi, 3),
            where N_hemi is the number of spatial locations in the hemisphere.

        spatial_sigma : float or int
            Standard deviation of the Gaussian kernel (in the same units as positions) used for
            spatial smoothing and density estimation.

        spatial_radius : float or int
            Spatial neighborhood radius (in the same units as positions) used for local maxima
            detection and Gaussian kernel evaluation. Only points within this
            radius contribute to spatially local clusters.

        bw_scale_sample : float or int
            Bandwidth scaling factor applied during sampling or kernel density
            estimation. Controls the effective kernel width relative to the
            data.

        local_percentile : float or int, default=30
            Percentile (between 0 and 100) threshold applied relative to the local maximum smoothed
            amplitude. Only points with amplitudes above this percentile of
            the cluster peak are retained.

        temporal_prune_z_threshold : float or int, default=3
            Z-score threshold for temporal pruning. Ensures that all time samples
            within a spatiotemporal cluster remain within ± this Z-score.

        split_hemi : bool, default=False
            If True, clusters are restricted to a single hemisphere.
            If False, clusters may span both hemispheres.

        z_thresh_baseline : float or int, default=4
            Z-score threshold used for restricting the searched peak space to ones with amplitudes exceeding the baseline.

        max_sample_std : float or int or None, default=None
            Maximum allowed standard deviation across time samples for temporal clusters. 

        min_cluster_size : float or int, default=0.02
            Minimum cluster size threshold.
            The minimum cluster size in sources is defined as np.ceil(min_cluster_size * number_of_sources).

        min_inter_hemispheric_ratio : float or int, default=0.1
            Minimum ratio (between 0 and 1) of cluster representation across hemispheres
            when bilateral clustering is allowed. Lower values favor unilateral
            clusters; higher values enforce bilateral presence. This is ignored if split_hemi=False.

        lower_peak_lim : float or int, default=0
            Lower sample bound on acceptable peaks.

        upper_peak_lim : float or int, default=np.inf
            Upper sample bound on acceptable peaks.

        temporal_amplitude_weight : bool, default=False
            If True, temporal peak kernel density estimation is weighted by peak amplitude,
            giving greater influence to higher-amplitude sample points.

        SEREN works with samples. After its use, the respective times can be computed when the sampling frequency is known.
        """

        self.positions = np.concatenate((positions[0], positions[1])) # source positions, array of size (n_positions x 3)
        self.n_sources = self.positions.shape[0] # the number of positions

        #spatial clustering parameters
        self.spatial_sigma = spatial_sigma   # smoothing radius of gaussian kernel in the same units as positions
        self.spatial_radius = spatial_radius # radius of detecting local maxima in the same units as positions
        self.local_percentile = local_percentile  # keep vertices >= x% of local maximum
        self.temporal_amplitude_weight = temporal_amplitude_weight # whether to weight temporal gaussian kernel with amplitudes
        self.temporal_prune_z_threshold = temporal_prune_z_threshold # pruning threshold for spatiotemporal clusters

        
        #define which positions exist in which hemisphere
        self.source_indices = np.arange(0, self.n_sources, 1)
        self.source_indices_left = np.arange(0, positions[0].shape[0], 1)
        self.source_indices_right = np.arange(positions[1].shape[0], self.positions.shape[0], 1)

        # Build KD-tree
        tree = cKDTree(self.positions)
        # Find neighbors within radius r
        self.neighbors_idx = tree.query_ball_point(self.positions, r=self.spatial_radius)  # indices of neighbors in the spatial radius

        self.bw_scale = bw_scale_sample
        self.split_hemi = split_hemi
        if max_sample_std is None:
            warnings.warn("max_sample_std was not specified by the user. It should be determined based on the sampling frequency. Using max_sample_std=8.")
        self.max_sample_std = 8 if max_sample_std is None else max_sample_std
        self.lower_peak_lim = lower_peak_lim
        self.upper_peak_lim = upper_peak_lim

        self.min_cluster_size = np.ceil(min_cluster_size * self.n_sources).astype(int)
        self.min_inter_hemispheric_ratio = min_inter_hemispheric_ratio

        self.z_thresh_baseline = z_thresh_baseline


        # Initialize the cluster and source estimate-related variables as None. This helps in tracking which computations have been done.
        self.temporal_clusters = None
        self.spatiotemporal_clusters = None
        self.magnitudes = None
        self.x = None
        self.sample_grid = None
        self.active_filters_per_sample = {}
        self.orthogonalized_filters_per_sample = {}
        self.calibrated_cluster_samples = []
    
    def fit_temporal_clusters(self, x, x_baseline):

        """
        x : np.ndarray
        Source time courses during the active period. Expected shape is
        (n_sources, n_orientations, n_times_active), where `n_orientations`
        is 3 for vector-valued sources.

        x_baseline : np.ndarray
        Source time courses during the baseline period. Expected shape is
        (n_sources, n_orientations, n_times_baseline), where `n_orientations`
        is 3 for vector-valued sources.
        """

        if x.ndim == 3 and x_baseline.ndim == 3: # then sources are in free orientation
            magnitudes = np.linalg.norm(x, axis=1) # the source strengths for each time point at their current orientations
            magnitudes_baseline = np.linalg.norm(x_baseline, axis=1)
        else:
            raise ValueError("The source time courses (x and x_baseline) should both be arrays of (n_sources x n_orientations x n_times (of active/baseline)).")
        
        # save the source time courses and their magnitudes to the class stucture for later use
        self.magnitudes = magnitudes # source magnitudes
        self.x = x # source time courses
        self.sample_grid = np.arange(0, magnitudes.shape[1], 1) # sample numbers for each time point
        
        baseline_mean, baseline_std = np.mean(magnitudes_baseline), np.std(magnitudes_baseline) # mean and std across all sources and times of the baseline period
        self._find_peaks_from_data(magnitudes, baseline_mean, baseline_std) #find and initialize structures for all peaks and z-score filtered peaks
        self._cluster_peak_samples() #create clusters based on found and filtered peak samples


    def fit_spatiotemporal_clusters(self):

        if self.temporal_clusters is None:
            raise ValueError("Temporal clusters have not been computed. Compute them using fit_temporal_clusters() before fitting spatiotemporal clusters.")
        
        self._cluster_positions() # call positional clustering


    def _find_peaks_from_data(self, magnitudes, baseline_mean, baseline_std):
        self.peaks_per_source = []
        self.amplitudes_of_peaks_per_source = []
        self.peak_sources = []
        for source_index, source_time_course in enumerate(magnitudes):
            peaks, _ = find_peaks(source_time_course) # indices of peak times in the source time course
            self.peaks_per_source.append(peaks) # add the indices to the per source list
            self.amplitudes_of_peaks_per_source.append(source_time_course[peaks]) # add the corresponding peak amplitudes to the per source list
            self.peak_sources.append(np.full(len(peaks), source_index)) # used for mapping between peaks and their corresponding sources
        
        # flatten all peaks across all sources
        all_peak_indices = np.concatenate(self.peaks_per_source)
        all_peak_amplitudes = np.concatenate(self.amplitudes_of_peaks_per_source)
        all_peak_sources = np.concatenate(self.peak_sources)

        # filter the peaks based on their prominences and amplitudes relative to baseline activity
        self.filtered_peak_indices_per_source, self.filtered_peak_amplitudes_per_source, self.filtered_peak_source_indices = self._define_filtered_peaks(
            all_peak_indices,
            all_peak_amplitudes,  
            all_peak_sources, 
            baseline_mean, 
            baseline_std)

    
    def _define_filtered_peaks(self, all_peak_indices, all_peak_amplitudes, all_peak_sources, baseline_mean, baseline_std):

        # find robust peaks based on z-score across peak prominences and amplitudes
        keep_mask = np.zeros_like(all_peak_indices, dtype=bool)

        for index in range(len(all_peak_indices)):
            if baseline_std != 0:
                global_z = (all_peak_amplitudes[index] - baseline_mean) / baseline_std  # z-score of the current peak relative to the baseline activity
            else:
                global_z = np.inf

            # check if z-score thresholds are exceeded and proceed accordingly
            if self.z_thresh_baseline is not None:
                if global_z > self.z_thresh_baseline:
                    #if local_p < self.p_thresh_window:
                    keep_mask[index] = True # mark the peak to be used in compact clustering in time (samples) and later in space
            else:
                keep_mask[index] = True
        # reconstruct the per-source structure for the peaks that exceed the z-score thresholds
        filtered_peak_indices_per_source = []
        filtered_peak_amplitudes_per_source = [] 
        filtered_peak_source_indices = []
        for index in range(self.n_sources):
            valid_source_mask = (all_peak_sources == index) & keep_mask # peaks of the current source that were kept
            filtered_peak_indices_per_source.append(all_peak_indices[valid_source_mask])
            filtered_peak_amplitudes_per_source.append(all_peak_amplitudes[valid_source_mask])
            filtered_peak_source_indices.append(all_peak_sources[valid_source_mask])

        return filtered_peak_indices_per_source, filtered_peak_amplitudes_per_source, filtered_peak_source_indices




    def _cluster_peak_samples(self):

        flattened_peak_indices = np.array([(s, t) for s, arr in enumerate(self.filtered_peak_indices_per_source) for t in arr]) # create a flat structure for peak source and time indices
        all_peaks = flattened_peak_indices[:, 1].reshape(-1,1) # all filtered peaks 
        all_source_indices = flattened_peak_indices[:, 0].reshape(-1,1) # all sources (corresponding to the sources of each peak)

        # fit the gaussian kernel density
        flattened_peak_amplitudes = np.array([(s, t) for s, arr in enumerate(self.filtered_peak_amplitudes_per_source) for t in arr]) # create a flat structure for peak source and time indices
        weights = flattened_peak_amplitudes[:,1] if self.temporal_amplitude_weight else None
        kde = gaussian_kde(all_peaks.reshape(1, -1), bw_method=self.bw_scale, weights=weights) # fit kde
        all_amplitudes = flattened_peak_amplitudes[:,1].reshape(-1,1) 

        # evaluate the kde on the sample grid
        density = kde(self.sample_grid) # density in the grid over time
        kde_peaks, _ = find_peaks(density) # find the peaks in the density
        self.kde_peaks = kde_peaks # set the kde peak args
        self.kde = density # set the kde


        # get the temporal distances
        temporal_distances = np.abs(all_peaks - self.kde_peaks.reshape(1, -1))
        labels = np.argmin(temporal_distances, axis=1) # assign to the nearest center

        clusters_temporal = [] # initalize the rough temporal cluster structure
        for cluster_id in np.unique(labels):
            # all peak indices in this cluster
            peak_source_indices_in_cluster = all_source_indices[labels == cluster_id]
            peak_time_indices_in_cluster = all_peaks[labels == cluster_id]
            peak_amplitudes_in_cluster = all_amplitudes[labels == cluster_id]

            # check that one source does not have two peaks within the same cluster. If this happens, then keep the one that is closer to the cluster center.
            best_for_source = self._best_belonging_source(peak_source_indices_in_cluster, peak_time_indices_in_cluster, peak_amplitudes_in_cluster, self.kde_peaks[cluster_id])

            cluster_items = best_for_source.copy()
            
            if len(list(cluster_items.keys())) < self.min_cluster_size:
                continue

            cluster_samples = np.array([t for _, t, _ in cluster_items.values()]) #get the cluster times (samples)

            cluster_items = self._prune_cluster_time(cluster_samples, cluster_items, cluster_id) #updated cluster items (after pruning)

            if len(list(cluster_items.keys())) < self.min_cluster_size: #check if cluster is large enough
                continue

            clusters_temporal.append(list(cluster_items.values()))
            
        self._create_cluster_struct(clusters_temporal, "temporal") # create the cluster information dictionary for the computed temporal peak clusters


    def _prune_cluster_time(self, cluster_times, cluster_items, cluster_id):
        while np.std(cluster_times) > self.max_sample_std:
            center = self.kde_peaks[cluster_id]
            # find the farthest peak
            farthest_idx = np.argmax(np.abs(cluster_times - center))
            # find corresponding source key
            source_to_remove = list(cluster_items.keys())[farthest_idx]
            # remove the item
            cluster_items.pop(source_to_remove)
            # update times
            cluster_times = np.array([t for _, t, _ in cluster_items.values()])
            if len(cluster_times) == 0:
                break
        return cluster_items



    def _best_belonging_source(self, peak_source_indices_in_cluster, peak_time_indices_in_cluster, peak_amplitudes_in_cluster, cluster_center):
        # check that one source does not have two peaks within the same cluster. If this happens, then keep the one that is closer to the cluster center.
        best_for_source = {} # init dictionary for saving best peaks for a given source
        for source_index, peak_index, amplitude in zip(peak_source_indices_in_cluster, peak_time_indices_in_cluster, peak_amplitudes_in_cluster):

            if peak_index < self.lower_peak_lim or peak_index > self.upper_peak_lim: #check that the peak index is in the range of interest or allowed range
                continue # if not, then continue

            source_index = int(source_index)
            peak_index = int(peak_index)
            if source_index not in best_for_source: # then assign
                best_for_source[source_index] = (source_index, peak_index, amplitude)
            else: # check which one is closer to the cluster center
                if abs(peak_index - cluster_center) < abs(best_for_source[source_index][1] - cluster_center):
                    best_for_source[source_index] = (source_index, peak_index, amplitude)
        return best_for_source
  

    def _cluster_positions(self):
        t_clusts = self.temporal_clusters # peak time clusters

        clusters = [] # initialize list for storing the spatially compact clusters

        for cluster_id in range(len(t_clusts)): # go through the temporal clusters
            temporal_cluster = t_clusts[cluster_id]

            f_c = np.zeros(shape=self.positions.shape[0]) #init f_c with zeros
            f_c[temporal_cluster.source_indices] = temporal_cluster.source_amplitudes.flatten() #fill f_c with amplitudes where required

            # Compute smoothed values
            smoothed_values = np.zeros_like(f_c)
            for i in range(self.n_sources): # go through all sources
                nbrs = self.neighbors_idx[i]  # indices of neighbors
                dist = np.linalg.norm(self.positions[nbrs] - self.positions[i], axis=1)  # distances
                weights = np.exp(-(dist**2) / (2*self.spatial_sigma**2))            # Gaussian weights
                smoothed_values[i] = np.sum(weights * f_c[nbrs]) / np.sum(weights) # set the smoothed value to the array

            temporal_cluster._set_smooth_activity_map(smoothed_values) #set the smooth activity map for the temporal cluster


            #find local maxima in the neighborhood
            local_maxima = []
            for i in range(self.n_sources):
                smoothed_neighboring_values = np.array([smoothed_values[ind] for ind in self.neighbors_idx[i]])
                if all(smoothed_values[i] >= smoothed_neighboring_values): #check if local maxima is found
                    local_maxima.append(i)


            # define blobs / clusters
            for idx in local_maxima:
                peak_val = smoothed_values[idx] #value of local maxima
                # select vertices near the peak
                nbr_idx = self.neighbors_idx[idx]
                blob_region = np.array([i for i in nbr_idx if smoothed_values[i] >= peak_val * self.local_percentile/100 and i in temporal_cluster.source_indices])
                data = [(i,
                        temporal_cluster.source_peak_samples[np.where(temporal_cluster.source_indices==i)[0]][0],
                        temporal_cluster.source_amplitudes[np.where(temporal_cluster.source_indices==i)[0]][0])
                        for i in blob_region] #cluster data
            
                # check for cluster sizes, distributions and hemispherical locality
                if len(data) >= self.min_cluster_size:
                    data = self._local_prune_z_time(data, self.temporal_prune_z_threshold) #reject those points that have outlying peak times (sample indices)
                    if len(data) >= self.min_cluster_size:

                        if self.split_hemi:
                            #check inter-hemispheric blobs and constrain them if necessary
                            blobs_sizes = [] #init simple list for blobs and their sizes
                            for s_inds in [self.source_indices_left, self.source_indices_right]:
                                blob = [(i, t, a) for i, t, a in data if i in s_inds]
                                blobs_sizes.append((len(blob), blob))
                            for active_blob in blobs_sizes:
                                ratio = active_blob[0] / (blobs_sizes[0][0] + blobs_sizes[1][0])
                                if ratio < self.min_inter_hemispheric_ratio: #ratio test for non empty blobs
                                    continue
                                else:
                                    clusters.append(active_blob[1])
                        else: #then just append the blob
                            clusters.append([(i, t, a) for i, t, a in data])

        self._create_cluster_struct(clusters, "spatiotemporal") # create the cluster information dictionary for the computed spatially compact peak clusters


    def _local_prune_z_time(self, data, z_threshold):
        #iteratively drops the worst z-scored datapoint based on time (samples) until the data is within z_threshold
        data = data.copy()
        while True:
            times = np.array([x[0] for x in data])
            mean_time = np.mean(times)
            std_time = np.std(times)
            if std_time == 0:
                break
            z = (times - mean_time) / std_time
            idx = np.argmax(np.abs(z))
            # Stop when all remaining points are within threshold
            if np.abs(z[idx]) <= z_threshold:
                break
            # drop a single element
            data.pop(idx)
        return data


    def _create_cluster_struct(self, clusters, type_of_cluster):
        clusters.sort(key=lambda c: np.mean([t for _, t, _ in c])) #sort the clusters by mean time (samples)

        # fill seren clusters structures
        seren_clusters = [SerenCluster(type_of_cluster, cluster, self.positions, id, self.x) for id, cluster in enumerate(clusters)]
        
        if type_of_cluster == "temporal":
            self.temporal_clusters = seren_clusters
        elif type_of_cluster == "spatiotemporal":
            self.spatiotemporal_clusters = seren_clusters
        else:
            raise ValueError("type_of_cluster should be temporal or spatiotemporal.")


    #calibration of filters

    def calibrate_filters(self, clusters, forward, ch_type, std_scale=None, use_samples=None, directions="unnormalized"):

        filter_weights = []
        if use_samples is None:
            samples = []
        else:
            samples = use_samples
        ids = []
        for cluster in clusters:
            ids.append(cluster.id)
            source_columns = np.hstack([[3*i, 3*i+1, 3*i+2] for i in cluster.source_indices]) # columns of the sources in free orientation
            selected_forward = forward[:, source_columns] # pick the forwards of the sources
            if directions=="unnormalized":
                peak_vectors = cluster.activations_peaks # vector-valued peak activations
            elif directions=="normalized":
                peak_vectors = cluster.self.normalized_peak_activations # vector-valued normalized peak activations
            else:
                raise ValueError("directions should be a string: unnormalized or normalized")
            weights = np.matmul(selected_forward, peak_vectors.reshape(-1, 1)).flatten() # w = selected_forward * vector-valued peak activations 
            cluster._set_filter_weights(weights, ch_type) # set the weights
            filter_weights.append(weights)

            if use_samples is None and std_scale is not None:
                samples_std = np.std(cluster.source_peak_samples)
                min_sample = cluster.min_max_peak_sample[0] - np.floor(std_scale*samples_std).astype(int) - 1
                max_sample = cluster.min_max_peak_sample[1] + np.ceil(std_scale*samples_std).astype(int) + 1
                range_now = (min_sample, max_sample)
                samples.append(range_now)
                cluster._set_calibrated_sample_range(range_now)

        self.calibrated_cluster_samples = samples

        
        """#assign filters for each time point
        Nt = self.sample_grid[-1]
        
        self.orthogonalized_filters_per_sample[ch_type] = [[] for _ in range(Nt)]
        self.active_filters_per_sample[ch_type] =[ [] for _ in range(Nt)]
        for k, (t_min, t_max) in zip(ids, samples):
            for t in range(t_min, t_max + 1):
                if t >= Nt:
                    continue
                self.active_filters_per_sample[ch_type][t].append((filter_weights[k],k))

        for t in range(Nt):
            active = [val[0] for val in self.active_filters_per_sample[ch_type][t]] # list of vectors
            ks = [val[1] for val in self.active_filters_per_sample[ch_type][t]]
            if len(active) == 0:
                continue
            W = np.column_stack([w.reshape(-1,1) for w in active])  # (D,K)

            ortho_t = []

            for ind, k in enumerate(ks):
                w_c = W[:, ind]

                # other filters
                W_others = np.delete(W, ind, axis=1)

                w_c_perp = self._orthogonalize_filter_against_others(w_c, W_others) #orthogonalize
                ortho_t.append((w_c_perp, k))

            self.orthogonalized_filters_per_sample[ch_type][t] = ortho_t"""


        
    """def _orthogonalize_filter_against_others(self, w_c, W_others):
        if W_others.size == 0:  # no active neighboring clusters
            return w_c  # nothing to project out
        
        D = w_c.shape[0]

        # Orthogonal projector onto column space of W_others
        # P = W (WᵀW)⁻¹ Wᵀ
        G = W_others.T @ W_others  # Gram matrix (K x K)
        G_inv = np.linalg.inv(G)
        P = W_others @ G_inv @ W_others.T

        # Compute w_c_perp = (I - P) w_c
        w_c_perp = (np.eye(D) - P) @ w_c

        return w_c_perp"""


    def get_cluster_info(self, cluster_type):
        if cluster_type == 'spatiotemporal':
            return self.spatiotemporal_clusters
        elif cluster_type == 'temporal':
            return self.temporal_clusters
        else:
            raise ValueError("cluster_type should be temporal or spatiotemporal.")
        
    
    def save(self, filepath, overwrite=False):
        # check filepath and add proper .pkl extension if it is not present
        if not filepath.endswith(".pkl"):
            filepath += ".pkl"
        # check overwriting options
        if os.path.exists(filepath) and overwrite is not True:
            raise FileExistsError(f"The file can not be overwritten when {overwrite=}. Use overwrite=True to force overwriting.")
        # save the instance to a file
        with open(filepath, "wb") as f:
            pickle.dump(self, f)






#-------------------------------------------- Methods/functions for visualization --------------------------------------------#

    def plot_clusters(self, cluster_type='spatiotemporal', add_point=False, show=True, plot_inds=[]):
        clusters = self.get_cluster_info(cluster_type)
        positions = self.positions
        figures = []
        for cluster_id in range(len(clusters)):
            if len(plot_inds) > 0:
                if cluster_id not in plot_inds:
                    continue
            title = (
                f"Cluster {cluster_id} + mean ± std "
                f"{np.mean(clusters[cluster_id].source_peak_samples):.1f} ± "
                f"{np.std(clusters[cluster_id].source_peak_samples):.1f}"
                )
            cluster_indices = clusters[cluster_id].source_indices # indices to highlight in the plot
            fig = plt.figure()
            ax = fig.add_subplot(111, projection='3d')
            non_cluster_indices = np.setdiff1d(np.arange(positions.shape[0]),cluster_indices) # source indices not in the cluster
            # scatter plot the positions
            ax.scatter(positions[non_cluster_indices, 0], positions[non_cluster_indices, 1], positions[non_cluster_indices, 2], c='gray', label='non-cluster positions')
            ax.scatter(positions[cluster_indices, 0], positions[cluster_indices, 1], positions[cluster_indices, 2], c='red', s=100, label='cluster positions')
            if add_point is not False:
                ax.scatter(add_point[0],add_point[1],add_point[2], c='blue', s=100)

            # set axis labels
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            ax.set_zlabel("z")
            ax.legend() # set the legends
            fig.suptitle(title) # set the title
            if show:
                plt.show() # show the figure if the user wants it
            figures.append(fig)

        return figures # return the list of figures
    
    
    def plot_kde(self, show=True, annotate_peaks=True):
        fig = plt.figure() # init plot
        ax = fig.add_subplot(111) # add an axis
        ax.plot(self.sample_grid, self.kde) # plot the kde
        if annotate_peaks: # then annotate the peaks
            ax.plot(self.kde_peaks, self.kde[self.kde_peaks], 'ro')
        # set labels and titles
        ax.set_xlabel("Time (samples)")
        ax.set_ylabel("Kernel density")
        fig.suptitle(f"Kernel density, bandwidth = {self.bw_scale}")
        if show:
            plt.show()
        return fig # return the figure

#-------------------------------------------- Functions for checking inputs --------------------------------------------#

    def _check_init_inputs(self, positions, min_pos_distance, min_sample_distance):

        #check the positions
        if not isinstance(positions, np.ndarray) or positions.shape[-1] != 3:
            raise ValueError("positions should be a numpy array of shape (n_sources, 3)")
        
        #check min_pos_distance
        if (min_pos_distance is not None) and (not isinstance(min_pos_distance, (int, float))):
            raise ValueError("min_pos_distance should be numeric or None (int, float, or None).")
        
        #check the min_sample_distance
        if not isinstance(min_sample_distance, (int)):
            raise ValueError("min_sample_distance should be an integer (int).")
        


# function for loading a seren instance
def load_seren(filepath):
    # load the seren instance from a filepath and return it
    with open(filepath, "rb") as f:
        seren = pickle.load(f)
    return seren



# class for the clusters in seren
class SerenCluster:

    def __init__(self, type_of_cluster, sources_and_samples, all_positions, id, x):

        self.type_of_cluster = type_of_cluster # what kind of cluster this is
        self.id = id # id of the cluster. This allows tracking clusters between the SerenCluster instances and SEREN
        self.parent_positions = all_positions #all positions in the source space, makes plotting easier

        self.source_indices = np.array([val[0] for val in sources_and_samples]) # the indices of the sources
        self.positions = all_positions[self.source_indices, :] # within-cluster source positions
        self.n_sources = len(self.source_indices) # number of sources in the cluster
        self.source_amplitudes = np.array([val[2] for val in sources_and_samples])

        self.source_peak_samples = np.array([val[1] for val in sources_and_samples]) # the time indices (samples) of the peaks of each source in the cluster
        self.min_max_peak_sample = (np.min(self.source_peak_samples), np.max(self.source_peak_samples)) # min and max time index of peak times

        self.smooth_activity_map = None
        activations = np.array([x[j, :, :] for j in self.source_indices])
        self.activations_peaks = np.array([activations[j, :, self.source_peak_samples[j]] for j in range(self.n_sources)])
        self.normalized_peak_activations = self.activations_peaks / np.linalg.norm(self.activations_peaks, axis=1, keepdims=True)
        self.source_amplitudes_in_peak_activations = (activations * self.normalized_peak_activations[:, :, np.newaxis]).sum(axis=1)
        self.filter_weights = {}
        self.calibrated_sample_range = None


    def _set_smooth_activity_map(self, activity_map):
        self.smooth_activity_map = activity_map

    def _set_filter_weights(self, weights, ch_type):
        self.filter_weights[ch_type] = weights

    def _set_calibrated_sample_range(self, min_max_range):
        self.calibrated_sample_range = min_max_range


    def plot_smooth_activity_map(self, figsize=(10,8)):
        if self.smooth_activity_map is None:
            raise ValueError("The smooth activity map can only be plotted for temporal clusters that have the smooth activity map.")
        
        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(111, projection='3d')
        p = ax.scatter(
            self.parent_positions[:,0],  self.parent_positions[:,1],  self.parent_positions[:,2],
            c=self.smooth_activity_map,
            cmap='hot',
            s=20
        )
        fig.colorbar(p, label='Smoothed Activation')
        ax.set_title('Smoothed Activation Map Across Positions')
        fig.show()
