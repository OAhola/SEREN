import mne
import os
from mne.coreg import Coregistration
import numpy as np

# performing automated coregistration following guidelines from 
# https://mne.tools/stable/auto_tutorials/forward/25_automated_coreg.html#sphx-glr-auto-tutorials-forward-25-automated-coreg-py
# Jon M. Houck and Eric D. Claus. A comparison of automated and manual co-registration for magnetoencephalography.
# PLOS ONE, 15:e0232100, 2020. doi:10.1371/journal.pone.0232100.

def automated_coreg_with_mri_scaling(subject, task, camcan_path, subjects_mri_dir):
    
    raw_fname = os.path.join(camcan_path, fr"cc700\meg\pipeline\release005\BIDSsep\{task}\{subject}\meg\{subject}_task-{task}_meg.fif") # MEG recording filepath
    info = mne.io.read_info(raw_fname) # read the info structure including the digitization information 

    coreg = Coregistration(info, 'fsaverage', subjects_mri_dir, fiducials='auto') #init the coreg instance
    coreg.fit_fiducials(lpa_weight=1.0, nasion_weight=1.0, rpa_weight=1.0) #fit to "fiducials"
    coreg.set_scale_mode('3-axis') # set 3-axis scale mode on
    coreg.fit_icp(n_iterations=6, nasion_weight=1.0) # initial icp fit
    coreg.omit_head_shape_points(distance = 5.0/1000) # omit bad head shape points
    coreg.fit_icp(n_iterations=20, nasion_weight=1.0) # second icp fit after omitting bad head shape points

    mne.scale_mri('fsaverage', subject, coreg.scale, overwrite=True) #scale the fsaverage MRI to the head shape of the subject

    subject_transpath = os.path.join(subjects_mri_dir,f'{subject}',f'{subject}_{task}_fsaverage-trans.fif')
    mne.write_trans(subject_transpath, coreg.trans) #save the transformation

    #compute digitization-to-mri distances
    dists = coreg.compute_dig_mri_distances()
    distances_path = os.path.join(subjects_mri_dir,f'{subject}',f'{subject}_{task}_fsaverage-coreg_dig_mri_distances.npy')
    np.save(distances_path, dists)



# define paths
camcan_path = r"D:\camcan"
subjects_mri_dir = r"D:\Response_identifier\subjects_dir_fsaverage"
camcan_processed_path = r"D:\Response_identifier\camcan_processed"

task = 'passive'
os.environ['SUBJECTS_DIR'] = subjects_mri_dir

for subject in os.listdir(camcan_processed_path):
    automated_coreg_with_mri_scaling(subject, task, camcan_path, subjects_mri_dir)