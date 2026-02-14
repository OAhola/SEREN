import mne
import os

def create_src_and_forward(subject, camcan_path, fsaverage_mri_dir, task):
    #define filepaths
    mri_dir = os.path.join(fsaverage_mri_dir, subject)
    raw_filepath = os.path.join(camcan_path, fr"cc700\meg\pipeline\release005\BIDSsep\{task}\{subject}\meg\{subject}_task-{task}_meg.fif")
    transpath = os.path.join(mri_dir,fr"{subject}_{task}_fsaverage-trans.fif")
    bempath = os.path.join(mri_dir, "bem", f"{subject}-5120-5120-5120-bem.fif")

    #create source space
    src = mne.setup_source_space(subject, subjects_dir=fsaverage_mri_dir, spacing='ico4')
    srcpath = os.path.join(mri_dir, fr"{subject}-fsaverage-ico4-src.fif")
    mne.write_source_spaces(srcpath, src) # save

    # create the bem solution and the forward model
    info = mne.io.read_info(raw_filepath)
    trans = mne.read_trans(transpath)
    bem_surfaces = mne.read_bem_surfaces(bempath)
    # make the bem solution
    bem = mne.make_bem_solution(bem_surfaces)
    # make the forward model
    forward = mne.make_forward_solution(info, trans, src, bem)
    # save the solutions
    bempath = os.path.join(mri_dir, fr"{subject}_{task}_fsaverage-bem.fif")
    fwdpath = os.path.join(mri_dir, fr"{subject}_{task}_fsaverage-fwd.fif")
    mne.write_bem_solution(bempath, bem)
    mne.write_forward_solution(fwdpath, forward)


task = 'passive'
fsaverage_mri_dir = r"D:\Response_identifier\subjects_dir_fsaverage"
camcan_path = r"D:\camcan"
camcan_processed_path = r"D:\Response_identifier\camcan_processed"
for subject in os.listdir(camcan_processed_path):
    create_src_and_forward(subject, camcan_path, fsaverage_mri_dir, task)