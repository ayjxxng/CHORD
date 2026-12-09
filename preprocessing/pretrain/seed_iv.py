"""Pack SEED-IV for pretraining.

All pretraining corpora share one recipe: referential (unipolar) montage, resampling
to 200 Hz, band-pass and notch filtering, and one ``dataset.hdf5`` per corpus read by
the pretraining dataloader.

References
    Zheng et al. (2019). EmotionMeter: A Multimodal Framework for Recognizing Human
        Emotions. IEEE Trans. Cybernetics 49(3):1110-1122.
"""
# -*- coding: utf-8 -*-
import h5py
import numpy as np
import mne
import argparse
from pathlib import Path
from tqdm import tqdm
import logging
import csv
import re
import scipy.io
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # preprocessing/ on the import path
from conf.config import OUT_ROOT, cfg, standard_1020

# Setup Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

# SJTU SEED 62 Channel Order (Standard for SEED/SEED-IV)
SEED_CHANNELS = [
    'FP1', 'FPZ', 'FP2', 'AF3', 'AF4', 'F7', 'F5', 'F3', 'F1', 'FZ', 
    'F2', 'F4', 'F6', 'F8', 'FT7', 'FC5', 'FC3', 'FC1', 'FCZ', 'FC2', 
    'FC4', 'FC6', 'FT8', 'T7', 'C5', 'C3', 'C1', 'CZ', 'C2', 'C4', 
    'C6', 'T8', 'TP7', 'CP5', 'CP3', 'CP1', 'CPZ', 'CP2', 'CP4', 'CP6', 
    'TP8', 'P7', 'P5', 'P3', 'P1', 'PZ', 'P2', 'P4', 'P6', 'P8', 
    'PO7', 'PO5', 'PO3', 'POZ', 'PO4', 'PO6', 'PO8', 'CB1', 'O1', 'OZ', 
    'O2', 'CB2'
]

def get_args():
    parser = argparse.ArgumentParser(description='SEED-IV Preprocessing for Foundation Model')
    parser.add_argument('--dataset', default='SEED_IV', type=str)
    parser.add_argument('--output_dir', default=str(OUT_ROOT), type=str)
    parser.add_argument('--rsfreq', type=int, default=200, help='Resampling frequency')
    parser.add_argument('--l_freq', type=float, default=0.1, help='Low cut freq (HPF)')
    parser.add_argument('--h_freq', type=float, default=75.0, help='High cut freq (LPF)')
    parser.add_argument('--notch_freq', type=float, default=50.0, help='Notch filter freq')
    parser.add_argument('--crop_size', type=int, default=10, help='Seconds to crop from tail only')
    parser.add_argument('--n_jobs', type=int, default=4, help='Number of CPU cores')
    return parser.parse_args()

def split_chs(ch_names):
    std_names = []
    dropped_names = []
    standard_upper = [c.upper() for c in standard_1020]
    
    for ch in ch_names:
        clean_ch = ch.split('-')[-1].split(' ')[-1].upper()
        if clean_ch in standard_upper:
            std_names.append(ch)
        else:
            dropped_names.append(ch)
    return std_names, dropped_names

def process_trial_data(data, args, sfreq=200):
    """
    Wrap trial data in MNE Raw for standardized filtering.
    """
    try:
        info = mne.create_info(ch_names=SEED_CHANNELS, sfreq=sfreq, ch_types='eeg')
        raw = mne.io.RawArray(data, info, verbose=False)
        
        # 1. Resample if needed
        if sfreq != args.rsfreq:
            raw.resample(args.rsfreq, n_jobs=args.n_jobs)
            
        # 2. Filter
        raw.filter(l_freq=args.l_freq, h_freq=args.h_freq, n_jobs=args.n_jobs, verbose=False)
        raw.notch_filter(args.notch_freq, n_jobs=args.n_jobs, verbose=False)
        
        # 3. Crop tail
        total_dur = raw.times[-1]
        if total_dur <= args.crop_size:
            return None, None
            
        raw.crop(tmin=0, tmax=total_dur - args.crop_size)
        
        return raw.get_data(), raw.ch_names
    except Exception as e:
        logger.error(f"Error in trial processing: {e}")
        return None, None

# SEED-IV Label Map: 3 sessions x 24 trials (0: Neutral, 1: Sad, 2: Fear, 3: Happy)
SEED_IV_LABELS = np.array([
    [1,2,3,0,2,0,0,1,0,1,2,1,1,1,2,3,2,2,3,3,0,3,0,3], # Session 1
    [2,1,3,0,0,2,0,2,3,3,2,3,2,0,1,1,2,1,0,3,0,1,3,1], # Session 2
    [1,2,2,1,3,3,3,1,1,2,1,0,2,3,3,0,2,3,0,0,2,0,1,0]  # Session 3
])

def main():
    args = get_args()
    
    if args.dataset not in cfg:
        logger.error(f"Dataset {args.dataset} not found in config.py")
        sys.exit(1)
        
    input_root = Path(cfg[args.dataset]['raw_path'])
    output_root = Path(args.output_dir) / args.dataset
    output_root.mkdir(parents=True, exist_ok=True)
    
    h5_path = output_root / "dataset.hdf5"
    csv_file = output_root / "preprocessing.csv"
    log_file = output_root / "preprocessing.log"
    
    # Setup file logging
    fh = logging.FileHandler(log_file, mode='a', encoding='utf-8')
    fh.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(message)s'))
    logger.addHandler(fh)
    
    # Find MAT files
    mat_files = list(input_root.glob("eeg_raw_data/**/*.mat"))
    # Exclude label files if any
    mat_files = [f for f in mat_files if 'label.mat' not in f.name]
    
    if not mat_files:
        logger.error(f"No MAT files found in {input_root}")
        sys.exit(1)
        
    csv_header = ['ID', 'Total_Orig_Chs', 'Final_EEG_Count', 'Final_EEG_Names', 'Dropped_Channels', 'Duration_s']
    
    with h5py.File(h5_path, 'w') as f, open(csv_file, 'w', newline='', encoding='utf-8') as f_csv:
        writer = csv.DictWriter(f_csv, fieldnames=csv_header)
        writer.writeheader()
        
        for mat_file in tqdm(mat_files, desc=f"Preprocessing {args.dataset}"):
            session_name = mat_file.parent.name
            
            try:
                session_idx = int(session_name)
            except ValueError:
                session_idx = 1
                
            mat_data = scipy.io.loadmat(mat_file)
            
            eeg_keys = [k for k in mat_data.keys() if 'eeg' in k and not k.startswith('__')]
            
            for key in eeg_keys:
                try:
                    match = re.search(r'eeg(\d+)', key)
                    trial_idx = int(match.group(1)) if match else 1
                except Exception:
                    trial_idx = 1
                
                raw_data = mat_data[key].astype(np.float64)
                data, ch_names = process_trial_data(raw_data, args)
                if data is not None:
                    std_names, dropped_names = split_chs(ch_names)
                    std_idx = [ch_names.index(n) for n in std_names]
                    std_data = data[std_idx]
                    
                    duration = std_data.shape[1] / args.rsfreq
                    max_amp = np.max(np.abs(std_data))
                    
                    group_name = f"{mat_file.stem}_trial{trial_idx}"
                    
                    if group_name in f:
                        del f[group_name]
                    
                    grp = f.create_group(group_name)
                    dset = grp.create_dataset('eeg', data=std_data.astype(np.float32), 
                                              chunks=(std_data.shape[0], args.rsfreq),
                                              compression='gzip', compression_opts=4)
                    
                    dset.attrs['chOrder'] = [n.encode('utf-8') for n in std_names]
                    
                    # Store Label
                    if 0 < session_idx <= 3 and 0 < trial_idx <= 24:
                        label = int(SEED_IV_LABELS[session_idx-1, trial_idx-1])
                        dset.attrs['label'] = label
                        dset.attrs['session'] = session_idx
                        dset.attrs['trial'] = trial_idx
                        
                    grp.attrs['lFreq'] = args.l_freq
                    grp.attrs['hFreq'] = args.h_freq
                    grp.attrs['rsFreq'] = args.rsfreq
                    grp.attrs['notchFreq'] = args.notch_freq
                    grp.attrs['duration_s'] = duration
                    grp.attrs['max_amp'] = max_amp
                    
                    writer.writerow({
                        'ID': group_name,
                        'Total_Orig_Chs': len(ch_names),
                        'Final_EEG_Count': len(std_names),
                        'Final_EEG_Names': ', '.join(std_names),
                        'Dropped_Channels': ', '.join(dropped_names),
                        'Duration_s': f"{duration:.1f}"
                    })
                    f_csv.flush()

    logger.info(f"Completed: {h5_path}")

if __name__ == '__main__':
    main()
