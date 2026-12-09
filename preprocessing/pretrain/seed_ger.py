"""Pack SEED-GER for pretraining.

All pretraining corpora share one recipe: referential (unipolar) montage, resampling
to 200 Hz, band-pass and notch filtering, and one ``dataset.hdf5`` per corpus read by
the pretraining dataloader.

References
    Liu et al. (2022). Identifying similarities and differences in emotion
        recognition with EEG and eye movements among Chinese, German, and French
        people. Journal of Neural Engineering 19(2):026012.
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
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # preprocessing/ on the import path
from conf.config import OUT_ROOT, cfg, standard_1020

# Setup Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)


def get_args():
    parser = argparse.ArgumentParser(description='SEED-GER Preprocessing for Foundation Model')
    parser.add_argument('--dataset', default='SEED_GER', type=str)
    parser.add_argument('--output_dir', default=str(OUT_ROOT), type=str)
    parser.add_argument('--rsfreq', type=int, default=200, help='Resampling frequency')
    parser.add_argument('--l_freq', type=float, default=0.1, help='Low cut freq (HPF)')
    parser.add_argument('--h_freq', type=float, default=75.0, help='High cut freq (LPF)')
    parser.add_argument('--notch_freq', type=float, default=50.0, help='Notch filter freq')
    parser.add_argument('--crop_size', type=int, default=10, help='Seconds to crop from tail only')
    parser.add_argument('--n_jobs', type=int, default=4, help='Number of CPU cores')
    return parser.parse_args()

# Mastoid reference electrodes; kept out so the corpus holds the 62-channel scalp montage.
NON_SCALP = {'M1', 'M2'}


def split_chs(ch_names):
    std_names = []
    dropped_names = []
    standard_upper = [c.upper() for c in standard_1020]
    
    for ch in ch_names:
        clean_ch = ch.split('-')[-1].upper()
        if clean_ch in standard_upper and clean_ch not in NON_SCALP:
            std_names.append(ch)
        else:
            dropped_names.append(ch)
    return std_names, dropped_names

def process_file(file_path, args):
    try:
        # Load Neuroscan .cnt file
        raw = mne.io.read_raw_cnt(file_path, data_format='int32', preload=True, verbose=False)
        
        # 1. Resample
        if raw.info['sfreq'] != args.rsfreq:
            raw.resample(args.rsfreq, n_jobs=args.n_jobs)
            
        # 2. Filter
        raw.filter(l_freq=args.l_freq, h_freq=args.h_freq, n_jobs=args.n_jobs, verbose=False)
        raw.notch_filter(args.notch_freq, n_jobs=args.n_jobs, verbose=False)
        
        # 3. Crop tail
        total_dur = raw.times[-1]
        if total_dur <= args.crop_size:
            logger.warning(f"File {file_path.name} too short ({total_dur:.1f}s), skipping.")
            return None, None
            
        raw.crop(tmin=0, tmax=total_dur - args.crop_size)
        
        ch_names = raw.info['ch_names']
        data = raw.get_data(units='uV')
        
        return data, ch_names
    except Exception as e:
        logger.error(f"Error processing {file_path.name}: {e}")
        return None, None

# SEED-GER Labels from EEG-DE-features (consistent across sessions and subjects)
# Contains 15 trials per session.
SEED_GER_LABELS = [2, 0, 1, 2, 0, 1, 2, 1, 0, 1, 2, 1, 0, 1, 2]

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
    
    # Find CNT files
    cnt_files = list(input_root.glob("**/*.cnt"))
    if not cnt_files:
        logger.error(f"No CNT files found in {input_root}")
        sys.exit(1)
        
    csv_header = ['ID', 'Total_Orig_Chs', 'Final_EEG_Count', 'Final_EEG_Names', 'Dropped_Channels', 'Duration_s']
    
    with h5py.File(h5_path, 'w') as f, open(csv_file, 'w', newline='', encoding='utf-8') as f_csv:
        writer = csv.DictWriter(f_csv, fieldnames=csv_header)
        writer.writeheader()
        
        for cnt_file in tqdm(cnt_files, desc=f"Preprocessing {args.dataset}"):
            file_stem = cnt_file.stem # 1_1, 2_3 etc.
            parts = file_stem.split('_')
            subject_id = parts[0] if len(parts) > 0 else "unknown"
            session_id = parts[1] if len(parts) > 1 else "1"
            
            data, ch_names = process_file(cnt_file, args)
            if data is not None:
                std_names, dropped_names = split_chs(ch_names)
                std_idx = [ch_names.index(n) for n in std_names]
                std_data = data[std_idx]
                
                duration = std_data.shape[1] / args.rsfreq
                max_amp = np.max(np.abs(std_data))
                
                group_name = file_stem
                if group_name in f:
                    del f[group_name]
                
                grp = f.create_group(group_name)
                dset = grp.create_dataset('eeg', data=std_data.astype(np.float32), 
                                          chunks=(std_data.shape[0], args.rsfreq),
                                          compression='gzip', compression_opts=4)
                
                dset.attrs['chOrder'] = [n.encode('utf-8') for n in std_names]
                dset.attrs['subject'] = subject_id
                dset.attrs['session'] = session_id
                
                # Append SEED-GER labels array to group
                grp.attrs['session_labels'] = SEED_GER_LABELS
                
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
