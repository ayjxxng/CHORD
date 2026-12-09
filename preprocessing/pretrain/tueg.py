"""Pack the TUH EEG Corpus (TUEG) for pretraining.

Participants of TUAB, TUEV and TUSL are excluded, so those corpora must also be
present under ``CHORD_RAW_ROOT``.

All pretraining corpora share one recipe: referential (unipolar) montage, resampling
to 200 Hz, band-pass and notch filtering, and one ``dataset.hdf5`` per corpus read by
the pretraining dataloader.

References
    Obeid & Picone (2016). The Temple University Hospital EEG Data Corpus.
        Frontiers in Neuroscience 10:196.
"""
import os
import argparse
import logging
import h5py
import numpy as np
import mne
from pathlib import Path
from tqdm import tqdm
from rich.logging import RichHandler
from rich.console import Console
import csv
import sys

# Add project root for config import
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # preprocessing/ on the import path
from conf.config import OUT_ROOT, cfg, standard_1020

# Suppress MNE/Joblib parallel noise
mne.set_log_level('WARNING')
logging.getLogger('joblib').setLevel(logging.ERROR)

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(message)s',
    datefmt="[%X]",
    handlers=[RichHandler(rich_tracebacks=True, console=Console(width=120))]
)
logger = logging.getLogger("TUEG-Preproc")

def split_chs(ch_names):
    """
    Split into standard (10-10 position) and dropped channels.
    Matches using cleaned names (e.g. EEG FP1-REF -> FP1).
    """
    std_names = []
    dropped_names = []
    
    # Mastoid (M1/M2) and physiological channels are excluded even when their
    # names appear in standard_1020.
    EXCLUDE_CHANNELS = ['M1', 'M2', 'VEO', 'HEO', 'ECG', 'EKG', 'EMG', 'EOG', 'PHOTIC']
    
    # Canonical 10-10/10-05 scalp positions.
    std_set = set([s.upper() for s in standard_1020])
    
    for ch in ch_names:
        # Strip the 'EEG ' prefix and the reference suffix,
        # e.g. 'EEG FP1-REF' -> 'FP1', 'EEG FP1-LE' -> 'FP1'
        clean = ch.replace('EEG ', '').replace('-REF', '').replace('-LE', '').upper().strip()
        
        is_excluded = any(ex in clean for ex in EXCLUDE_CHANNELS)
        
        if not is_excluded and clean in std_set:
            std_names.append(ch)
        else:
            dropped_names.append(ch)
            
    return std_names, dropped_names

def get_args():
    parser = argparse.ArgumentParser(description='TUEG Pretraining Data Preprocessing')
    parser.add_argument('--dataset', default='TUEG', type=str, help='Dataset key in config.py')
    parser.add_argument('--output_dir', default=str(OUT_ROOT), type=str)
    parser.add_argument('--rsfreq', type=int, default=200, help='Resampling frequency')
    parser.add_argument('--l_freq', type=float, default=0.1, help='Low cut freq (HPF)')
    parser.add_argument('--h_freq', type=float, default=75.0, help='High cut freq (LPF)')
    parser.add_argument('--notch_freq', type=float, default=60.0, help='Notch filter freq')
    parser.add_argument('--crop_size', type=int, default=10, help='Seconds to crop from tail only')
    parser.add_argument('--n_jobs', type=int, default=4, help='Number of CPU cores for MNE parallelism')
    return parser.parse_args()

def get_excluded_subjects():
    """Collect evaluation-subject IDs excluded from TUEG pretraining."""
    downstream = ['TUAB', 'TUEV', 'TUSL']
    excluded = set()

    for ds in downstream:
        raw_path = cfg.get(ds, {}).get('raw_path')
        if not raw_path or not os.path.exists(raw_path):
            raise SystemExit(
                f"[exclusion] {ds} not found at {raw_path!r}. The evaluation corpora are "
                f"required so their subjects can be removed from TUEG; point "
                f"CHORD_RAW_ROOT at a tree that contains them."
            )
        for edf in Path(raw_path).glob("**/*.edf"):
            excluded.add(edf.stem.split('_')[0])

    if not excluded:
        raise SystemExit("[exclusion] no evaluation subject IDs were found.")
    return excluded


def process_file(file_path, args):
    """Loads, filters, and prepares signal data."""
    try:
        # 1. Load EDF
        raw = mne.io.read_raw_edf(file_path, preload=True, verbose=False)
        
        # Determine valid TCP montage
        if '01_tcp_ar' not in str(file_path) and '02_tcp_le' not in str(file_path) and '03_tcp_ar_a' not in str(file_path):
            logger.warning(f"File {file_path.name} is not a supported TCP montage, skipping.")
            return None, None
            
        # 2. Resample
        if raw.info['sfreq'] != args.rsfreq:
            raw.resample(args.rsfreq, n_jobs=args.n_jobs)
            
        # Filter safety check (e.g. 0.1Hz FIR filter needs ~33 seconds at 200Hz)
        min_len_samples = (3.3 / args.l_freq) * args.rsfreq
        if raw.n_times < min_len_samples:
             logger.warning(f"File {file_path.name} too short for FIR filter ({raw.times[-1]:.1f}s), skipping.")
             return None, None
        
        # 3. Filter
        raw.filter(l_freq=args.l_freq, h_freq=args.h_freq, n_jobs=args.n_jobs, verbose=False)
        raw.notch_filter(args.notch_freq, n_jobs=args.n_jobs, verbose=False)
        
        # 4. Crop (Tail only)
        total_dur = raw.times[-1]
        if total_dur <= args.crop_size:
            logger.warning(f"File {file_path.name} too short after filter check ({total_dur:.1f}s), skipping.")
            return None, None
            
        raw.crop(tmin=0, tmax=total_dur - args.crop_size)
        
        # 5. Extract EEG data in uV
        ch_names = raw.info['ch_names']
        data = raw.get_data(units='uV')
        
        return data, ch_names
        
    except Exception as e:
        logger.error(f"Error processing {file_path.name}: {e}")
        return None, None

def main():
    args = get_args()
    
    if args.dataset not in cfg:
        logger.error(f"Dataset {args.dataset} not found in config.py")
        sys.exit(1)
        
    input_dir = cfg[args.dataset].get('raw_path') or cfg[args.dataset].get('path')
    if not input_dir:
        logger.error(f"No input path found for {args.dataset} in config.py")
        sys.exit(1)
        
    input_root = Path(input_dir)
    output_root = Path(args.output_dir) / args.dataset
    output_root.mkdir(parents=True, exist_ok=True)
    
    h5_path = output_root / 'dataset.hdf5'
    csv_file = output_root / 'preprocessing_info.csv'
    log_file = output_root / 'preprocessing.log'

    fh = logging.FileHandler(log_file, mode='a', encoding='utf-8')
    fh.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(message)s'))
    logger.addHandler(fh)
    
    excluded_subjects = get_excluded_subjects()
    all_edf_files = list(input_root.glob("**/*.edf"))
    
    # Filter out excluded subjects
    edf_files = []
    skipped_count = 0
    for edf in all_edf_files:
        subj = edf.stem.split('_')[0]
        if subj in excluded_subjects:
            skipped_count += 1
        else:
            edf_files.append(edf)
            
    if not edf_files:
        logger.error(f"No valid EDF files found in {input_root} after filtering exclusions.")
        sys.exit(1)
        
    csv_header = ['ID', 'Total_Orig_Chs', 'Final_EEG_Count', 'Final_EEG_Names', 'Dropped_Channels', 'Duration_s']
    
    with h5py.File(h5_path, 'w') as f, open(csv_file, 'w', newline='', encoding='utf-8') as f_csv:
        writer = csv.DictWriter(f_csv, fieldnames=csv_header)
        writer.writeheader()
        
        for edf_file in tqdm(edf_files, desc=f"Preprocessing {args.dataset}"):
            file_stem = edf_file.stem
            subject_id = file_stem.split('_')[0]
            group_name = f"{subject_id}_{file_stem}"
            
            data, ch_names = process_file(edf_file, args)
            if data is not None:
                std_names, dropped_names = split_chs(ch_names)
                
                if len(std_names) == 0:
                    logger.warning(f"No standard 10-10 channels found in {edf_file.name}, skipping.")
                    continue
                
                std_idx = [ch_names.index(n) for n in std_names]
                std_data = data[std_idx]
                max_amp = np.max(np.abs(std_data))
                duration = std_data.shape[1] / args.rsfreq
                
                if group_name in f:
                    del f[group_name]
                
                grp = f.create_group(group_name)
                dset = grp.create_dataset('eeg', data=std_data.astype(np.float32), 
                                          chunks=(std_data.shape[0], args.rsfreq),
                                          compression='gzip', compression_opts=4)
                
                dset.attrs['chOrder'] = [n.encode('utf-8') for n in std_names]
                
                # Metadata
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
