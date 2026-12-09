"""Pack the Inria BCI Challenge corpus for pretraining.

All pretraining corpora share one recipe: referential (unipolar) montage, resampling
to 200 Hz, band-pass and notch filtering, and one ``dataset.hdf5`` per corpus read by
the pretraining dataloader.

References
    Perrin et al. (2012). Objective and subjective evaluation of online error
        correction during P300-based spelling.
        Advances in Human-Computer Interaction 2012:578295.
"""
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
import pandas as pd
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
logger = logging.getLogger("Inria-Preproc")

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
        # Strip the 'EEG ' prefix and the reference suffix, if any.
        clean = ch.replace('EEG ', '').replace('-REF', '').replace('-LE', '').upper().strip()
        
        is_excluded = any(ex in clean for ex in EXCLUDE_CHANNELS)
        
        if not is_excluded and clean in std_set:
            std_names.append(ch)
        else:
            dropped_names.append(ch)
            
    return std_names, dropped_names

def get_args():
    parser = argparse.ArgumentParser(description='Inria EEG Preprocessing for Foundation Model')
    parser.add_argument('--dataset', default='Inria', type=str, help='Dataset key in config.py')
    parser.add_argument('--output_dir', default=str(OUT_ROOT), type=str)
    parser.add_argument('--rsfreq', type=int, default=200, help='Resampling frequency')
    parser.add_argument('--l_freq', type=float, default=0.1, help='Low cut freq (HPF)')
    parser.add_argument('--h_freq', type=float, default=75.0, help='High cut freq (LPF)')
    parser.add_argument('--notch_freq', type=float, default=50.0, help='Notch filter freq')
    parser.add_argument('--crop_size', type=int, default=10, help='Seconds to crop from tail only')
    parser.add_argument('--n_jobs', type=int, default=4, help='Number of CPU cores for MNE parallelism')
    return parser.parse_args()

def process_file(file_path, args, ch_names):
    try:
        # 1. Load CSV
        df = pd.read_csv(file_path)
        
        # Inria CSV format: Time, 56 EEG Channels, FeedBackEvent
        # Extract EEG data (columns 1 to 56)
        eeg_data = df.iloc[:, 1:57].values.T
        
        # MNE RawArray
        # Inria sampling rate is 200 Hz
        info = mne.create_info(ch_names=ch_names, sfreq=200.0, ch_types='eeg')
        raw = mne.io.RawArray(eeg_data, info, verbose=False)
        
        # 2. Resample
        if raw.info['sfreq'] != args.rsfreq:
            raw.resample(args.rsfreq, n_jobs=args.n_jobs)
        
        # 3. Filter
        raw.filter(l_freq=args.l_freq, h_freq=args.h_freq, n_jobs=args.n_jobs, verbose=False)
        raw.notch_filter(args.notch_freq, n_jobs=args.n_jobs, verbose=False)
        
        # 4. Crop (Tail only)
        total_dur = raw.times[-1]
        if total_dur <= args.crop_size:
            logger.warning(f"File {file_path.name} too short ({total_dur:.1f}s), skipping.")
            return None, None
            
        raw.crop(tmin=0, tmax=total_dur - args.crop_size)
        
        data = raw.get_data()
        return data, ch_names
        
    except Exception as e:
        logger.error(f"Error processing {file_path.name}: {e}")
        return None, None

def main():
    args = get_args()
    
    # 1. Resolve paths from config
    if args.dataset not in cfg:
        logger.error(f"Dataset {args.dataset} not found in config.py")
        sys.exit(1)
        
    # Use raw_path or fallback to path
    input_dir = cfg[args.dataset].get('raw_path') or cfg[args.dataset].get('path')
    if not input_dir:
        logger.error(f"No input path found for {args.dataset} in config.py")
        sys.exit(1)
        
    input_root = Path(input_dir)
    # We create a specific folder for each dataset inside the output_dir
    output_root = Path(args.output_dir) / args.dataset
    output_root.mkdir(parents=True, exist_ok=True)
    
    h5_path = output_root / 'dataset.hdf5'
    csv_file = output_root / 'preprocessing_info.csv'
    log_file = output_root / 'preprocessing.log'

    # Add file handler to logger
    fh = logging.FileHandler(log_file, mode='a', encoding='utf-8')
    fh.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(message)s'))
    logger.addHandler(fh)
    
    # 2. Find CSV files
    csv_files = list(input_root.glob("train/*.csv"))
    if not csv_files:
        logger.error(f"No CSV files found in {input_root}/train")
        sys.exit(1)
        
    # Read channel locations
    ch_locs = pd.read_csv(input_root / 'ChannelsLocation.csv')
    inria_ch_names = ch_locs['Labels'].tolist()
        
    csv_header = ['ID', 'Total_Orig_Chs', 'Final_EEG_Count', 'Final_EEG_Names', 'Dropped_Channels', 'Duration_s']
    
    # 3. Processing Loop
    with h5py.File(h5_path, 'w') as f, open(csv_file, 'w', newline='', encoding='utf-8') as f_csv:
        writer = csv.DictWriter(f_csv, fieldnames=csv_header)
        writer.writeheader()
        
        for csv_file in tqdm(csv_files, desc=f"Preprocessing {args.dataset}"):
            # Generate unique ID for HDF5 (Subject_Filename)
            file_stem = csv_file.stem
            # Typical Inria path: Data_S02_Sess05.csv -> S02
            parts = file_stem.split('_')
            subject_id = parts[1] if len(parts) > 1 else "S00"
            group_name = f"{subject_id}_{file_stem}"
            
            data, ch_names = process_file(csv_file, args, inria_ch_names)
            if data is not None:
                # 4. Filter Channels against standard_1020 (10-10 grid)
                std_names, dropped_names = split_chs(ch_names)
                
                if len(std_names) == 0:
                    logger.warning(f"No standard 10-10 channels found in {csv_file.name}, skipping.")
                    continue
                
                # Extract data for standard channels only
                std_idx = [ch_names.index(n) for n in std_names]
                std_data = data[std_idx]
                max_amp = np.max(np.abs(std_data))
                duration = std_data.shape[1] / args.rsfreq
                
                # 5. Store in HDF5 (Continuous signal)
                if group_name in f:
                    del f[group_name]
                
                grp = f.create_group(group_name)
                # Store as 'eeg' dataset
                dset = grp.create_dataset('eeg', data=std_data.astype(np.float32), 
                                          chunks=(std_data.shape[0], args.rsfreq),
                                          compression='gzip', compression_opts=4)
                
                # Attribute: List of channel names matching the data order
                dset.attrs['chOrder'] = [n.encode('utf-8') for n in std_names]
                
                # Metadata
                grp.attrs['lFreq'] = args.l_freq
                grp.attrs['hFreq'] = args.h_freq
                grp.attrs['rsFreq'] = args.rsfreq
                grp.attrs['notchFreq'] = args.notch_freq
                grp.attrs['duration_s'] = duration
                grp.attrs['max_amp'] = max_amp
                
                # 6. Log to CSV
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
