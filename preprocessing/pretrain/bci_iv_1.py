"""Pack BCI Competition IV Dataset 1 for pretraining.

All pretraining corpora share one recipe: referential (unipolar) montage, resampling
to 200 Hz, band-pass and notch filtering, and one ``dataset.hdf5`` per corpus read by
the pretraining dataloader.

References
    Blankertz et al. (2007). The non-invasive Berlin Brain-Computer Interface: Fast
        acquisition of effective performance in untrained subjects.
        NeuroImage 37(2):539-550.
"""
import argparse
import logging
import h5py
import numpy as np
import mne
import scipy.io
from pathlib import Path
from tqdm import tqdm
from rich.logging import RichHandler
from rich.console import Console
import csv
import sys

# Add project root for config import
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # preprocessing/ on the import path
from conf.config import OUT_ROOT, cfg, standard_1020

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(message)s',
    datefmt="[%X]",
    handlers=[RichHandler(rich_tracebacks=True, console=Console(width=120))]
)
logger = logging.getLogger("BCICIV_1-Preproc")

def split_chs(ch_names):
    """
    Split into standard (10-10 position) and dropped channels.
    """
    std_names = []
    dropped_names = []
    
    # Standard 10-10 positions
    std_set = set([s.upper() for s in standard_1020])
    
    for ch in ch_names:
        clean = ch.upper().strip()
        # BCICIV_1 names are usually simple like 'F3', 'FC3', etc.
        if clean in std_set:
            std_names.append(ch)
        else:
            dropped_names.append(ch)
            
    return std_names, dropped_names

def load_bcic_mat(file_path):
    """
    Loads BCICIV_1 .mat file and returns data and info.
    """
    try:
        raw_mat = scipy.io.loadmat(file_path)
        
        # cnt: continuous signal [samples x channels]
        data = raw_mat['cnt'].T  # Convert to [channels x samples]
        
        # sample rate
        sfreq = float(raw_mat['nfo']['fs'][0][0][0][0])
        
        # channel names
        ch_names = [s[0] for s in raw_mat['nfo']['clab'][0][0][0]]
        
        # Create MNE info
        info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types='eeg')
        raw = mne.io.RawArray(data, info, verbose=False)
        
        return raw
    except Exception as e:
        logger.error(f"Error loading {file_path}: {e}")
        return None

def get_args():
    parser = argparse.ArgumentParser(description='BCICIV_1 EEG Preprocessing for Foundation Model')
    parser.add_argument('--dataset', default='BCICIV_1', type=str)
    parser.add_argument('--output_dir', default=str(OUT_ROOT), type=str)
    parser.add_argument('--rsfreq', type=int, default=200, help='Resampling frequency')
    parser.add_argument('--l_freq', type=float, default=0.1, help='Low cut freq (HPF)')
    parser.add_argument('--h_freq', type=float, default=75.0, help='High cut freq (LPF)')
    parser.add_argument('--notch_freq', type=float, default=50.0, help='Notch filter freq (50Hz for BCICIV)')
    parser.add_argument('--crop_size', type=int, default=10, help='Seconds to crop from tail only')
    parser.add_argument('--n_jobs', type=int, default=4, help='Number of CPU cores for MNE parallelism')
    return parser.parse_args()

def main():
    args = get_args()
    
    if args.dataset not in cfg:
        logger.error(f"Dataset {args.dataset} not found in config.py")
        sys.exit(1)
        
    input_dir = cfg[args.dataset].get('raw_path')
    input_root = Path(input_dir)
    output_root = Path(args.output_dir) / args.dataset
    output_root.mkdir(parents=True, exist_ok=True)
    
    h5_path = output_root / 'dataset.hdf5'
    csv_file = output_root / 'preprocessing_info.csv'
    log_file = output_root / 'preprocessing.log'

    fh = logging.FileHandler(log_file, mode='a', encoding='utf-8')
    fh.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(message)s'))
    logger.addHandler(fh)
    
    # Find all .mat files
    mat_files = list(input_root.glob("**/*.mat"))
    if not mat_files:
        logger.error(f"No .mat files found in {input_root}")
        sys.exit(1)
        
    csv_header = ['ID', 'Split', 'Total_Orig_Chs', 'Final_EEG_Count', 'Final_EEG_Names', 'Dropped_Channels', 'Duration_s']

    with h5py.File(h5_path, 'w') as f, open(csv_file, 'w', newline='', encoding='utf-8') as f_csv:
        writer = csv.DictWriter(f_csv, fieldnames=csv_header)
        writer.writeheader()
        
        for mat_file in tqdm(mat_files, desc=f"Preprocessing {args.dataset}"):
            # Determine Split (train/calib vs eval)
            split = "train" if "train" in str(mat_file).lower() or "calib" in str(mat_file).lower() else "eval"
            
            # Extract Subject/Session ID
            # Filename example: BCICIV_calib_ds1a_1000Hz.mat -> ds1a
            file_stem = mat_file.stem
            parts = file_stem.split('_')
            subject_id = next((p for p in parts if p.startswith('ds')), file_stem)
            group_name = f"{subject_id}_{file_stem}"
            
            raw = load_bcic_mat(mat_file)
            if raw is not None:
                # Resample and filter
                if raw.info['sfreq'] != args.rsfreq:
                    raw.resample(args.rsfreq, n_jobs=args.n_jobs)
                raw.filter(l_freq=args.l_freq, h_freq=args.h_freq, n_jobs=args.n_jobs, verbose=False)
                raw.notch_filter(args.notch_freq, n_jobs=args.n_jobs, verbose=False)
                
                # Crop (tail only)
                total_dur = raw.times[-1]
                if total_dur <= args.crop_size:
                    logger.warning(f"File {mat_file.name} too short ({total_dur:.1f}s), skipping.")
                    continue
                raw.crop(tmin=0, tmax=total_dur - args.crop_size)
                
                ch_names = raw.info['ch_names']
                data = raw.get_data()
                
                # Filter Channels
                std_names, dropped_names = split_chs(ch_names)
                if len(std_names) == 0:
                    logger.warning(f"No standard 10-10 channels found in {mat_file.name}, skipping.")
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
                grp.attrs['lFreq'] = args.l_freq
                grp.attrs['hFreq'] = args.h_freq
                grp.attrs['rsFreq'] = args.rsfreq
                grp.attrs['notchFreq'] = args.notch_freq
                grp.attrs['duration_s'] = duration
                grp.attrs['max_amp'] = max_amp
                grp.attrs['split'] = split
                
                writer.writerow({
                    'ID': group_name,
                    'Split': split,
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
