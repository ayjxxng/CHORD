# CHORD: A State-Space EEG Foundation Model with Low-Rank Cross-Channel Coupling (AAAI'27 Oral)

![AAAI 2027](https://img.shields.io/badge/AAAI-2027-1F6FEB)
[![arXiv](https://img.shields.io/badge/arXiv-2612.26484-B31B1B?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.26484)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-CHORD-FFD21E)](https://huggingface.co/ayjeong/CHORD)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official PyTorch implementation of **CHORD**, an EEG foundation model that couples latent-channel states through a low-rank shared core inside a selective state-space model.

> Ah-Yeong Jeong and Heung-Il Suk, “CHORD: A State-Space EEG Foundation Model with Low-Rank Cross-Channel Coupling,” *Proceedings of the 41st AAAI Conference on Artificial Intelligence (AAAI-27)*, Montréal, Canada, February 16–23, 2027.

## Installation

Requires Python 3.10 and PyTorch 2.4–2.6 (install the build that matches your CUDA version).

```bash
pip install -r requirements.txt
```

## Repository Structure

```
chord/
├── conf/            # configuration
├── dataset/         # data loading
├── model/           # CHORD encoder
├── training/        # pretraining objective and training utilities
├── pretrain.py      # pretraining
└── train.py         # fine-tuning and linear probing
preprocessing/
├── downstream/      # downstream dataset preparation
└── pretrain/        # pretraining corpus preparation
vendor/pararnn/      # parallel solver for the recurrence (adapted from ParaRNN)
main.py              # entry point
```

## Pretrained Models

Pretrained encoders are available on [Hugging Face](https://huggingface.co/ayjeong/CHORD).

| Version | Base | Large |
|---|---|---|
| CHORD (AAAI 2027) | `v1/chord_base.safetensors` | `v1/chord_large.safetensors` |
| CHORD-v2 | `v2/chord_base.safetensors` | `v2/chord_large.safetensors` |

```bash
pip install huggingface_hub
hf download ayjeong/CHORD v1/chord_base.safetensors --local-dir checkpoints   # CHORD (AAAI 2027)
hf download ayjeong/CHORD v2/chord_base.safetensors --local-dir checkpoints   # CHORD-v2
```

### CHORD-v2

CHORD-v2 refines the pretraining objective of CHORD (`--recipe v2`) and keeps its encoder, pretraining corpora and optimization.

| | CHORD | CHORD-v2 |
|---|---|---|
| Masking | random (channel, patch) positions, ratio 0.5 | 4 blocks of neighbouring electrodes × contiguous time spans, about 65% of positions |
| Target normalization | per-token standardization | per-electrode running mean removed, then per-token standardization |
| Target | last teacher block | average of all teacher blocks |
| Channel decoder (pretraining only) | 1 layer | 4 layers |

## Data Preparation

```bash
export CHORD_RAW_ROOT=/path/to/raw     # downloaded corpora, one folder per dataset key
export CHORD_DATA_ROOT=/path/to/data   # model-ready data

python preprocessing/pretrain/tueg.py     # -> CHORD_DATA_ROOT/TUEG/dataset.hdf5
python preprocessing/downstream/tuev.py   # -> CHORD_DATA_ROOT/TUEV/{train,val,test}/*.pkl
```

Each script describes its protocol in its docstring and lists its options with `--help`. `tueg.py` excludes the participants of TUAB, TUEV and TUSL, so it also reads those corpora from `CHORD_RAW_ROOT`. A downstream sample is a pickle holding `X` (channels × samples, 200 Hz) and its target `y`; a pretraining corpus is an HDF5 file with one group per recording (or trial), holding an `eeg` dataset and a `chOrder` attribute.

## Pretraining

```bash
python main.py --pretrain --size base                        # CHORD
python main.py --pretrain --size base --recipe v2            # CHORD-v2
torchrun --nproc_per_node 4 main.py --pretrain --size large  # multi-GPU
```

Each run writes its checkpoints to a new folder under `CHORD_OUTPUT_ROOT` (default `outputs/`); passing an existing run folder as `--output_dir` resumes that run.

## Fine-tuning and Linear Probing

```bash
python main.py --dataset TUEV --size base --pretrained_ckpt checkpoints/v1/chord_base.safetensors                    # fine-tuning
python main.py --dataset TUEV --size base --pretrained_ckpt checkpoints/v1/chord_base.safetensors --tuning_mode lp   # linear probing
```

`--size` must match the checkpoint. Without `--pretrained_ckpt` the model is trained from scratch. `python main.py --help` lists all options.

## Citation

```bibtex
@inproceedings{jeong2027chord,
  title     = {{CHORD}: A State-Space {EEG} Foundation Model with Low-Rank Cross-Channel Coupling},
  author    = {Jeong, Ah-Yeong and Suk, Heung-Il},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

This project is released under the MIT License (see [LICENSE](LICENSE)). Code adapted from other projects keeps its original license (see [`THIRD_PARTY_LICENSES/`](THIRD_PARTY_LICENSES) and [`vendor/pararnn/LICENSE`](vendor/pararnn/LICENSE)).

## Acknowledgments

Parts of this code build on [ParaRNN](https://github.com/apple/ml-pararnn), [LUNA](https://github.com/pulp-bio/BioFoundation), [BIOT](https://github.com/ycq091044/BIOT), [LaBraM](https://github.com/935963004/LaBraM) and [AdaBrain-Bench](https://github.com/Jamine-W/AdaBrain-Bench). We thank the authors for releasing their code.
