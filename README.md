# Dual-NTP vs standard NTP on real music stems

A small re-implementation of YuE's track-decoupled next-token prediction (Section 3.2.1)
and of the comparison in Figure 11 of the paper.

- **NTP**: one token per frame, from the mixed song: `m1 m2 m3 ...`
- **Dual-NTP**: two tokens per frame, vocal then accompaniment: `v1 a1 v2 a2 ...`

Tokens are EnCodec 24 kHz codebook-0 tokens (75 per second, vocabulary of 1024),
the equivalent of YuE's Stage-1 tokens. Both versions use the same tiny GPT
(about 1M parameters) and see the same audio duration per training example.

## Files

| File | Role |
|---|---|
| `analysis.ipynb` | the whole experiment: data, model, training, and all figures |
| `tokens.pt` | the tokenized dataset (MUSDB18, 7-second clips) |
| `results/` | saved training runs, so the notebook can redraw the figures without retraining |
| `prepare_tokens.py` | rebuilds `tokens.pt` from scratch (only needed once) |

## Quick start

```bash
git clone https://github.com/KaterinaGalkina/YuE_analysis.git
cd YuE_analysis
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook analysis.ipynb
```

Run all cells. With `RETRAIN = False` (default), saved runs in `results/` are loaded
and missing ones are trained (a few minutes per run on an Apple Silicon Mac).
Set `RETRAIN = True` to train everything again.

## Rebuilding the dataset (optional)

```bash
brew install ffmpeg          # needed to read MUSDB's .mp4 stem files
python prepare_tokens.py     # downloads MUSDB18 7-second clips and EnCodec, writes tokens.pt
```

## Data

Built from [MUSDB18](https://sigsep.github.io/datasets/musdb.html)
(Rafii et al., 2017), licensed for non-commercial research use.

## Notes

- The free MUSDB18 version has only ~7 seconds per song, so models start to overfit;
  the notebook compares runs at their best validation point.
- If PyTorch complains about an operation not supported on `mps`, start Jupyter with
  `PYTORCH_ENABLE_MPS_FALLBACK=1 jupyter notebook`.

## Version 2 (`analysis_v2.ipynb`)

A corrected and extended version of the experiment, on the same data:

- separate train / validation / test songs (104 / 20 / 20), numbers reported on test
- losses reported per token **and** per frame of audio
- stricter "sung" label (-30 dB) and the effect of the easy silent-vocal tokens
- two controls: NTP with the same number of tokens as Dual-NTP (4 s), and Dual-NTP with the reversed order (`a v a v ...`)
- generation from real prompts, with two audio metrics: FAD (EnCodec embeddings) and VAR (vocal-to-accompaniment ratio)
- listening samples in `results_v2/samples/`

Saved runs and checkpoints are in `results_v2/`, so the notebook redraws everything without retraining.
`report_figures/` contains the figures used in the report.
