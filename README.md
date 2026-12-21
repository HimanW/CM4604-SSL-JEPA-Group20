# V-JEPA 2 video classification demo (Shaveen)

CM4604 Research Trends group coursework, "From Contrastive Learning to World Models: The Emergence of JEPA".
This is the code behind Section 8.5 and Table 5 of the report.

## What it does

The script runs a pretrained V-JEPA 2 ViT-L encoder, frozen, and passes its features to Meta's pretrained
attentive probe for Something-Something v2 (SSv2), which scores 174 action classes. No training is done.

The script adapts the official demo `notebooks/vjepa2_demo.py` from
https://github.com/facebookresearch/vjepa2 (commit `204698b45b3712590f06245fbfba32d3be539812`).
It keeps that file's function names and logic. The docstring at the top of `step4_vjepa2_demo.py` lists
every change and the reason for it. In short:

- **Smaller model:** ViT-L (256 px, 16 frames) instead of ViT-g (384 px, 64 frames), so it fits on a 6 GB laptop GPU.
- **bfloat16** on the GPU.
- **OpenCV instead of decord** for reading video, because decord is not available on Windows.

The settings come from the repo's config for this probe, `configs/eval/vitl/ssv2.yaml`.

## Files

| File | Contents |
|---|---|
| `step4_vjepa2_demo.py` | The demo script |
| `requirements.txt` | Python packages |
| `results/vjepa2_classification.json` | Top-5 predictions for each clip (share of top 5, and probability over all 174 classes) |
| `results/vjepa2_classification.md` | The same results as a table (the source of Table 5) |

The checkpoints (`vitl.pt`, about 4.8 GB, and `ssv2-vitl-16x2x3.pt`) are not included, because the
script downloads them from Meta's public server on its first run. The group's video clips are also
not included, because some of them show identifiable people.

## How to run

```
git clone https://github.com/facebookresearch/vjepa2 repos/vjepa2
git -C repos/vjepa2 checkout 204698b45b3712590f06245fbfba32d3be539812
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

python step4_vjepa2_demo.py                    # Meta's sample video (bowling)
python step4_vjepa2_demo.py --video clip.mp4   # one clip
python step4_vjepa2_demo.py --video clips      # every .mp4 in a folder
python step4_vjepa2_demo.py --no-pretrained    # code check only: random weights, no downloads
```

Do not `pip install` the vjepa2 repo. The script adds `repos/vjepa2` to the Python path itself
(change this with `--repo`). The first run downloads the checkpoints into `./checkpoints` (change with `--ckpt-dir`).
Results are written to `./runs` (change with `--out-dir`).

## Environment used for the reported results

- **OS:** Windows 11
- **GPU:** NVIDIA RTX 3060 Laptop GPU (6 GB)
- **Software:** Python 3.11.9, PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128, OpenCV 5.1.0
- **Input:** each of the 8 clips (3.0 to 4.9 s, 91 to 147 frames) was classified from one window of 16 frames, taken 4 frames apart from the middle of the clip.

## Caveat

This is a qualitative demonstration. Each clip is classified from a single 16-frame window,
whereas the published 77.3% SSv2 accuracy averages 2 clips x 3 views per video. Eight unlabelled
clips do not measure accuracy.
