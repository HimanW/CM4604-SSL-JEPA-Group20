"""
Step 4 -- V-JEPA 2 video classification demo (Shaveen).

This is the official usage demo from the facebookresearch/vjepa2 repository
(notebooks/vjepa2_demo.py), which the report cites. It loads the pretrained V-JEPA 2
encoder, keeps it frozen, and classifies a video into the 174 Something-Something v2
(SSv2) action classes using Meta's pretrained attentive probe.

The functions below keep the official demo's names and logic:
    load_pretrained_vjepa_pt_weights, load_pretrained_vjepa_classifier_weights,
    build_pt_video_transform, get_video, forward_vjepa_video,
    get_vjepa_video_classification_results, run_sample_inference

Changes from the official file, and why (state these in the report):
  1. Model size: ViT-L at 256 px with 16 frames instead of ViT-g at 384 px with 64 frames.
     The official demo needs two ~1B-parameter models in GPU memory; a 6 GB laptop RTX 3060
     can't hold them. The ViT-L encoder (vitl.pt) and its SSv2 probe (ssv2-vitl-16x2x3.pt)
     are both official checkpoints listed in the repo README, and the settings below come
     from the repo's own config for that probe (configs/eval/vitl/ssv2.yaml): 256 px,
     16 frames, frame step 4, probe with 16 heads and 4 blocks, encoder with RoPE and
     uniform_power, weights from the "target_encoder" key.
  2. No HuggingFace comparison. The official demo also loads the same model from
     HuggingFace to check both give identical features; that doubles memory and adds
     nothing to the classification, so it is left out.
  3. Video reading with OpenCV instead of decord, and downloads with Python instead of
     wget, because neither decord nor wget is available on current Python for Windows.
  4. bfloat16 autocast on the GPU to fit in 6 GB.
  5. Single clip, single view (as in the official demo). The repo's benchmark numbers
     average 2 clips x 3 views, so single-clip predictions can be slightly less accurate.
  6. Frame sampling: the official demo takes frames 0-126, every 2nd (64 frames). Here 16 frames,
     4 apart (the probe's training setting), are taken from the middle of the video. Clips shorter
     than 64 frames are sampled evenly over their whole length instead.
  7. The output also reports each class's probability over all 174 classes, alongside the
     official demo's share-of-top-5 percentage.

Usage (from the project folder, with the repo cloned to repos/vjepa2):
    python step4_vjepa2_demo.py                         # official sample video (bowling)
    python step4_vjepa2_demo.py --video clip.mp4        # your own clip
    python step4_vjepa2_demo.py --video clips           # every .mp4 in a folder

First run downloads vitl.pt (~4.8 GB) and the probe into ./checkpoints.
Outputs: runs/vjepa2_classification.json and runs/vjepa2_classification.md
"""
import argparse
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

IMAGENET_DEFAULT_MEAN = (0.485, 0.456, 0.406)
IMAGENET_DEFAULT_STD = (0.229, 0.224, 0.225)

BASE = "https://dl.fbaipublicfiles.com/vjepa2"
ENCODER_URL = f"{BASE}/vitl.pt"
PROBE_URL = f"{BASE}/evals/ssv2-vitl-16x2x3.pt"
SAMPLE_VIDEO_URL = ("https://huggingface.co/datasets/nateraw/kinetics-mini/resolve/main/val/bowling/"
                    "-WH-lxmGJVY_000005_000015.mp4")
SSV2_CLASSES_URL = ("https://huggingface.co/datasets/huggingface/label-files/resolve/"
                    "d79675f2d50a7b1ecf98923d42c30526a51818e2/something-something-v2-id2label.json")

# From configs/eval/vitl/ssv2.yaml in the repo
IMG_SIZE, FRAMES, FRAME_STEP = 256, 16, 4
ENCODER_KWARGS = dict(patch_size=16, tubelet_size=2, uniform_power=True, use_rope=True)
PROBE_HEADS, PROBE_DEPTH, NUM_CLASSES = 16, 4, 174


def download(url, path):
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {url} -> {path}")
        urllib.request.urlretrieve(url, path)
    return path


def load_pretrained_vjepa_pt_weights(model, pretrained_weights):
    # Load weights of the V-JEPA 2 encoder (official demo logic; the ViT-L probe was trained
    # on the "target_encoder" weights, per configs/eval/vitl/ssv2.yaml)
    ckpt = torch.load(pretrained_weights, weights_only=True, map_location="cpu")
    key = "target_encoder" if "target_encoder" in ckpt else "encoder"
    pretrained_dict = ckpt[key]
    pretrained_dict = {k.replace("module.", ""): v for k, v in pretrained_dict.items()}
    pretrained_dict = {k.replace("backbone.", ""): v for k, v in pretrained_dict.items()}
    msg = model.load_state_dict(pretrained_dict, strict=False)
    print(f"Pretrained encoder weights ({key}) loaded from {pretrained_weights} with msg: {msg}")


def load_pretrained_vjepa_classifier_weights(model, pretrained_weights):
    # Load weights of the V-JEPA 2 attentive probe (official demo logic)
    pretrained_dict = torch.load(pretrained_weights, weights_only=True, map_location="cpu")["classifiers"][0]
    pretrained_dict = {k.replace("module.", ""): v for k, v in pretrained_dict.items()}
    msg = model.load_state_dict(pretrained_dict, strict=False)
    print(f"Pretrained probe weights loaded from {pretrained_weights} with msg: {msg}")


def build_pt_video_transform(img_size):
    # Unchanged from the official demo: eval transform, no random cropping or flip
    import src.datasets.utils.video.transforms as video_transforms
    import src.datasets.utils.video.volume_transforms as volume_transforms

    short_side_size = int(256.0 / 224 * img_size)
    return video_transforms.Compose([
        video_transforms.Resize(short_side_size, interpolation="bilinear"),
        video_transforms.CenterCrop(size=(img_size, img_size)),
        volume_transforms.ClipToTensor(),
        video_transforms.Normalize(mean=IMAGENET_DEFAULT_MEAN, std=IMAGENET_DEFAULT_STD),
    ])


def get_video(path, frames=FRAMES, frame_step=FRAME_STEP):
    """Read `frames` frames, `frame_step` apart, from the middle of the video (T x H x W x C, uint8).
    The official demo uses decord; OpenCV gives the same frames on Windows."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    raw = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        raw.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    if not raw:
        sys.exit(f"Could not read any frames from {path}")
    span = frames * frame_step
    if len(raw) >= span:
        start = (len(raw) - span) // 2
        idx = np.arange(start, start + span, frame_step)
    else:  # short clip: spread the frames evenly over the whole video
        idx = np.linspace(0, len(raw) - 1, frames).astype(int)
    return np.stack([raw[i] for i in idx])


def forward_vjepa_video(model_pt, pt_transform, video_path, device):
    # Run inference with the frozen V-JEPA 2 encoder (official demo logic, PyTorch model only)
    with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        video = get_video(video_path)                                   # T x H x W x C
        video = torch.from_numpy(video).permute(0, 3, 1, 2)             # T x C x H x W
        x_pt = pt_transform(video).to(device).unsqueeze(0)
        out_patch_features_pt = model_pt(x_pt)                          # patch-wise features, last layer
    return out_patch_features_pt


def get_vjepa_video_classification_results(classifier, out_patch_features_pt, classes, device):
    # Official demo logic; returns the top 5 instead of only printing them
    with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        out_classifier = classifier(out_patch_features_pt).float()
    print(f"Classifier output shape: {tuple(out_classifier.shape)}")
    top5 = out_classifier.topk(5)
    top5_probs = F.softmax(top5.values[0], dim=0) * 100.0   # as in the official demo: share within the top 5
    full_probs = F.softmax(out_classifier[0], dim=0) * 100.0  # probability over all 174 classes
    results = []
    print("Top 5 predicted class names:")
    for idx, p5 in zip(top5.indices[0], top5_probs):
        name = classes[str(idx.item())]
        results.append({"class": name, "share_of_top5_pct": round(p5.item(), 1),
                        "probability_pct": round(full_probs[idx].item(), 1)})
        print(f"  {name}  ({p5.item():.1f}% of top 5, {full_probs[idx].item():.1f}% overall)")
    return results


def run_sample_inference():
    p = argparse.ArgumentParser()
    p.add_argument("--video", default=None, help="a video file or a folder of .mp4 files (default: official sample)")
    p.add_argument("--repo", default="repos/vjepa2")
    p.add_argument("--ckpt-dir", default="checkpoints")
    p.add_argument("--out-dir", default="runs")
    p.add_argument("--no-pretrained", action="store_true", help="random weights: code check only, no downloads")
    a = p.parse_args()

    repo = Path(a.repo).resolve()
    if not (repo / "hubconf.py").exists():
        sys.exit(f"V-JEPA 2 repo not found at {repo}. Run: git clone https://github.com/facebookresearch/vjepa2 {a.repo}")
    sys.path.insert(0, str(repo))
    from src.models.attentive_pooler import AttentiveClassifier
    from src.models.vision_transformer import vit_large

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    # Videos to classify
    if a.video is None:
        videos = [download(SAMPLE_VIDEO_URL, "sample_video.mp4")]
    elif Path(a.video).is_dir():
        videos = sorted(Path(a.video).glob("*.mp4"))
    else:
        videos = [Path(a.video)]
    if not videos:
        sys.exit(f"No .mp4 files found at {a.video}")

    # Initialise the PyTorch encoder and load pretrained weights
    model_pt = vit_large(img_size=(IMG_SIZE, IMG_SIZE), num_frames=FRAMES, **ENCODER_KWARGS)
    classifier = AttentiveClassifier(embed_dim=model_pt.embed_dim, num_heads=PROBE_HEADS,
                                     depth=PROBE_DEPTH, num_classes=NUM_CLASSES)
    if a.no_pretrained:
        print("Random weights: predictions are meaningless (code check only).")
        classes = {str(i): f"class_{i}" for i in range(NUM_CLASSES)}
    else:
        load_pretrained_vjepa_pt_weights(model_pt, download(ENCODER_URL, Path(a.ckpt_dir) / "vitl.pt"))
        load_pretrained_vjepa_classifier_weights(classifier, download(PROBE_URL, Path(a.ckpt_dir) / "ssv2-vitl-16x2x3.pt"))
        classes = json.loads(download(SSV2_CLASSES_URL, Path(a.ckpt_dir) / "ssv2_classes.json").read_text())
    model_pt.to(device).eval()
    classifier.to(device).eval()

    pt_video_transform = build_pt_video_transform(img_size=IMG_SIZE)

    all_results = []
    for v in videos:
        print(f"\n=== {v} ===")
        feats = forward_vjepa_video(model_pt, pt_video_transform, v, device)
        print(f"Encoder output shape: {tuple(feats.shape)}  (tokens = 8 time steps x 16 x 16 patches)")
        top5 = get_vjepa_video_classification_results(classifier, feats, classes, device)
        all_results.append({"video": str(v), "pretrained": not a.no_pretrained, "top5": top5})

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "vjepa2_classification.json").write_text(json.dumps(all_results, indent=2))
    lines = ["| Video | Top-1 prediction (SSv2) | Prob. (%) | 2nd | 3rd |", "|---|---|---|---|---|"]
    for r in all_results:
        t = r["top5"]
        lines.append(f"| {Path(r['video']).name} | {t[0]['class']} | {t[0]['probability_pct']} | "
                     f"{t[1]['class']} | {t[2]['class']} |")
    (out / "vjepa2_classification.md").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))
    print(f"\nSaved {out / 'vjepa2_classification.json'} and {out / 'vjepa2_classification.md'}")


if __name__ == "__main__":
    run_sample_inference()
