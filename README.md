# From Contrastive Learning to Joint-Embedding Predictive Architectures

### Trends in Self-Supervised Learning | CM4604 Research Trends | Group 20

An academic literature review and experimental comparison of **SimCLR (2020)** and an **EB-JEPA image implementation (2026)** on CIFAR-10, together with a **SIGReg ablation** and a small **pretrained V-JEPA 2 video-classification demonstration**.

> **Project scope:** This is a coursework reproduction and research synthesis, not a new self-supervised-learning algorithm or a complete robot-planning world model.

## Project overview

Self-supervised learning (SSL) learns useful data representations without requiring class labels during pretraining. This project explores the transition from contrastive learning, which separates negative examples, to negative-free regularised representation learning in the JEPA family.

We investigated three research questions:

1. How did self-supervised representation learning develop from contrastive methods towards JEPA?
2. How do SimCLR and the selected EB-JEPA image implementation compare under a shared CIFAR-10 evaluation protocol?
3. What happens when the SIGReg regulariser is removed from the EB-JEPA experiment?

We also explored how pretrained JEPA representations can be applied to video action classification.

## Main experiments

| Experiment | Method | Role |
| --- | --- | --- |
| Historic baseline | SimCLR | Contrastive learning with positive and negative pairs |
| Recent method | EB-JEPA image example | Negative-free view matching with SIGReg |
| Ablation | EB-JEPA with SIGReg disabled | Study representation collapse |
| Video demonstration | Pretrained V-JEPA 2 + SSv2 probe | Classify short videos; inference only |

### Shared image evaluation

- **Dataset:** CIFAR-10 — 50,000 training images, 10,000 test images, 10 classes.
- **Backbone:** ResNet-18; 512-dimensional encoder representations.
- **Training:** 20 SSL epochs, batch size 256, seeds `0`, `1`, `2`.
- **Evaluation:** Freeze each encoder, extract its features, train a standardised linear probe with labelled training images, and report test-set top-1 accuracy.
- **Important distinction:** The labels are used for linear-probe evaluation, **not** for the SSL pretraining objectives.

### Experimental results

| Method | Mean test accuracy ± SD (3 seeds) |
| --- | ---: |
| SimCLR | **73.30 ± 0.18%** |
| EB-JEPA, SIGReg ON (`λ = 10`) | **73.44 ± 0.70%** |
| EB-JEPA, SIGReg OFF (`λ = 0`) | **38.66 ± 0.31%** |

The **0.14 percentage-point** difference between SimCLR and EB-JEPA is too small relative to seed variability to support a claim that either method is superior. Disabling SIGReg reduced accuracy by **34.78 percentage points** and produced strong projector-representation collapse.

The extra V-JEPA 2 demo used **eight short group-recorded clips** with a pretrained encoder and pretrained Something-Something v2 classifier. Five clips received the group's expected labels. This was **a qualitative demonstration, not a benchmark-accuracy estimate**.

## Code and repository contents

The submitted code package uses a `Code files/` directory. Contributors may organise the repository further, but should preserve the original notebooks and their outputs.

| File / directory | Purpose |
| --- | --- |
| `Code files/SimCLR_CIFAR10.ipynb` | SimCLR environment setup, pilot run, multi-seed training commands and saved outputs |
| `Code files/eb-jepa-cifar10.ipynb` | EB-JEPA configuration, generated training/evaluation scripts, SIGReg ablation and results |
| `Code files/common.py` | Shared CIFAR-10 loading, frozen-feature extraction, linear probing, embedding statistics, t-SNE and logging |
| `Code files/step4_vjepa2_demo.py` | Pretrained V-JEPA 2 video action-classification demonstration |
| `Code files/README.md` | Detailed setup notes for the V-JEPA 2 demonstration |
| `Code files/requirements.txt` | Dependencies for the V-JEPA 2 demonstration (not a complete environment specification for all experiments) |
| `Code files/vjepa2_classification.json` | Recorded V-JEPA 2 predictions |
| `Code files/vjepa2_classification.md` | Human-readable V-JEPA 2 predictions |
| `Code files/Results/` | Saved experiment summaries and figures, where included |

**Note on generated scripts:** The EB-JEPA notebook writes `run_jepa.py`, `shared_eval.py`, and `summarise.py` from notebook cells using `%%writefile`. They are not required to be separate source files in the original submitted package.

### Reproducing and inspecting the work

**SimCLR:** Open `Code files/SimCLR_CIFAR10.ipynb` in a suitable GPU-enabled Jupyter/Colab environment. It invokes `simclr_train.py` with 20 epochs, batch size 256, and seeds `0 1 2`. **The original submitted ZIP does not contain `simclr_train.py`;** it must be recovered from the implementation contributor before claiming end-to-end SimCLR retraining from this repository.

**EB-JEPA:** Open `Code files/eb-jepa-cifar10.ipynb` in a compatible GPU notebook environment. Its cells obtain the official [EB-JEPA repository](https://github.com/facebookresearch/eb_jepa), generate the experiment scripts, and run the `λ = 10` and `λ = 0` configurations for three seeds. The notebook pins the upstream library to a specific commit. A fresh run needs the dataset, packages, GPU time and upstream dependencies.

**Shared scoring:** The `common.py` module implements feature extraction and the frozen linear-probe evaluation. The **final shared scores** are the numbers reported above; provisional notebook scores may differ.

**V-JEPA 2:** Follow the existing `Code files/README.md` instructions. The script uses pretrained weights from the official [V-JEPA 2 repository](https://github.com/facebookresearch/vjepa2). It does **not** train a video model. The original recorded clips and large model checkpoints are not included in the submitted package.

> **Reproducibility note:** The coursework archive preserves executed notebooks and summary outputs, but excludes some training scripts/checkpoints and private videos. Do not treat it as a one-command, fully reproducible training release unless those missing resources are restored and tested.

## Research process

The literature review covered historical and recent SSL work and reported **34 included studies** following database screening and citation-based searching. The accompanying report documents the screening methodology, literature map, critical appraisal, experimental protocol, limitations and references.

## Team contributions

| Member | Main documented contribution |
| --- | --- |
| **Himan Withana** | Abstract, introduction, problem domain, future directions, conclusion, final editing and review of experimental discussion |
| **Chanmini Weerakoon** | Literature search, screening, historical review and appendices |
| **Shaveen Tissera** | JEPA literature, critical appraisal/literature mapping, and pretrained V-JEPA 2 video demo |
| **Harini Crusz** | SimCLR prototype and shared evaluation utilities |
| **Denuri Manage** | EB-JEPA prototype, SIGReg ablation and experimental analysis |

These roles follow the coursework's contributions table. **Git commits should show each person's real work and should not be manufactured to imply an earlier development history.**

## Limitations

- CIFAR-10 images are small; only three seeds and 20 pretraining epochs were evaluated.
- The selected EB-JEPA image example does not include a separate predictor, target masking, or robot planning.
- Training-time and GPU-memory measurements were made in different execution environments and are only approximately comparable.
- The eight-video V-JEPA 2 demonstration is too small for formal evaluation.
- Large training checkpoints, original video clips and the SimCLR training script were absent from the submitted archive.

## Attribution and responsible use

This coursework uses or adapts open-source research implementations; original authors and repositories retain their respective rights. Please consult the original projects for their licences and research publications before redistributing or modifying their code.

**Before making the repository public:** exclude personal videos, private data, tokens/API keys, machine-specific credentials, unnecessary large archives and model checkpoints. Upload report/presentation material only after the group agrees it may be published.

**Academic use:** CM4604 Research Trends — Group 20. The project code and experimental conclusions are intended for educational and research discussion.
