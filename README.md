# Self-Supervised Vision Foundation Model — CNN vs Vision Transformer

Two backbones pre-trained **without labels**: a from-scratch ResNet-18 with **SimCLR** and a ViT-Tiny with **MAE**, then
fine-tuned under identical heads for classification, segmentation and detection, and compared against
scratch and supervised-ImageNet ResNet-18 baselines on accuracy, data efficiency and deployment speed.

> Status: trained and evaluated; numbers below are from `results/*.jsonl`.

## What is implemented (all original PyTorch modules)

| Area | Module |
|---|---|
| ResNet: basic + bottleneck blocks, BN, projection shortcuts, dilated output-stride 8/16 | `svf/models/resnet.py` |
| Depthwise-separable (MobileNet) + MBConv/SE with compound scaling (EfficientNet) | `svf/models/mobile.py` |
| ViT-Tiny / ViT-Small: patch embedding, sin-cos positions, pre-norm blocks, stochastic depth | `svf/models/vit.py` |
| SimCLR: two-view augmentation, projection head, NT-Xent | `svf/ssl/simclr.py` |
| MAE: random masking, visible-only encoder, light decoder, loss on masked patches only | `svf/ssl/mae.py` |
| DeepLabv3 (ASPP, atrous convs) and SegFormer-style MLP decoder (+ simple pyramid for ViT) | `svf/heads/segmentation.py` |
| FPN + RetinaNet (anchors, focal loss, box codec, NMS) | `svf/heads/retinanet.py` |
| DETR: Transformer enc-dec, object queries, Hungarian matching, CE + L1 + GIoU | `svf/heads/detr.py` |
| ByteTrack: Kalman filter, two-stage high/low-score association | `svf/track/bytetrack.py` |
| Metrics: top-1, Dice, mIoU, COCO mAP@0.5:0.95 + per-class AP | `svf/metrics.py` |
| ONNX FP32/FP16/INT8 (ORT static QDQ), TensorRT via trtexec, benchmarks | `svf/export.py` |
| Checkpoints mirrored to the Hugging Face Hub, auto-resume | `svf/hub.py` |
| Resumable experiment grid (skips finished runs, epoch-level resume) | `scripts/run_grid.py` |

## Protocol (sized for a single free Colab T4)

All experiments run at **96×96 px** so the whole grid fits one T4 (~25–30 GPU hours, spread over sessions).

* **Pre-training (no labels):** ImageNet-100 subset (300 img/class) + CIFAR-10 train images + MVTec AD images;
  labels and masks are never read. SimCLR → ResNet-18, MAE (mask 75 %) → ViT-Tiny (patch 4), 100 epochs each.
* **Baselines:** the same ResNet-18 trained from scratch, and torchvision's supervised ImageNet-1k ResNet-18
  (an upper reference: 1.28 M labelled images vs our ~85 k unlabelled ones).
* **Tasks, identical heads per backbone family:**
  CIFAR-10 classification (linear probe + full fine-tune) · MVTec AD defect segmentation (DeepLabv3 on CNNs,
  SegFormer decoder on ViT) · NEU-DET surface-defect detection (RetinaNet+FPN on every backbone, the ViT through a
  ViTDet-style simple feature pyramid; plus a DETR head on each CNN as a second detector).
* **Linear probe:** frozen backbone + BN + linear layer. **Full fine-tune:** backbone LR = head LR / 10, AdamW, cosine
  (DETR heads at the backbone LR: at 10x its Transformer collapses to predicting "no object" for every query).
* **Data efficiency:** CIFAR-10 at 1 / 10 / 100 % labels; MVTec segmentation at 10 / 25 / 100 %.
* **Ablation:** MAE mask ratio 50 / 75 / 90 % (30-epoch pre-training, CIFAR-10 linear probe).
* **Deployment:** PyTorch vs ONNX FP32 / FP16 / INT8 latency and size.

## Running

**On Colab (recommended):** open `notebooks/colab_train.ipynb`, choose a T4 GPU, and click **Run all**, every time.
Datasets are downloaded once and cached on Google Drive as tar files; checkpoints and results are written straight
to Drive (saved every epoch). After a disconnect, *Run all* again: finished runs are skipped and an interrupted one
resumes from its last epoch. The last cell writes the results into this README and pushes them.

**Locally:**
```bash
pip install -r requirements.txt
pytest -q tests                                   # CPU, ~20 s
python scripts/download_data.py mvtec             # HF mirror; official MVTec links are dead
python scripts/download_data.py imagenet100 --per-class 300
python scripts/download_data.py neu               # or the anonymous Kaggle URL used in the notebook
python scripts/run_grid.py --smoke                # every stage for a few steps
python scripts/run_grid.py                        # full resumable grid -> results/summary.md + plots
```

### Hugging Face checkpoints
`HF_TOKEN` and `HF_REPO` come from the environment or a local `.env` (gitignored, never commit it).
Optional backup on top of Drive (enabled when `HF_PUSH=1`; the notebook sets it if an `HF_TOKEN` secret exists). Pre-training pushes `checkpoints/<tag>/last.pt` every `--save-every` epochs and `backbone.pt` at the end;
fine-tunes push their best checkpoint. A restarted run pulls `last.pt` from the Hub and resumes, so
Colab disconnects only cost the epochs since the last push.

### Demo API
```bash
SVF_DET=checkpoints/finetune/<det>.pt SVF_SEG=checkpoints/finetune/<seg>.pt uvicorn app.main:app
```
`POST /predict/image`: boxes + defect mask (RLE). `POST /predict/video`: per-frame boxes with ByteTrack IDs.

## Key findings

1. **SimCLR buys most of what ImageNet labels buy, from ~15x less data and no labels.** With 1 % of CIFAR-10
   labels, the SimCLR ResNet-18 reaches 72.7 % top-1 against 41.8 % from scratch (+30.9 points) and 75.2 % for the
   supervised ImageNet-1k ResNet-18. Its frozen linear probe is within 0.8 points of the supervised one
   (83.0 % vs 83.8 %). The gap reopens with all labels (91.0 % vs 95.0 %), where 1.28 M labelled images still win.
2. **MAE features are weak when frozen and strong when fine-tuned.** The MAE ViT-Tiny probes at only 56.3 % on
   CIFAR-10, but gives the best MVTec defect segmentation at every label fraction (Dice 0.815 at 100 %, 0.687 at 25 %,
   0.335 at 10 %), ahead of the supervised CNN (0.780 / 0.640 / 0.289). On small-image classification with little data
   the ViT's missing convolutional prior shows: 49.3 % at 1 % labels.
3. **Detection barely separates the backbones; the head matters far more.** With RetinaNet+FPN, NEU-DET mAP spans only
   0.213–0.243 (supervised > SimCLR > scratch > MAE ViT). DETR on the same CNNs reaches 0.057–0.069 with the same
   ordering: 100 epochs on ~1.4 k training images is far short of the 500-epoch schedules DETR is known to need.
4. **Higher MAE masking helped at 30 epochs**: 50 / 75 / 90 % mask → 51.6 / 52.4 / 54.5 % probe accuracy.
5. **FP16 is the deployment win; INT8 is only a size win on a GPU.** ONNX FP16 runs ResNet-18 at 2.9x the PyTorch
   FP32 throughput (5,349 vs 1,812 img/s) and ViT-Tiny at 1.8x. INT8 shrinks the files 4x but is *slower* on the CUDA
   execution provider, which runs the QDQ graph without fused INT8 kernels; it pays off on CPU or TensorRT.

**Caveats.** One seed per run, so differences of 1–2 points (most detection gaps, the mask-ratio trend) are within
plausible run-to-run noise. Everything is at 96 px, which favours CNNs over a patch-4 ViT less than full resolution
would. Segmentation compares backbone + head (DeepLabv3 on CNNs, SegFormer-style decoder on the ViT), not backbones
alone. The supervised baseline saw 1.28 M labelled ImageNet images; the SSL models saw ~85 k unlabelled ones.

## Results
All runs at 96×96 px on Colab T4 GPUs unless noted. Generated by `scripts/plot_results.py`.

Trained elsewhere with identical settings: `det_full_vit_tiny_mae_vit_tiny_96_m75_f1.0` (GTX 1650 (local), after the detection fix).

### Headline (100 % labels)

| backbone · pre-training | task | linear probe | full fine-tune |
|---|---|---|---|
| resnet18 · SimCLR | CIFAR-10 top-1 | 0.830 | 0.910 |
| resnet18 · scratch | CIFAR-10 top-1 | – | 0.885 |
| sup_resnet18 · supervised | CIFAR-10 top-1 | 0.838 | 0.950 |
| vit_tiny · MAE | CIFAR-10 top-1 | 0.563 | 0.859 |
| resnet18 · SimCLR | MVTec defect Dice | 0.638 | 0.730 |
| resnet18 · scratch | MVTec defect Dice | – | 0.718 |
| sup_resnet18 · supervised | MVTec defect Dice | 0.618 | 0.780 |
| vit_tiny · MAE | MVTec defect Dice | 0.634 | 0.815 |
| resnet18 · SimCLR | NEU-DET mAP@[.5:.95] | – | 0.231 |
| resnet18 · scratch | NEU-DET mAP@[.5:.95] | – | 0.222 |
| sup_resnet18 · supervised | NEU-DET mAP@[.5:.95] | – | 0.243 |
| vit_tiny · MAE | NEU-DET mAP@[.5:.95] | – | 0.213 |
| resnet18 · SimCLR | NEU-DET mAP@[.5:.95] (DETR head) | – | 0.067 |
| resnet18 · scratch | NEU-DET mAP@[.5:.95] (DETR head) | – | 0.057 |
| sup_resnet18 · supervised | NEU-DET mAP@[.5:.95] (DETR head) | – | 0.069 |

### Data efficiency (full fine-tune)

**CIFAR-10 top-1**

| backbone · pre-training | 0.01 | 0.1 | 1 |
|---|---|---|---|
| resnet18 · SimCLR | 0.727 | 0.832 | 0.910 |
| resnet18 · scratch | 0.418 | 0.718 | 0.885 |
| sup_resnet18 · supervised | 0.752 | 0.892 | 0.950 |
| vit_tiny · MAE | 0.493 | 0.713 | 0.859 |

![](results/data_eff_cls.png)

**MVTec defect Dice**

| backbone · pre-training | 0.1 | 0.25 | 1 |
|---|---|---|---|
| resnet18 · SimCLR | 0.320 | 0.598 | 0.730 |
| resnet18 · scratch | 0.247 | 0.581 | 0.718 |
| sup_resnet18 · supervised | 0.289 | 0.640 | 0.780 |
| vit_tiny · MAE | 0.335 | 0.687 | 0.815 |

![](results/data_eff_seg.png)

### MAE mask-ratio ablation (30 epochs, CIFAR-10 linear probe)

| mask ratio | top-1 |
|---|---|
| 50 % | 0.516 |
| 75 % | 0.524 |
| 90 % | 0.545 |

![](results/mae_mask_ratio.png)

### Deployment (batch 8, 96 px)

| backbone | file | provider | latency_ms | throughput_img_s | size_mb |
|---|---|---|---|---|---|
| resnet18 | pytorch_fp32 | cuda | 4.41 | 1812.27 | 42.64 |
| resnet18 | resnet18.onnx | CUDAExecutionProvider | 3.14 | 2546.58 | 42.63 |
| resnet18 | resnet18_fp16.onnx | CUDAExecutionProvider | 1.50 | 5348.98 | 21.32 |
| resnet18 | resnet18_int8.onnx | CUDAExecutionProvider | 5.62 | 1423.05 | 10.77 |
| vit_tiny | pytorch_fp32 | cuda | 31.64 | 252.87 | 20.40 |
| vit_tiny | vit_tiny.onnx | CUDAExecutionProvider | 37.79 | 211.69 | 21.05 |
| vit_tiny | vit_tiny_fp16.onnx | CUDAExecutionProvider | 17.83 | 448.78 | 10.75 |
| vit_tiny | vit_tiny_int8.onnx | CUDAExecutionProvider | 91.87 | 87.08 | 6.37 |
| sup_resnet18 | pytorch_fp32 | cuda | 4.37 | 1829.78 | 42.64 |
| sup_resnet18 | sup_resnet18.onnx | CUDAExecutionProvider | 3.13 | 2558.59 | 42.63 |
| sup_resnet18 | sup_resnet18_fp16.onnx | CUDAExecutionProvider | 1.51 | 5292.65 | 21.32 |
| sup_resnet18 | sup_resnet18_int8.onnx | CUDAExecutionProvider | 5.11 | 1565.49 | 10.77 |
