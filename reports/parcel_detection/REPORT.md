# Parcel detector training — Dataset preparation and executable Colab workflow

**Status on 10 December 2026:** dataset acquisition, audit/conversion, self-contained notebook and CPU inference/evaluation tooling are complete. **GPU training has not been executed here.** The user-authorized Colab fallback is delivered; trained weights, ONNX artifacts, neural accuracy/latency results, training plots and annotated neural detection videos remain pending notebook execution. They are not represented by fabricated numbers or placeholder models.

## Dataset acquisition and preparation

Downloaded Package-Seg from the [official documented GitHub asset](https://github.com/ultralytics/assets/releases/download/v0.0.0/package-seg.zip), whose URL is checked against the [official configuration](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/package-seg.yaml). Source: [dataset documentation](https://docs.ultralytics.com/datasets/segment/package-seg/).

- Acquired bytes: **108,838,220** (108.84 MB decimal).
- Archive SHA256: `aa8364832974349fed7d3115adc54a220003bae07e62ffde87b2a80cd5e04fbd`.
- ZIP CRC verification passed. The local hash pins this release; independent publisher signature/digest verification is not claimed.
- Included `LICENSE.txt` confirms **CC BY 4.0**, credits **factorypackage (2024)** and describes Ultralytics' revised masks/recording grouping. Original notice is preserved in [upstream notices](dataset/upstream_notices/0_LICENSE.txt); see [attribution and changes](DATASET_ATTRIBUTION.md).

Converted **11,836 individual polygon instances** to normalized YOLO detection boxes, all **class 0: `parcel`**. Images were copied without re-encoding and the original split membership was retained. No random frame split, instance merging, model-driven label generation or local training data was introduced.

| Split | Images | Parcel boxes | Explicit empty-label images |
|---|---:|---:|---:|
| Train | 1,638 | 6,220 | 63 |
| Validation | 267 | 3,227 | 0 |
| Test | 292 | 2,389 | 0 |
| Total | 2,197 | 11,836 | 63 |

All source images are 640×640. Automated checks found **zero corrupt images, missing/orphan annotations, invalid polygon/class/coordinate records, exact cross-split encoded/decoded image duplicates, cross-split augmentation-parent collisions, or cross-split pHash candidates at Hamming distance ≤4**. This is not proof of every possible near duplicate or scene leak. The prepared split counts match the fetched official configuration. [Full audit](dataset/audit.json), [manifest](dataset/manifest.json), [acquisition metadata](dataset/acquisition.json), and [train/validation annotation previews](dataset/annotation_previews.jpg).

Validation filenames support the Wugu recording group and test filenames support ZL recordings dated 2023-07-18. All training filenames remain unresolved by the simple recording parser. The archive notice and publisher claim recording-based grouping; full independent training-recording provenance cannot be reconstructed from the supplied names. Preserve that limitation. Test images were decoded/hashed for automated integrity checks, but **not visually previewed or evaluated by a model** during this preparation. Some train examples already contain strong rotations/colour alterations; the additional training augmentations remain mild.

## Training environment and notebook

The current project environment has no PyTorch/Ultralytics/ONNX Runtime installation or configured CUDA runtime, `nvidia-smi` is unavailable, and no connected Colab GPU execution session is exposed. No local CPU training was substituted. The complete [Colab notebook](../../notebooks/train_parcel_detector.ipynb) embeds all workflow helpers, the unchanged stabilization source/configuration, original local draft annotations, review ledgers and classical predictions. **No repository clone, local GPU or VS Code is needed.**

The notebook is valid JSON and all code cells compile. This is static validation, **not an executed Colab/GPU integration test**. Dataset acquisition/conversion and synthetic CPU preprocessing/mapping/verification tests have actually run locally. Neural backend/export paths remain runtime-validated by the notebook.

Verification completed locally: **16 automated tests passed**, all **2,197 prepared images retain original bytes**, all **2,197 converted label files / 11,836 boxes** pass a second format/class/extent/count check, and no unexpected prepared files were found. The new same-label comparison code reproduces original TP/FP/FN/F1 for all eight classical methods. These checks validate preparation and shared evaluation logic; they are not neural accuracy measurements.

The notebook contains dependency installation, optional Drive mounting, official pinned acquisition/audit, previews/statistics, training, loss curves, validation and held-out evaluation, confusion/PR plots, model size/count, static ONNX export at three input sizes, CPU benchmarking, local video upload/evaluation, inline videos and saved reports/results ZIP. [Execution instructions](COLAB_INSTRUCTIONS.md).

## Exact initial training experiment

One **YOLOv8n**, pretrained `yolov8n.pt`, detection task, one `parcel` class, **640 px**, **50 epochs maximum**, **patience 10**, **batch 16**, **optimizer auto**, **seed 42**. CUDA memory errors alone trigger batch 8/4/2/1 retries from the original pretrained weights. Training records actual arguments, resolved optimizer, hardware/software, pretrained/final hashes, elapsed time, model parameters and checkpoint size.

Augmentations: small ±5° rotations, 5% translation, 20% scale, mild HSV changes, no additional mosaic/mixup/flips. No extra model family, architecture search or repeated resolution-training experiments. Inference resolutions vary later while training stays at 640. The old Dataset research planning defaults are preserved as historical proposals, not used to override the user's Parcel detector training settings. [Current training preset](../../config/yolo_training.json).

No local frame or annotation enters training. **There is no local fine-tuning function/cell.** If external training is insufficient, report failure cases and recommend a separately approved, verified local adaptation strategy.

## Evaluation, optimization and leakage controls

1. Validation determines confidence operating points and compares 640/512/416 inputs with PyTorch CPU FP32 and ONNX Runtime CPU FP32. Both share the same explicit square letterbox/NMS, one thread, warm-up, and three timing repeats on 50 evenly sampled validation images.
2. Separate static ONNX graphs are exported for each input size; graph checking, output shapes, class metadata, box/confidence agreement and validation quality are checked. A failed parity candidate is excluded from selection. No assumption that ONNX or smaller input is faster/equally accurate is made.
3. Select the fastest candidate within 0.02 absolute validation F1 and mAP50–95 of the 640 PyTorch reference. If the local video is supplied, use its sequential pipeline timing sample for the cost choice; **local labels and test accuracy do not drive selection**. Tolerances are declared screening choices, not measured outcomes.
4. Freeze backend, resolution, confidence and NMS before held-out test inference. Report test P/R/F1 at the validation-selected fixed confidence and IoU 0.50, plus standard confidence-ranked mAP50/mAP50–95 and PR plots. Do not mistake the validator's internally selected test-confidence P/R for the fixed operating point. A selection hash prevents silent post-test reselection.
5. For the local video, import the preserved background-only camera estimator. Compare raw-image inference with reference-coordinate compensation against resized/cropped image stabilization. Save native-resolution detection-only videos, frames, confidence/boxes, fit availability and separate detection/pipeline/decode/export timings. Re-decode videos to verify frame count.
6. Existing local annotation drafts remain provisional until reviewer-signed, complete decisions are provided. Touching/occlusion metrics require human attributes and report denominators; unknown tags do not become invented scores. Scores from this previously inspected recording are a **legacy exposed benchmark**, not a new unseen test.
7. Re-score cached classical predictions against the same human-corrected label version and IoU/ignore policy. Original Classical detection reports/results remain untouched. Old Windows timing and Colab CPU timing cannot support a same-device speed-up claim. Actual target-edge performance remains unknown.

Important baseline clarification: F1 **0.230** belongs to temporal proposals (30.19 compute FPS on the original host); approximately **9.88 compute FPS** belongs to watershed fusion (F1 **0.069**). They are different configurations. Accuracy and speed are compared per configuration, not combined into a fictional baseline point.

## Delivered versus pending

| Deliverable | Current state |
|---|---|
| Official dataset, integrity/licence audit and detection conversion | Executed locally; original and prepared copies available under ignored `data/` directories |
| Dataset configuration and preparation scripts | Delivered; generated `data/parcel_dataset/package_detection/data.yaml` uses an absolute path |
| Self-contained Colab training/evaluation notebook | Delivered and code-compiled; GPU execution pending |
| Human annotation previews/review ledgers | Preserved from Dataset research; still unverified |
| Trained `best.pt`, actual parameter count/file size | Pending GPU training; no dummy artifact |
| ONNX graphs and backend parity/benchmark results | Notebook implementation delivered; actual artifacts pending trained weights |
| Training/loss/PR/confusion plots and neural metrics | Pending execution; only dataset previews/statistics exist now |
| Raw/stabilized neural detection-only videos | Pending trained weights and the original video upload in Colab |
| Local fine-tuning | Not initiated; requires separate approval |
| Tracking/counting/speed estimation | Not implemented |

## Reproduction

For GPU execution, follow [Colab instructions](COLAB_INSTRUCTIONS.md) and run the notebook. Results display inline and persist to the selected Drive/output directory. Return its result ZIP for review and optional same-host CPU evaluation. No further approval is requested for the already-authorized external training run; user execution is needed because the current chat cannot run its GPU session.

For local preparation only, from the repository root with the existing lightweight environment:

```powershell
.\.venv\Scripts\python.exe -m parcel_detector.acquire
.\.venv\Scripts\python.exe -m parcel_detector.dataset
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Use a fresh destination when accepting another dataset release; the notebook pins the recorded archive hash. The relative layout file `config/parcel_dataset.yaml` is documentary; training uses the generated absolute-path YAML to avoid Ultralytics' global `datasets_dir` setting. Preparation fails on missing/corrupt/invalid data or detected exact/group leakage rather than silently repairing labels or moving test images into training.

## Multi-object tracking recommendation

**Do not mark the neural detector ready for Multi-object tracking yet.** No trained detector has been evaluated here. Run the external training/evaluation notebook, independently verify local annotations, inspect close/occluded/mixed parcels and confirm practical end-to-end throughput. The notebook generates a conditional readiness report from actual saved artifacts. If external transfer is inadequate, it reports the failures and calls for a targeted local fine-tuning proposal, not automatic training on the exposed clip.

Video inspection, Classical detection and Dataset research source/results are preserved. New work is isolated under `parcel_detector/`, `notebooks/`, `reports/parcel_detection/`, new configuration/tests and updated reproduction/ignore instructions.
