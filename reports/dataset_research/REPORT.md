# Dataset research — Dataset, annotation and training feasibility review

**10 December 2026 — research/preparation only; awaiting approval for acquisition and training.**

## Recommendation

Use **YOLOv8n detection**, initialized from pretrained `yolov8n.pt`, with exactly one class **`0: parcel`**. Propose **Package-Seg** as the first external dataset to audit: real logistics imagery, 2,197 images, about 109 MB compressed, and a stated CC BY 4.0 dataset licence. Its current publisher documentation describes recording-separated splits; polygons require per-instance conversion to detection boxes. Source: [official dataset documentation](https://docs.ultralytics.com/datasets/segment/package-seg/) and [dataset configuration/licence](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/package-seg.yaml).

This is a source-based recommendation, not an independently audited dataset-quality claim. No archive or weights were downloaded, no cloud session was created, no new dependencies were installed, and no model was trained. The existing classical pipeline and all previous experimental files are preserved.

## Dataset research

[DATASET_RESEARCH.md](DATASET_RESEARCH.md) compares seven candidates with source links, reported counts/size, annotation formats, licences and domain fit. Parcel2D Real is a possible carton supplement, but its full archive is 2.3 GB. The initial plan excludes Parcel3D's 45.8 GB academic-only archive, consumer-product datasets, synthetic non-commercial collections and conveyor waste data. Public availability and a YOLO download option alone do not establish suitability or grouping independence.

## Annotation review

Generated [40 native-resolution raw/label previews](ANNOTATION_REVIEW.md), five overview sheets, [object review ledger](object_review.csv), [frame review ledger](frame_review.csv) and [geometry/hash audit](annotation_audit.json). Reviewed all five overview sheets and the native frame-180 example; original labels are unchanged. All **235 scored drafts + 32 ignored entries remain pending independent human verification**. There are no confirmed human-approved labels in these prepared ledgers.

Important visible problems include dark-package bounds extending into belt/shadow regions around frames 150–210 and uncertain rear-row ignore regions. The one-class ontology and on-belt ROI policy must be reconciled with generic external package labels. Standard YOLO detection labels cannot directly carry our custom ignore flag: unresolved visible parcels cannot simply be omitted from an otherwise retained training image.

The early tuning segment has no labelled white cartons or mixed wrapping. More adjacent frames cannot create that missing diversity. Eight additional early frames are proposed as optional annotation work only; none has been extracted/labelled here. New footage and relevant external real-world packages are higher priorities than dense resampling of the same 20 seconds.

## Data separation

- Preserve frame **240–606** outside all local training, augmentation and calibration; its 24 existing labelled frames remain the exposed legacy benchmark.
- For a small verified local pilot, propose train **0–90**, gap **91–149**, development **150–180**, leaving **181–239** unused. This is an exploratory split with shared parcels/background, not independent scene validation.
- Keep external recording/augmentation families together. Propose reserving Package-Seg's published test recording group (292 images) without image inspection or parameter selection, subject to a metadata/duplicate audit after approval.
- Existing local evaluation has already been viewed/scored; it is not a new untouched test. A genuinely unseen local test needs another recording, which is not currently available.

## Training strategy and estimated resources

The [training feasibility plan](TRAINING_FEASIBILITY.md) specifies a short GPU smoke test, two bounded external transfer runs at 416 and 640 pixels, up to 100 epochs with patience 15, mild augmentation, and conditional low-rate local adaptation with external replay. Human approval of local labels is required before local training or final local accuracy claims; external-only transfer can proceed after user approval and external source audit while local verification is pending. ONNX FP32 CPU inference is the first export candidate; quantization is a later measured experiment.

**Unmeasured planning budget:** one available GPU with 8–16 GB VRAM (preferably 16 GB), approximately 12 GB host RAM, 10–15 GB free disk, and roughly 1–4 GPU-hours for the two-resolution experiment. Replace these estimates using a short epoch-time/memory pilot. Colab hardware/quotas are not guaranteed; no paid resource has been requested. [Colab resource guidance](https://research.google.com/colaboratory/faq.html).

Measured baseline stages already take about **39.06 ms/frame before detection** (resize + camera estimation + alignment), compared with **33.37 ms/frame** at the clip's nominal frame rate. No real-time/edge performance promise follows from choosing a nano model. Preserve stabilization and later compare aligned-image inference with raw detection plus coordinate compensation, timing both complete pipelines.

## Evaluation plan

Eventually measure precision/recall/F1, mAP50/mAP50–95, missed/merged/duplicate instances, human-tagged occlusion performance, actual model bytes, inference latency and end-to-end FPS including camera compensation. Use a fixed development-selected confidence/NMS operating point and a sealed final test. Re-score cached classical predictions on the same corrected label version for a fair local comparison; retain original unverified-label results separately. No trained metric is reported now.

Clarification of the baseline: **F1 0.230** belongs to temporal motion proposals, while **9.88 compute FPS** belongs to watershed fusion (F1 0.069). They are different configurations, not a single accuracy/speed point. Both remain preserved as controls.

## Reproduction and approval boundary

Run from the repository root:

```powershell
.\.venv\Scripts\python.exe scripts\prepare_annotation_review.py
```

This reads existing local images, checks their hashes, writes Dataset research previews/audit/index, and creates review CSVs only when absent. It never overwrites review decisions, changes legacy labels, exports YOLO training labels or invokes training. The default Python requirements remain unchanged.

On a fresh checkout where ignored source images are absent, place the user-supplied original at `data/input.mp4` and first run `scripts/extract_annotation_frames.py` with the project Python environment. Keep the committed annotation JSON; human corrections belong in a new version rather than regenerating/replacing it.

The concrete proposal for approval is **Package-Seg only (~109 MB) plus the YOLOv8n pretrained checkpoint, followed by source/split audit and a small GPU smoke test before the bounded training runs**. Full dataset training must wait for that approval. Human review remains a separate required gate for local labels. No Multi-object tracking/tracking/counting/speed implementation has begun.
