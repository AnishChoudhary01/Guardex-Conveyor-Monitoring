# Prepared dataset ZIP → Colab GPU training → local development

This supersedes the earlier full-flow Colab workflow. Preprocessing, dataset splitting, annotation conversion and the original integrity/leakage audit were already completed locally and are **not repeated in Colab**. The original pipeline/results are preserved. The prior notebook and instructions are archived for provenance.

## Prepared dataset ZIP

[Download/open the prepared archive](../../artifacts/parcel_detector/package_seg_parcel_prepared.zip).

- **107,948,754 bytes = 107.95 MB decimal = 102.95 MiB.**
- SHA256: `ee00443d445be1daa7adcb298a5a3603231e2fc6b70b94f4f0b7f599f65c6f0a`.
- Exact split membership: **1,638 training / 267 validation / 292 testing images** and one matching label file per image.
- 2,197 images, 2,197 detection label files, 11,836 existing `parcel` bounding boxes; class ID 0.
- ZIP CRC check passed. [Packaging metadata](dataset_bundle.json).

Contents: `images/{train,val,test}/`, `labels/{train,val,test}/`, portable `data.yaml`, `integrity_manifest.json`, unchanged approved training configuration, licence/attribution, and existing local audit/acquisition/source-instance manifest/statistics/annotation-preview records. Manifest entries list SHA256/size/membership of every payload file. Images and label files are packaged as existing bytes; polygon conversion and split generation are not invoked. The local prepared dataset and its original absolute-path YAML are not changed.

## Colab scope

The [active notebook](../../notebooks/train_parcel_detector.ipynb) accepts the ZIP by direct upload or from Drive, **or an already-extracted folder on Drive**. For a folder, point `DATASET_DRIVE_PATH` to the directory containing `images/`, `labels/`, `data.yaml` and `integrity_manifest.json`. The manifest is checked against the original pinned manifest hash and files are copied unchanged to local Colab storage. No folder ZIP hash is claimed. For a ZIP, its archive hash is checked before extraction. Both routes check payload hashes/counts and write a separate absolute-path `data_colab.yaml`. This is basic transfer verification, not a repetition of geometry/corruption/leakage auditing or annotation preprocessing.

It then performs only the already-approved external GPU training, GPU validation and held-out testing, training/evaluation plots, and model export. The exact existing training function is embedded verbatim: YOLOv8n pretrained, one class, 640, maximum 50 epochs, patience 10, batch 16 with approved memory fallbacks, optimizer auto, seed 42 and unchanged augmentations. Validation/test P/R/F1 use a predeclared confidence 0.25 and IoU 0.50; mAP/PR curves use confidence-ranked GPU validation. Test configuration hashes prevent silent post-test changes.

ONNX models at 640/512/416 are exported for subsequent local evaluation. Structural graph checking during export is not a CPU inference benchmark. Colab does not install ONNX Runtime for benchmarking, upload conveyor footage, import the camera estimator, evaluate local video, compare CPU inference, select a runtime winner, or fine-tune local data. A default 640 PyTorch handoff config is saved for the local runner; it is explicitly not labelled a benchmark-selected configuration.

## Results handoff

The last cell automatically creates and offers a downloadable `<RUN_ID>_training_results.zip` containing trained weights/checkpoints, ONNX files, validation/test metrics and predictions, loss/PR/confusion plots, configuration, environment and dataset provenance. Dataset images and conveyor footage are not included in that result bundle.

GPU execution is still performed by the user in Colab; there are no fabricated trained artifacts or metrics here. After download, extract the results under local `artifacts/parcel_detector/`. Keep all conveyor evaluation, CPU benchmarking, resolution/backend optimization and further development local. The existing local evaluator can read the result bundle; independent local annotation verification and the separate local-fine-tuning approval boundary remain unchanged.

See [simple execution instructions](COLAB_INSTRUCTIONS.md). New packaging/transfer code lives in `scripts/package_parcel_dataset.py` and `parcel_detector/portable.py`; the local acquisition/conversion/audit modules and their results were not altered.
