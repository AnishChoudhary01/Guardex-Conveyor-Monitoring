# Package-Seg attribution and preparation record

Original creator: **factorypackage**, *factory_package Dataset* (2024), [original source](https://universe.roboflow.com/factorypackage/factory_package).

Curated release: **Ultralytics Package-Seg**. The included notice states that Ultralytics revised instance masks, included stationary parcels, and grouped images by recording. [Official documentation](https://docs.ultralytics.com/datasets/segment/package-seg/), [official dataset configuration](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/package-seg.yaml).

Dataset licence: **Creative Commons Attribution 4.0 International (CC BY 4.0)**. [Licence terms](https://creativecommons.org/licenses/by/4.0/). The archive's original `LICENSE.txt` is preserved in `reports/parcel_detection/dataset/upstream_notices/`. Retain attribution, the licence link and this changes record with shared prepared data and experiment artifacts. This records the publisher's grant; independent verification of every underlying image right is not claimed. Software/model licensing is separate.

Downloaded archive: `https://github.com/ultralytics/assets/releases/download/v0.0.0/package-seg.zip`.

- Acquired on 10 December 2026.
- Bytes: **108,838,220** (108.84 MB decimal).
- SHA-256: **aa8364832974349fed7d3115adc54a220003bae07e62ffde87b2a80cd5e04fbd**.
- ZIP CRC verification passed. This locally recorded SHA pins acquired bytes; no independent publisher signature/digest is claimed.

Changes made by this project: each normalized polygon instance was converted separately to a normalized axis-aligned YOLO detection box; class `package` was renamed to **`parcel` (ID 0)**. Images were copied without re-encoding, official train/validation/test membership was preserved, and explicit empty labels were retained as negative examples. No instances were merged, no random frame-level split was introduced, and no training/test augmentations were created during conversion. Prepared annotations are adaptations under the source dataset terms.

Measured prepared corpus: 2,197 images, 11,836 boxes. Training: 1,638 images / 6,220 boxes; validation: 267 / 3,227; test: 292 / 2,389. There are 63 training images with explicit empty labels. All source images are 640×640; strong baked-in rotations/colour changes are visible in some training examples. The planned training adds only mild augmentations and does not claim to remove those existing variants.

The supplied Guardex conveyor recording is **not** part of this dataset grant. Its original source/reuse permission remains unverified; do not infer its redistribution permission from Package-Seg's licence.
