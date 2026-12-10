# Execute Parcel detector training in Google Colab

GPU training cannot be executed by this chat's current environment: the project has no PyTorch/ONNX Runtime installation, `nvidia-smi` is unavailable, and there is no connected GPU/Colab execution session. The supplied notebook is the authorized fallback. It is **prepared and statically checked, not a completed training run**.

1. Open [Google Colab](https://colab.research.google.com/), choose **File → Upload notebook**, and upload `notebooks/train_parcel_detector.ipynb` from this project. No repository clone, VS Code, local GPU or local neural dependency installation is required.
2. Select **Runtime → Change runtime type → GPU**. A T4-class GPU is suitable if available; [Colab resource availability is not guaranteed](https://research.google.com/colaboratory/faq.html).
3. Keep `MOUNT_DRIVE=True` to persist results. The notebook will request Drive access from you. Results go to `MyDrive/GuardexParcelDetector/<RUN_ID>/`. Dataset/cache images stay on Colab's local disk for training speed. If Drive is disabled, download the final result ZIP before the runtime expires.
4. Run cells in order. The official Package-Seg archive is downloaded and checked against the recorded SHA256, then audited and converted. Only train/validation annotations are previewed. Test images are automatically decoded/hashed for integrity but not visually explored or model-scored before configuration freeze.
5. The training cell starts exactly one YOLOv8n 640 run: 50 epochs maximum, patience 10, optimizer auto, seed 42. Batch starts at 16 and falls back only after a CUDA memory error. A GPU check prevents accidental CPU training. No local video frames or annotations enter training. Epoch time, installed versions, GPU, model parameters, weight bytes, arguments and memory fallbacks are saved.
6. Inspect the displayed loss curves, validation tables and annotation examples. The notebook exports three static FP32 ONNX models and compares PyTorch/ONNX CPU inference at 640/512/416 with common preprocessing/NMS, one thread, warm-up and repeats. It validates backend agreement before ONNX can be selected.
7. When prompted, upload the original `data/input.mp4` for local evaluation, or set `RUN_LOCAL_VIDEO=False` to skip it explicitly. The known original hash is checked before applying frame-number annotations. The notebook embeds the preserved camera estimator, its selected similarity configuration, original reference labels and classical predictions; no code upload/clone is needed.
8. By default all local labels remain **provisional**. If independent human review is complete, set `UPLOAD_REVIEWED_LEDGERS=True` and supply both completed review CSVs. Each object needs a signed `ACCEPT`, `CORRECT`, `REMOVE` or `ACCEPT_IGNORE`; corrections/additions use JSON xyxy arrays as explained in the notebook. Each frame needs a signed complete review. Unknown occlusion/touching attributes are not guessed. No local fine-tuning cell exists.
9. The local stage measures the complete pipeline and produces raw-coordinate-compensated and image-stabilized annotated videos. Both are displayed and saved. All local scores state their verification status and that the recording is exposed. The classical predictions are re-scored on the same label version; timing on Colab is not a speed-up comparison against earlier Windows timings.
10. Run the held-out test cell only after selection. Its saved configuration hash prevents changing the model/settings after opening the test. The fixed-confidence precision/recall/F1, standard mAP50/mAP50–95, PR curve, confusion matrices and final recommendation are displayed and saved. A finished test result is reused on resume; interrupted evaluation may resume only with the identical frozen configuration.

## Saved outputs

The final result ZIP and Drive directory include:

- `weights/best.pt`, training checkpoints, `training_summary.json`, training arguments/environment and `pip_freeze.txt`.
- Training/validation loss plots, official validation/test PR/F1/confusion plots and a fixed-confidence test confusion matrix.
- `exports/640/best.onnx`, `exports/512/best.onnx`, `exports/416/best.onnx`, with hashes and sizes.
- `validation_cpu_comparison.csv`, per-size confidence sweeps, CPU/pipeline benchmarks and frozen inference configuration.
- `external_test_metrics.json`, confidence-ranked test predictions and `test_evaluation_started.json` recording the frozen selection.
- If the local video is supplied: `local/raw_compensated_detection.mp4`, `local/stabilized_detection.mp4`, browser-compatible H.264 copies (`*_h264.mp4`), per-mode scores, touching/occlusion denominators, output-frame decode validation, and same-label classical comparison. H.264 transcoding time is recorded separately from inference/pipeline timings.
- Dataset audit/manifests, original licence notice, attribution/changes record, embedded-source hashes, and `RUN_REPORT.md` / `readiness_recommendation.json`.

Return the result ZIP to this project to review actual outcomes. **No trained accuracy, inference FPS or model size is available until execution.** Colab CPU/GPU results are not target-edge measurements. GPU/session availability and runtime duration vary.

## Resume and troubleshooting

- Reuse the same `RUN_ID` and Drive directory only to resume that experiment. Do not silently combine a different dataset/model with a previous test result. Completed training weights and frozen post-test selections are reused. A fresh experiment requires a fresh run directory.
- If the dataset hash changes, stop and re-audit the new official release. The notebook does not override the pin or silently reuse an old random split.
- If GPU memory fails even at batch 1, the run stops. It does not start another architecture or fine-tune local footage automatically.
- If import/ABI errors occur after installation, restart the Colab runtime and rerun setup. Preserve the saved logs; never fill missing results manually.
- Model/backend parity failures make ONNX ineligible for selection until investigated; PyTorch remains the reference. There is no claimed guarantee that ONNX or a smaller resolution is faster or equally accurate.
- The notebook's proposed readiness screen is conditional on verified local labels. A high external mAP alone does not demonstrate reliable conveyor instances, touching-object separation, or real-time throughput.

## Optional same-host CPU evaluation after training

To benchmark on this Windows host after downloading/extracting the result ZIP, use a separate Python environment with `requirements-detector.txt` (CPU PyTorch is sufficient), then run:

```powershell
python scripts/evaluate_conveyor_detector.py --run artifacts/parcel_detector/<extracted-run> --video data/input.mp4
```

This optional command performs inference/evaluation only. It does not require a local GPU or start training. Keep the old classical environment/results unchanged.
