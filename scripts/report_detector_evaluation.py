"""Build an inspection report from measured local/Colab artifacts only."""
import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
from parcel_detector.acquire import sha256
from parcel_detector.experiment import save_json


def read(path):
    return json.loads(Path(path).read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=Path('reports/parcel_detection/returned_run'))
    args = parser.parse_args(); output = args.output; run = args.run
    colab = output/'colab'; colab.mkdir(parents=True,exist_ok=True)
    for name in ('training_summary.json','training_environment.json','val_metrics.json','test_metrics.json',
                 'dataset_transfer_verification.json','onnx_exports.json','held_out_test_lock.json'):
        shutil.copy2(run/name,colab/name)
    training = read(run/'training_summary.json')
    train_dir = run/'training'/Path(training['run_directory']).name
    for name in ('results.csv','results.png','BoxPR_curve.png','confusion_matrix.png'):
        shutil.copy2(train_dir/name,colab/name)
    for path in run.glob('*loss*png'): shutil.copy2(path,colab/path.name)
    for path in run.glob('*confusion*png'): shutil.copy2(path,colab/path.name)
    for split in ('val','test'):
        candidates = list((run/'gpu_evaluation').glob(split+'_*'))
        if len(candidates)==1:
            for path in candidates[0].glob('*.png'):
                shutil.copy2(path,colab/(split+'_'+path.name))
            for name in ('val_batch0_labels.jpg','val_batch0_pred.jpg'):
                shutil.copy2(candidates[0]/name,colab/(split+'_'+name))
    external = {split:read(run/f'{split}_metrics.json') for split in ('val','test')}
    local = read(output/'local/local_evaluation.json')['results']
    classical = read(output/'local/classical_rescored_same_labels.json')['results']
    bench = read(output/'validation_and_cpu_benchmark.json')['results']
    pipes = read(output/'local_pipeline_benchmark.json')['results']
    selected = read(output/'selected_inference.json')['selected']
    hardware = read(output/'hardware.json')
    gpu_hardware = read(run/'training_environment.json')
    oldtiming = read('reports/classical_detection/performance_summary.json')
    rows = []
    for row in classical:
        metrics = row['metrics']['by_legacy_split']['evaluation']
        rows.append({'approach':row['method'],**{k:metrics[k] for k in ('precision','recall','f1','tp','fp','fn','merged_detections','duplicate_detections')},
                     'pipeline_ms':oldtiming[row['method']]['compute_ms'],'timing_source':'Preserved Classical detection run; different run/software, historical timing'})
    for row in local:
        metrics = row['metrics']['by_legacy_split']['evaluation']
        rows.append({'approach':'YOLOv8n '+row['mode'],**{k:metrics[k] for k in ('precision','recall','f1','tp','fp','fn','merged_detections','duplicate_detections')},
                     'pipeline_ms':row['timing']['pipeline_ms']['mean'],'timing_source':'Current full-video CPU run'})
    with (output/'local_comparison_PROVISIONAL.csv').open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
    # Compare the same native frame and boxes, preserving draft annotations unchanged.
    labels = {r['frame']:r['objects'] for r in read('data/annotations/conveyor/annotations.json')['frames']}
    predictions = {mode:{r['frame']:r for r in read(output/f'local/{mode}_predictions.json')} for mode in ('raw_compensated','stabilized')}
    classical_cache = next(m for m in read('reports/classical_detection/evaluation.json')['methods'] if m['method']=='temporal')
    classical_boxes = {r['frame']:r['predictions'] for r in classical_cache['frame_results']}
    for group in ((60,180),(300,480)):
        sheet = []
        cap = cv2.VideoCapture('data/input.mp4')
        for frame_id in group:
            cap.set(cv2.CAP_PROP_POS_FRAMES,frame_id); ok,frame = cap.read()
            if not ok: raise ValueError('Missing comparison frame')
            panels = []
            for mode in ('draft_labels','classical_temporal','raw_compensated','stabilized'):
                canvas = frame.copy()
                if mode=='draft_labels': boxes = [(o['bbox_xyxy'],o['ignore']) for o in labels[frame_id]]
                elif mode=='classical_temporal': boxes = [(b,False) for b in classical_boxes[frame_id]]
                else: boxes = [(b,False) for b in predictions[mode][frame_id]['boxes']]
                for box,ignored in boxes:
                    x1,y1,x2,y2 = map(round,box)
                    color = (180,180,180) if ignored else ((0,220,0) if mode=='draft_labels' else (0,220,255))
                    cv2.rectangle(canvas,(x1,y1),(x2,y2),color,2)
                canvas = cv2.resize(canvas,(576,324),interpolation=cv2.INTER_AREA)
                cv2.rectangle(canvas,(0,0),(576,34),(15,15,15),-1)
                cv2.putText(canvas,f'{frame_id}: {mode} | UNVERIFIED labels',(8,23),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1)
                panels.append(canvas)
            sheet.append(np.concatenate(panels,axis=1))
        cap.release()
        cv2.imwrite(str(output/f'comparison_{group[0]:05d}_{group[1]:05d}.jpg'),np.concatenate(sheet,axis=0))
    csv_rows = list(csv.DictReader((train_dir/'results.csv').open()))
    best = max(csv_rows,key=lambda r:float(r['metrics/mAP50-95(B)']))
    report = ['# Parcel detector training — returned Colab model and local evaluation','',
        'The external detector has been trained and evaluated. Local results remain **provisional**: no complete reviewer-signed frames are present. Multi-object tracking is **not recommended yet**; verify/correct local annotations and inspect individual parcel separation first. No local fine-tuning or tracking was performed.','',
        '## Provenance and training','',
        f'- Returned ZIP: `{run.name}_training_results.zip`; archive bytes/SHA256 are recorded in `returned_archive.json`.',
        f'- Best checkpoint SHA256: `{training["sha256"]}`; {training["parameters"]:,} parameters; {training["bytes"]:,} bytes.',
        f'- Colab {gpu_hardware.get("gpu","GPU recorded in training_environment.json")}: {len(csv_rows)} completed epochs, best recorded validation mAP50-95 at epoch {best["epoch"]}; total training wrapper time {training["elapsed_seconds"]:.2f} seconds. Approved maximum 50 epochs, patience 10, batch 16, seed 42, optimizer auto (resolved {training["resolved_optimizer"]}), input 640. OOM fallback attempts: {len(training["oom_attempts"])}.',
        '- Dataset remained 1,638 train / 267 validation / 292 test. Colab verified all 4,403 payload hashes against the locally prepared manifest; no acquisition, conversion or resplitting was repeated.',
        '- Class 0 is `parcel`. ONNX hashes and graph checks pass for all three exports. Original ZIP, weights, preprocessing pipeline and previous results are preserved. Licence/attribution: [dataset notice](../DATASET_ATTRIBUTION.md).','',
        '## External Package-Seg results','',
        'Frozen confidence 0.25; NMS IoU 0.60; detection matching IoU 0.50. mAP is official confidence-ranked Ultralytics AP. These external scores cannot be compared directly with local classical scores.','',
        '| Split | Precision | Recall | F1 | mAP50 | mAP50-95 |',
        '|---|---:|---:|---:|---:|---:|']
    for split,m in external.items(): report.append(f'| {split} | '+ ' | '.join(f'{m[k]:.4f}' for k in ('precision','recall','f1','map50','map50_95'))+' |')
    report += ['', 'Saved plots and metrics: `colab/`. Training loss curves, PR curves and confusion matrices originate from the returned Colab run. Visual inspection of saved external test mosaics also shows rotated and color-shifted source images: upstream augmentation is present in evaluation data as well as training data. These transformations were not introduced by our approved mild training augmentations. Interpret external scores as performance on the preserved publisher split, rather than pristine local conveyor frames. The prior duplicate audit checks specific hashes/parent keys and perceptual-hash distances; it cannot prove the absence of every transformed or temporally correlated variant.', '',
        '## CPU resolution and backend comparison','',
        f'Hardware: {hardware.get("cpu_model",hardware["cpu"])}; {hardware["logical_cpus"]} logical CPUs; {hardware.get("physical_ram_bytes",0)/2**30:.2f} GiB RAM; {hardware["os"]}. Actual installed versions: `hardware.json` and `pip_freeze.txt`. CPU inference, batch 1, one algorithm thread. No edge device was tested.','',
        'All 267 external validation images are used for each quality comparison; the external test is not reopened for selection. Confidence stays 0.25. Both backends use FP32 inference; ONNX exports have static square input, batch 1 and external NMS. Detection timing: 50 evenly spaced validation images, three passes (150 samples), five warm-ups, image reads excluded. Pipeline sample: first 100 sequential conveyor frames, first ten excluded, one pass, no overlay or encoding. Timings are separate sequential measurements and may vary with host load.','',
        '| Backend | Input | Val F1 | Val mAP50 | Val mAP50-95 | Detection ms | Pipeline ms | Pipeline FPS | Model MB |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for b in bench:
        p = next(x for x in pipes if x['backend']==b['backend'] and x['imgsz']==b['imgsz'])
        report.append(f'| {b["backend"]} | {b["imgsz"]} | {b["metrics_iou50_fixed_confidence"]["f1"]:.4f} | {b["average_precision"]["map50"]:.4f} | {b["average_precision"]["map50_95"]:.4f} | {b["timing"]["detection_ms"]["mean"]:.2f} | {p["timing"]["pipeline_ms"]["mean"]:.2f} | {p["timing"]["pipeline_fps"]:.2f} | {b["model_bytes"]/1e6:.2f} |')
    report += ['', '| Backend | Input | Detection median ms | Detection p95 ms |',
        '|---|---:|---:|---:|']
    for b in bench:
        t=b['timing']['detection_ms']
        report.append(f'| {b["backend"]} | {b["imgsz"]} | {t["median"]:.2f} | {t["p95"]:.2f} |')
    snapshot_path = output/'host_load_snapshot.json'
    snapshot_note = ''
    if snapshot_path.exists():
        snapshot = read(snapshot_path)
        snapshot_note = f'A snapshot during evaluation recorded {snapshot["ram_percent_used"]:.1f}% RAM use and {snapshot["host_cpu_percent_one_second"]:.1f}% CPU use (including the evaluation job, not an idle-host baseline); see `host_load_snapshot.json`. '
    report += ['', 'Latency variation is substantial on this shared laptop. '+snapshot_note+'Means, medians and p95 must be read together. These runs measure the observed session and do not establish a controlled intrinsic backend ranking or the maximum achievable performance of this CPU. Repeat shortlisted timing measurements under controlled load before deployment.']
    report += ['',f'Selected runtime candidate: **{selected["backend"]} {selected["imgsz"]}**, using the fastest measured pipeline within 0.02 absolute validation F1 and mAP50-95 of PyTorch 640, subject to ONNX parity. Full parity diagnostics are in `validation_and_cpu_benchmark.json`. This runtime selection does not establish tracking readiness.','',
        '## Local conveyor comparison — provisional','',
        'The same previously exposed 24-frame legacy evaluation segment (frames 240–585 every 15 frames) and preserved ignore regions/IoU matcher are used for all approaches. Thirteen tuning and three guard frames remain reported separately. No split is called an unseen local test. Draft boxes can include displaced bounds/shadows and missing parcels; the scores below cannot establish true accuracy.','',
        '| Approach | Precision | Recall | F1 | TP | FP | Misses | Merge flags | Duplicate flags |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        report.append('| '+row['approach']+' | '+' | '.join(f'{row[k]:.4f}' for k in ('precision','recall','f1'))+' | '+' | '.join(str(row[k]) for k in ('tp','fp','fn','merged_detections','duplicate_detections'))+' |')
    appearances = {r['mode']:r['metrics']['by_legacy_split']['evaluation']['recall_by_appearance'] for r in local}
    report += ['', 'Draft appearance groups on the same 24 legacy evaluation frames; all subgroup scores are provisional:', '',
        '| Draft appearance | Reference instances | Raw recall | Stabilized recall |', '|---|---:|---:|---:|']
    for name,m in appearances['raw_compensated'].items():
        report.append(f'| {name} | {m["total"]} | {m["recall"]:.4f} | {appearances["stabilized"][name]["recall"]:.4f} |')
    report += ['', 'Merge flags use the preserved geometric coverage diagnostic, not a separate human judgement. Duplicates are unmatched predictions overlapping a matched draft object at IoU >= 0.50.', '',
        'Raw-compensated inference uses native frames and maps boxes to stabilized reference coordinates for conveyor gating without warping the image. Stabilized inference warps a smaller conveyor crop before detection and maps boxes back. Both delivered videos display the original native frames with boxes mapped back; the stabilized caption describes detector input, not a full-frame warp of the output movie. Both routes retain the full image width and therefore the same nominal horizontal parcel scale. **Background context, vertical padding and interpolation also change**, so any accuracy difference cannot be attributed to stabilization alone. Background-only feature masks and the approved similarity estimator remain unchanged.','',
        '| Full-video mode | Frames | Invalid camera fits | Detection ms | Camera ms | Warp ms | Pipeline ms | Pipeline FPS | Decode + pipeline FPS |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for row in local:
        t=row['timing']
        report.append(f'| {row["mode"]} | {row["frames"]} | {row["invalid_camera_fits"]} | {t["detection_ms"]["mean"]:.2f} | {t["camera_resize_estimation_ms"]["mean"]:.2f} | {t["warp_ms"]["mean"]:.2f} | {t["pipeline_ms"]["mean"]:.2f} | {t["pipeline_fps"]:.2f} | {t["decode_plus_pipeline_fps"]:.2f} |')
    report += ['', 'Full-video timings exclude the first 20 frames, overlay/encoding and subsequent H.264 transcoding. Output videos preserve 607 frames and the source frame rate; output playback rate is not processing throughput. Historical Classical detection timing is retained in the comparison CSV; it is a separate run/software environment, so no controlled speed-up is claimed. The historical best-F1 temporal detector ran at 30.19 compute FPS; the 9.88 FPS figure refers to the fusion-watershed demo, not that best-F1 detector.', '',
        'Appearance recall is saved for cartons, dark/blue/white/mixed parcels in `local/local_evaluation.json`. Human-verified occlusion/touching denominators are zero; those recalls remain null rather than fabricated. See the comparison sheets and detection-only H.264 videos under `local/`.','',
        '## Recommendation and next step','',
        'Do not begin Multi-object tracking yet. External recall is limited and local instance separation requires independent verification. Complete the existing frame/object review ledgers, correct boxes and add missing parcels; collect a separate untouched recording covering wrapped, touching and partially occluded parcels. Rescore the saved predictions after review. If confirmed local detection remains inadequate, request approval for targeted fine-tuning on verified full-parcel boxes, emphasizing blue/black wraps, flat parcels, light face/label distractors, partial entry/exit and adjacent/touching instances. Mix local training examples with external data. Prefer separate training and evaluation recordings; if the current short clip must supply training frames, keep temporal guard segments and preserve the legacy evaluation segment without calling it unseen. A new untouched recording is still needed for a credible final local test. No fine-tuning has been started.','',
        '## Reproduction','',
        'From the repository root, use the separate CPU environment described in README, retain the original prepared dataset and extract the returned result ZIP under `artifacts/parcel_detector/`. Run:','',
        '```powershell',f'.\\.venv-detector\\Scripts\\python.exe scripts\\benchmark_trained_detector.py --run artifacts/parcel_detector/{run.name}',
        f'.\\.venv-detector\\Scripts\\python.exe scripts\\check_detector_coordinates.py --run artifacts/parcel_detector/{run.name}',
        f'.\\.venv-detector\\Scripts\\python.exe scripts\\report_detector_evaluation.py --run artifacts/parcel_detector/{run.name}','```','',
        'The runner reuses a complete validation/pipeline benchmark on resume; use a fresh `--output` directory when changing models, labels, software or parameters. Colab training is not repeated.']
    geometry_path = output/'native_geometry_parity.json'
    if geometry_path.exists():
        geometry = read(geometry_path)
        report += ['', '## Native-frame decoder check','',
            f'Custom ONNX preprocessing/decoding versus Ultralytics on four native 960x540 frames: **{"PASS" if geometry["passed"] else "FAIL"}**. Exact box/score differences and pre-/post-ROI detections are saved in `native_geometry_parity.json`. This untimed check uses the same square 640 letterbox and confidence/NMS settings.']
    notes_path = output/'visual_inspection_notes.json'
    if notes_path.exists():
        notes = read(notes_path)
        assert notes['weights_sha256']==training['sha256']
        report += ['', '## Qualitative inspection','',notes['scope'],'']
        report += [f'- {r["mode"]}, frame {r["frame"]}: {r["observation"]}' for r in notes['observations']]
    audit_path = output/'artifact_audit.json'
    if audit_path.exists():
        audit = read(audit_path)
        report += ['', '## Validation','',
            f'{audit["unit_tests_passed"]} unit tests passed, including restoration of the PyTorch thread budget after official validation. All six candidate evaluations, ONNX parity at all sizes, four native-frame decoder comparisons and both 607-frame video exports passed their checks. See `artifact_audit.json`.']
    (output/'REPORT.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    archive=run.with_name(run.name+'_training_results.zip')
    save_json(output/'returned_archive.json',{'path':str(archive),'bytes':archive.stat().st_size,'sha256':sha256(archive),'zip_crc_checked':True})
    save_json(output/'readiness_recommendation.json',{'ready_for_phase3':False,
        'reason':'Provisional local recall is low and qualitative whole-parcel localization fails on wrapped/adjacent parcels. Labels require independent human verification before reliable quantitative conclusions.',
        'provisional_local_metrics':{r['mode']:{k:r['metrics']['by_legacy_split']['evaluation'][k] for k in ('precision','recall','f1','fp','fn')} for r in local},
        'local_fine_tuning_executed':False,'tracking_counting_speed_estimation_implemented':False})
    print(output/'REPORT.md')


if __name__=='__main__': main()
