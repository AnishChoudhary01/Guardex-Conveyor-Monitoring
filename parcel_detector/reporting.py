"""Summarize real run artifacts; pending artifacts never become dummy metrics."""
import csv
import json
from pathlib import Path

from .experiment import save_json


def prefer_pipeline_timing(selection, pipeline_rows, output):
    """Choose using external validation quality plus CPU cost, never local labels."""
    reference = next(r for r in selection['all_candidates'] if r['backend']=='torch' and r['imgsz']==640)
    candidates = [r for r in selection['all_candidates']
                  if r['onnx_parity_pass'] and r['metrics_iou50_fixed_confidence']['f1']>=reference['metrics_iou50_fixed_confidence']['f1']-.02
                  and r['average_precision']['map50_95']>=reference['average_precision']['map50_95']-.02]
    cost = {(r['backend'],r['imgsz']):r['timing']['pipeline_ms']['mean'] for r in pipeline_rows}
    chosen = min(candidates,key=lambda r:cost[(r['backend'],r['imgsz'])])
    selection['selected'] = chosen
    selection['rule'] = 'Lowest measured raw-compensated pipeline latency among candidates within 0.02 validation F1 and mAP50-95 of 640 PyTorch. No local labels or held-out test results used.'
    selection['pipeline_latency_selection'] = True
    save_json(Path(output)/'selected_inference.json',selection)
    return selection


def table_rows(output):
    data = json.loads((Path(output)/'validation_and_cpu_benchmark.json').read_text())
    rows = []
    for r in data['results']:
        m = r['metrics_iou50_fixed_confidence']
        rows.append({'backend':r['backend'],'imgsz':r['imgsz'],'confidence':r['confidence'],
                     'precision':m['precision'],'recall':m['recall'],'f1':m['f1'],
                     'map50':r['average_precision']['map50'],'map50_95':r['average_precision']['map50_95'],
                     'detection_ms':r['timing']['detection_ms']['mean'],'forward_ms':r['timing']['forward_ms']['mean'],
                     'detection_fps':r['timing']['detection_fps'],'bytes':r['model_bytes']})
    with (Path(output)/'validation_cpu_comparison.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)
    return rows


def write_run_report(output):
    output = Path(output)
    train = json.loads((output/'training_summary.json').read_text())
    test = json.loads((output/'external_test_metrics.json').read_text())
    selected = json.loads((output/'selected_inference.json').read_text())['selected']
    local_path = output/'local'/'local_evaluation.json'
    local = json.loads(local_path.read_text()) if local_path.exists() else None
    reason = 'Local video was not evaluated.'
    ready = False
    if local:
        row = next(r for r in local['results'] if r['mode']=='raw_compensated')
        metrics = row['metrics']['by_legacy_split']['evaluation']
        signed = row['label_verification']['status']=='HUMAN_VERIFIED'
        if not signed: reason = 'Local labels are provisional; independent verification is required before a tracking-readiness recommendation.'
        elif metrics['precision']<.9 or metrics['recall']<.9:
            reason = 'Verified legacy local precision/recall is below the proposed 0.90 screening target. Review failures and propose targeted fine-tuning; do not start it automatically.'
        else:
            measured_fps = row['timing']['decode_plus_pipeline_fps']
            target_fps = row.get('source_fps',29.97)
            ready = measured_fps>=target_fps
            reason = ('Accuracy passes a proposed 0.90 precision/recall screen on the verified legacy set. '
                      + ('Measured pipeline throughput also reaches source FPS; consider a limited tracking pilot after human inspection of instance separation. ' if ready else
                         f'Measured throughput {measured_fps:.2f} FPS is below source {target_fps:.2f} FPS; investigate runtime/device/frame-rate tradeoffs before calling the system real time. ')
                      + 'This is not an unseen-site robustness claim and does not start Multi-object tracking automatically.')
    recommendation = {'tracking_pilot_candidate':ready,'reason':reason,'local_fine_tuning_executed':False,
                      'note':'Threshold is a declared screening aid, not a guarantee or an instruction to begin Multi-object tracking.'}
    save_json(output/'readiness_recommendation.json',recommendation)
    report = f'''# Parcel detector training — Executed external training run

External data only; no local fine-tuning, tracking, counting or speed estimation.

- Parameters: {train['parameters']}; best checkpoint: {train['bytes']} bytes.
- Selected CPU backend: {selected['backend']}, input {selected['imgsz']}, confidence {selected['confidence']}.
- Frozen held-out external test: precision {test['precision']:.4f}, recall {test['recall']:.4f}, F1 {test['f1']:.4f}, mAP50 {test['map50']:.4f}, mAP50-95 {test['map50_95']:.4f}.
- Selection used external validation and, when available, local runtime cost; no test accuracy selection.

{reason}

See validation_cpu_comparison.csv, local/local_evaluation.json (if video supplied), training_summary.json, external_test_metrics.json, dataset/audit.json, exports/ and saved plots/videos. Displayed/saved timings apply only to the actual environment recorded in training_environment.json and benchmark JSON, not target edge hardware. Legacy local footage is previously exposed. Old Windows classical timing and Colab timing cannot establish a same-device speed-up.

Local fine-tuning requires a separate user approval. Preserve this run before changing any dataset/model settings.
'''
    (output/'RUN_REPORT.md').write_text(report,encoding='utf-8')
    return recommendation
