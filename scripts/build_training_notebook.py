"""Build the prepared-ZIP-only Colab notebook; all local work stays local."""
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build():
    package = json.loads((ROOT/'reports/parcel_detection/dataset_bundle.json').read_text())
    source = (ROOT/'parcel_detector/experiment.py').read_text()
    tree = ast.parse(source)
    selected = {'save_json','train_external','plot_training','fixed_confusion','export_models'}
    functions = {n.name:ast.get_source_segment(source,n) for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in selected}
    assert set(functions)==selected
    # Reuse the approved training/export functions verbatim without shipping any
    # dataset acquisition, local-video or CPU-benchmark implementation to Colab.
    header = '''import csv, gc, json, shutil, subprocess, platform, importlib.metadata
from pathlib import Path
from time import perf_counter
import numpy as np
from .portable import sha256

def environment():
    packages = {}
    for name in ('torch','ultralytics','onnx','numpy','opencv-python','matplotlib'):
        try: packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: packages[name] = None
    return {'os':platform.platform(),'packages':packages,'execution_scope':'GPU training/evaluation and model export only; CPU benchmarking stays local'}

'''
    bundle = {'parcel_detector/__init__.py':'"""Prepared-dataset GPU training workflow."""\n',
              'parcel_detector/portable.py':(ROOT/'parcel_detector/portable.py').read_text(),
              'parcel_detector/experiment.py':header+'\n\n'.join(functions.values())+'\n',
              'parcel_detector/gpu_evaluation.py':(ROOT/'parcel_detector/gpu_evaluation.py').read_text(),
              'conveyor/__init__.py':'"""Shared fixed-IoU evaluation only."""\n',
              'conveyor/geometry.py':(ROOT/'conveyor/geometry.py').read_text(),
              'conveyor/evaluation.py':(ROOT/'conveyor/evaluation.py').read_text()}
    cells = []
    def md(text): cells.append({'cell_type':'markdown','metadata':{},'source':text.splitlines(keepends=True)})
    def code(text): cells.append({'cell_type':'code','execution_count':None,'outputs':[],'metadata':{},'source':text.splitlines(keepends=True)})
    md('''# Guardex Parcel detector training — train from the prepared dataset ZIP

**Colab is for GPU training, external held-out evaluation and model export only.** The dataset has already been acquired, preprocessed, converted and split locally. This notebook does not download a source dataset, convert polygons, regenerate splits, run leakage/annotation audits, evaluate conveyor footage or benchmark CPU inference.

**Recommended: directly upload `package_seg_parcel_prepared.zip`, or copy the single ZIP from Drive.** Accessing thousands of individual Drive files can be very slow. An extracted folder is supported with progress and resumable verified local copies. The exact 1,638 / 267 / 292 splits are preserved; no preprocessing is repeated.

Use Runtime → Change runtime type → GPU. The notebook is self-contained: no repository clone, VS Code or local GPU is needed. GPU training has not been executed by the assistant; this notebook generates real weights, ONNX models, metrics and plots when you run it. Local fine-tuning is not included.
''')
    code(f'''# Choose one dataset input method: 'upload' or 'drive'.
DATASET_INPUT = 'upload'  # recommended: transfer one ZIP instead of thousands of Drive files
DATASET_DRIVE_PATH = '/content/drive/MyDrive/package_seg_parcel_prepared'  # folder OR ZIP; use its actual Drive path
SAVE_RESULTS_TO_DRIVE = True
DOWNLOAD_RESULTS_ZIP = True
RUN_ID = ''  # empty creates a new run; reuse the same ID only to resume it
EXPECTED_DATASET_ZIP_SHA256 = '{package['sha256']}'
EXPECTED_DATASET_MANIFEST_SHA256 = '{package['integrity_manifest_sha256']}'
EVAL_CONFIDENCE = 0.25  # declared before opening the held-out test; no confidence search
''')
    md('''## 1. Dependencies and output directory

Keep Colab's CUDA-compatible PyTorch/torchvision installation. Only training/export dependencies are installed; ONNX Runtime and CPU benchmark tooling are not needed in Colab. Drive is optional for input and/or persistent results. Important results are also displayed below and packaged for direct download.
''')
    code('''import sys, subprocess
subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q',
    'ultralytics==8.3.253', 'onnx==1.19.1', 'numpy>=1.26,<3',
    'opencv-python>=4.10,<5', 'matplotlib>=3.8,<4'])
''')
    code('''from pathlib import Path
from datetime import datetime, timezone
import os, json, shutil, hashlib, html
from IPython.display import display, HTML, Image, Markdown
if DATASET_INPUT not in ('upload','drive'): raise ValueError("Choose 'upload' or 'drive'")
if DATASET_INPUT == 'drive' or SAVE_RESULTS_TO_DRIVE:
    from google.colab import drive
    drive.mount('/content/drive')
RUN_ID = RUN_ID or datetime.now(timezone.utc).strftime('run_%Y%m%d_%H%M%S_utc')
WORK = Path('/content/guardex_prepared_training')
WORK.mkdir(parents=True, exist_ok=True)
BASE = Path('/content/drive/MyDrive/GuardexParcelDetector') if SAVE_RESULTS_TO_DRIVE else Path('/content/GuardexParcelDetector')
OUTPUT = BASE / RUN_ID
OUTPUT.mkdir(parents=True, exist_ok=True)
os.chdir(WORK)
print('Results:', OUTPUT)
''')
    md('''## 2. Embedded training helpers

The approved training function is embedded verbatim from the local implementation. Its configuration is unchanged: YOLOv8n, `yolov8n.pt`, one class, 640 px, at most 50 epochs, patience 10, batch 16 (memory fallback only), optimizer auto, seed 42 and the same mild augmentations. The included evaluator performs GPU dataset validation only.
''')
    code('BUNDLE = '+repr(bundle)+'''
for relative, text in BUNDLE.items():
    target = WORK / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding='utf-8')
sys.path.insert(0, str(WORK))
# Reload these embedded helpers when setup is rerun in an existing Colab session.
for module_name in list(sys.modules):
    if module_name in ('parcel_detector','conveyor') or module_name.startswith(('parcel_detector.','conveyor.')):
        del sys.modules[module_name]
(OUTPUT / 'embedded_source_manifest.json').write_text(json.dumps({n:hashlib.sha256(t.encode()).hexdigest() for n,t in BUNDLE.items()}, indent=2))
import torch, matplotlib.pyplot as plt
from parcel_detector.portable import extract_prepared, import_prepared_folder, sha256
from parcel_detector.experiment import train_external, plot_training, export_models, save_json
from parcel_detector.gpu_evaluation import evaluate_gpu
print('CUDA available:', torch.cuda.is_available())
assert torch.cuda.is_available(), 'Select a Colab GPU runtime; CPU training is not started.'
print('GPU:', torch.cuda.get_device_name(0))

def show_table(rows):
    if not rows: return
    keys = list(rows[0])
    head = '<tr>'+''.join('<th>'+html.escape(str(k))+'</th>' for k in keys)+'</tr>'
    body = ''.join('<tr>'+''.join('<td>'+html.escape(str(r.get(k,'')))+'</td>' for k in keys)+'</tr>' for r in rows)
    display(HTML('<table border="1" cellpadding="5">'+head+body+'</table>'))

def show_plots(folder):
    for path in sorted(Path(folder).rglob('*.png')):
        display(Markdown('**'+path.name+'**'))
        display(Image(filename=str(path), width=850))
''')
    md('''## 3. Supply the existing prepared ZIP

Direct upload: set `DATASET_INPUT='upload'` and select the ZIP created locally. Drive: set `DATASET_INPUT='drive'` and point `DATASET_DRIVE_PATH` to either the ZIP or your already extracted folder. No re-upload or re-zipping is needed for an existing complete folder. In Colab's Files pane, mount Drive, right-click the folder and choose Copy path. Folder names and spaces must match exactly. No source dataset URL is fetched.

The ZIP contains the ready-to-train images/labels/configuration, exact-membership SHA256 integrity manifest and existing provenance/licence/attribution records. Extraction checks uploaded bytes, hashes, class metadata and split counts, then writes a separate absolute-path `data_colab.yaml`. It does not overwrite the packaged configuration or image/label files with regenerated content.
''')
    code('''ZIP_PATH = WORK / 'package_seg_parcel_prepared.zip'
DATA_ROOT = WORK / 'dataset'
if DATASET_INPUT == 'upload':
    if not ZIP_PATH.exists():
        from google.colab import files
        print('Select package_seg_parcel_prepared.zip')
        uploaded = files.upload()
        names = [n for n in uploaded if n.lower().endswith('.zip')]
        assert len(names) == 1, 'Upload exactly one prepared dataset ZIP.'
        source = Path(names[0])
        if source.resolve() != ZIP_PATH.resolve(): shutil.copy2(source, ZIP_PATH)
elif DATASET_INPUT == 'drive':
    source = Path(DATASET_DRIVE_PATH)
    assert source.exists(), 'Drive path not found. Use Copy path from the Colab Files pane.'
    if source.is_file() and source.resolve() != ZIP_PATH.resolve(): shutil.copy2(source, ZIP_PATH)
if DATASET_INPUT == 'drive' and source.is_dir():
    print('Using extracted Drive folder. Resuming verified copies; progress follows. If Drive is slow, use the prepared ZIP upload instead.')
    DATA_YAML, manifest, verification = import_prepared_folder(source, DATA_ROOT, EXPECTED_DATASET_MANIFEST_SHA256)
else:
    DATA_YAML, manifest, verification = extract_prepared(ZIP_PATH, DATA_ROOT, EXPECTED_DATASET_ZIP_SHA256)
save_json(OUTPUT / 'dataset_transfer_verification.json', verification)
shutil.copytree(DATA_ROOT / 'provenance', OUTPUT / 'dataset_provenance', dirs_exist_ok=True)
for name in ('LICENSE.txt','DATASET_ATTRIBUTION.md','integrity_manifest.json','approved_training_config.json'):
    shutil.copy2(DATA_ROOT / name, OUTPUT / name)
show_table([{'split':s,'images':n,'labels':verification['labels'][s]} for s,n in verification['images'].items()])
print('Basic transfer verification passed. No preprocessing or split generation performed.')
display(Markdown((DATA_ROOT / 'DATASET_ATTRIBUTION.md').read_text()))
preview = DATA_ROOT / 'provenance/annotation_previews.jpg'
if preview.exists(): display(Image(filename=str(preview), width=900))  # pre-existing local preview, not regenerated
''')
    md('''## 4. Train the approved initial model

Only prepared external training data is used. Validation controls early stopping; the held-out test is not opened yet. Batch-size retries occur only for CUDA memory errors and restart from the original pretrained checkpoint. No local conveyor video or annotation is uploaded or trained on.
''')
    code('''if (OUTPUT / 'training_summary.json').exists():
    training = json.loads((OUTPUT / 'training_summary.json').read_text())
    WEIGHTS = Path(training['weights'])
    assert WEIGHTS.is_file() and sha256(WEIGHTS) == training['sha256']
    print('Reusing completed run; no second training run started.')
else:
    WEIGHTS, training = train_external(DATA_YAML, OUTPUT)
show_table([{'parameters':training['parameters'],'checkpoint_bytes':training['bytes'],
             'training_seconds':round(training['elapsed_seconds'],1),'batch':training['arguments']['batch']}])
fig = plot_training(OUTPUT)
display(fig); plt.close(fig)
summary_plot = Path(training['run_directory']) / 'results.png'
if summary_plot.exists(): display(Image(filename=str(summary_plot), width=1000))
''')
    md('''## 5. GPU validation and held-out test

Evaluation stays at the approved 640 input. Precision/recall/F1 use fixed confidence 0.25 and IoU 0.50; mAP50/mAP50–95 and PR curves use confidence-ranked official validation. The evaluator scores saved GPU-validator predictions without a second inference pass. Test configuration hashes prevent changing weights/settings after opening the test. There is no inference-resolution search or CPU benchmark in Colab.
''')
    code('''VALIDATION = evaluate_gpu(WEIGHTS, DATA_YAML, DATA_ROOT, OUTPUT, 'val', EVAL_CONFIDENCE, training['arguments']['batch'])
TEST = evaluate_gpu(WEIGHTS, DATA_YAML, DATA_ROOT, OUTPUT, 'test', EVAL_CONFIDENCE, training['arguments']['batch'])
show_table([{'split':r['split'], **{k:r[k] for k in ('precision','recall','f1','map50','map50_95')}} for r in (VALIDATION,TEST)])
for result in (VALIDATION,TEST):
    display(Image(filename=str(OUTPUT / (result['split']+'_confusion_fixed_confidence.png')), width=600))
    show_plots(result['plots_and_predictions'])
''')
    md('''## 6. Export for subsequent local inference work

Export FP32 batch-1 ONNX models at 640/512/416 for later local resolution/latency evaluation. ONNX structural checking is performed; no ONNX Runtime CPU inference or benchmark runs here. PyTorch/ONNX numerical parity, conveyor footage evaluation and configuration optimization remain local. The 640 PyTorch configuration saved below is a default handoff, not a benchmark-selected winner.
''')
    code('''EXPORTS = export_models(WEIGHTS, OUTPUT)
exports = json.loads((OUTPUT / 'onnx_exports.json').read_text())
show_table([{'input_size':size,'bytes':entry['bytes'],'sha256':entry['sha256']} for size,entry in exports.items()])
save_json(OUTPUT / 'selected_inference.json', {
    'selected':{'backend':'torch','imgsz':640,'confidence':EVAL_CONFIDENCE,'nms_iou':0.6,'path':str(WEIGHTS)},
    'status':'DEFAULT_LOCAL_HANDOFF_NOT_CPU_BENCHMARK_SELECTED',
    'note':'All conveyor evaluation, CPU benchmarking, ONNX Runtime parity and resolution optimization must be performed locally.'})
''')
    md('''## 7. Download the training result ZIP

The result archive contains trained weights/checkpoints, ONNX models, validation/test metrics and predictions, training/evaluation plots, configuration, environment and dataset provenance. It does not include dataset images or conveyor videos. Download it and return it to the local project for the remaining work. High external mAP alone does not establish local conveyor tracking readiness; local fine-tuning still requires separate approval.
''')
    code('''import csv
with (OUTPUT / 'evaluation_metrics.csv').open('w', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=['split','precision','recall','f1','map50','map50_95'])
    writer.writeheader()
    writer.writerows({k:r[k] for k in writer.fieldnames} for r in (VALIDATION,TEST))
report = f"""# Parcel detector training Colab training results

External prepared dataset only. No dataset preprocessing, local video evaluation, CPU benchmarking or local fine-tuning was performed in Colab.

Model: YOLOv8n, one parcel class, trained at 640; {training['parameters']} parameters; checkpoint {training['bytes']} bytes.

Held-out GPU test: precision {TEST['precision']:.4f}, recall {TEST['recall']:.4f}, F1 {TEST['f1']:.4f}, mAP50 {TEST['map50']:.4f}, mAP50–95 {TEST['map50_95']:.4f}.

These are external-dataset accuracy results, not conveyor-video or target-edge performance. Return this bundle to the local project for CPU/PyTorch/ONNX benchmarking, raw/stabilized video evaluation and a Multi-object tracking recommendation. No local fine-tuning was initiated.
"""
(OUTPUT / 'COLAB_RUN_REPORT.md').write_text(report, encoding='utf-8')
display(Markdown(report))
result_zip = shutil.make_archive(str(OUTPUT.parent / (RUN_ID+'_training_results')), 'zip', root_dir=OUTPUT)
print('Result ZIP:', result_zip)
print('Result ZIP bytes:', Path(result_zip).stat().st_size)
if DOWNLOAD_RESULTS_ZIP:
    from google.colab import files
    files.download(result_zip)
''')
    for k,cell in enumerate(cells): cell['id'] = f'prepared-train-{k:02d}'
    notebook = {'nbformat':4,'nbformat_minor':5,'metadata':{'accelerator':'GPU',
        'colab':{'name':'train_parcel_detector.ipynb','provenance':[]},
        'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
        'language_info':{'name':'python','version':'3.12'}},'cells':cells}
    path = ROOT/'notebooks/train_parcel_detector.ipynb'
    path.write_text(json.dumps(notebook,indent=1,ensure_ascii=False)+'\n',encoding='utf-8')
    for i,cell in enumerate(cells):
        if cell['cell_type']=='code': compile(''.join(cell['source']),f'notebook_cell_{i}','exec')
    for name,text in bundle.items(): compile(text,name,'exec')
    report = {'notebook_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'dataset_zip_sha256':package['sha256'],
              'cells':len(cells),'all_code_and_embedded_modules_compile':True,
              'approved_training_function_reused_verbatim':True,
              'dataset_download_conversion_resplitting_in_colab':False,'cpu_benchmark_in_colab':False,
              'conveyor_video_evaluation_in_colab':False,'gpu_executed_here':False,
              'embedded_files':list(bundle)}
    (ROOT/'reports/parcel_detection/prepared_notebook_validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Built prepared-ZIP-only notebook:',path)


if __name__=='__main__': build()
