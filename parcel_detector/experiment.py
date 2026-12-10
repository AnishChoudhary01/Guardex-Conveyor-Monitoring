"""Train once externally, choose inference settings on validation, export/evaluate.

Imports of neural libraries are lazy so preparation/testing needs only OpenCV.
"""
import csv
import gc
import json
import shutil
import subprocess
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from conveyor.evaluation import evaluate_frame,summarize
from conveyor.geometry import iou
from .acquire import sha256
from .inference import Detector,environment,timing_summary


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2)+'\n')


def train_external(data_yaml, output):
    import torch
    from ultralytics import YOLO
    if not torch.cuda.is_available():
        raise RuntimeError('GPU training is required here: select a Colab GPU runtime; no CPU training fallback is started.')
    output = Path(output)
    hardware = environment()
    hardware['gpu'] = torch.cuda.get_device_name(0)
    hardware['gpu_vram_bytes'] = torch.cuda.get_device_properties(0).total_memory
    save_json(output/'training_environment.json',hardware)
    (output/'pip_freeze.txt').write_text(subprocess.check_output(['python','-m','pip','freeze'],text=True))
    failures = []
    for batch in (16,8,4,2,1):
        model = YOLO('yolov8n.pt',task='detect')
        pretrained_hash = sha256('yolov8n.pt') if Path('yolov8n.pt').exists() else None
        args = dict(data=str(data_yaml),imgsz=640,epochs=50,patience=10,batch=batch,
                    optimizer='auto',seed=42,deterministic=True,device=0,workers=2,
                    project=str(output/'training'),name=f'initial_bs{batch}',exist_ok=False,
                    pretrained=True,amp=True,cache=False,plots=True,save=True,save_period=5,
                    degrees=5.,translate=.05,scale=.2,hsv_h=.01,hsv_s=.2,hsv_v=.2,
                    fliplr=0.,flipud=0.,mosaic=0.,mixup=0.,copy_paste=0.)
        start = perf_counter()
        try:
            model.train(**args)
            best = Path(model.trainer.best)
            if not best.exists(): raise RuntimeError('Training completed without best.pt')
            target = output/'weights'/'best.pt'
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(best,target)
            summary = {'status':'TRAINED_EXTERNAL_DATA_ONLY','weights':str(target),'sha256':sha256(target),
                       'bytes':target.stat().st_size,'parameters':sum(p.numel() for p in model.model.parameters()),
                       'elapsed_seconds':perf_counter()-start,'arguments':args,'oom_attempts':failures,
                       'run_directory':str(model.trainer.save_dir),'local_fine_tuning_executed':False,
                       'pretrained_weights_sha256':pretrained_hash,
                       'resolved_optimizer':type(model.trainer.optimizer).__name__}
            save_json(output/'training_summary.json',summary)
            return target,summary
        except RuntimeError as exc:
            if 'out of memory' not in str(exc).lower(): raise
            failures.append({'batch':batch,'error':'CUDA out of memory; restarted from original pretrained weights'})
            save_json(output/'oom_attempts.json',failures)
            del model
            gc.collect()
            torch.cuda.empty_cache()
    raise RuntimeError('GPU memory insufficient even at batch 1; no further training attempted')


def plot_training(output):
    import matplotlib.pyplot as plt
    output = Path(output)
    info = json.loads((output/'training_summary.json').read_text())
    path = Path(info['run_directory'])/'results.csv'
    with path.open() as f:
        rows = [{k.strip():v for k,v in r.items()} for r in csv.DictReader(f)]
    fig,axes = plt.subplots(1,3,figsize=(15,4))
    for ax,loss in zip(axes,('box_loss','cls_loss','dfl_loss')):
        for split in ('train','val'):
            key = f'{split}/{loss}'
            if key in rows[0]: ax.plot([float(r['epoch']) for r in rows],[float(r[key]) for r in rows],label=split)
        ax.set(title=loss,xlabel='Epoch',ylabel='Loss')
        ax.legend()
    fig.tight_layout()
    fig.savefig(output/'training_loss_curves.png',dpi=140)
    return fig


def read_truth(root,split):
    root = Path(root)
    result = []
    for image in sorted((root/'images'/split).glob('*')):
        frame = cv2.imread(str(image))
        if frame is None: raise ValueError(f'Corrupt image at evaluation: {image}')
        h,w = frame.shape[:2]
        objects = []
        for line in (root/'labels'/split/(image.stem+'.txt')).read_text().splitlines():
            cls,cx,cy,bw,bh = map(float,line.split())
            if cls!=0: raise ValueError('Unexpected class in prepared dataset')
            objects.append({'bbox_xyxy':[(cx-bw/2)*w,(cy-bh/2)*h,(cx+bw/2)*w,(cy+bh/2)*h],
                            'ignore':False,'appearance':'parcel'})
        result.append((image,objects))
    return result


def predictions_on_split(detector, root, split):
    rows = []
    for image,objects in read_truth(root,split):
        result = detector.predict(cv2.imread(str(image)),confidence=.001)
        rows.append({'image':image.name,'objects':objects,'boxes':result['boxes'],'scores':result['scores']})
    return rows


def score_predictions(rows, confidence):
    records = [evaluate_frame([b for b,s in zip(r['boxes'],r['scores']) if s>=confidence],r['objects'],.5) for r in rows]
    return summarize(records)


def fixed_confusion(metrics, path):
    import matplotlib.pyplot as plt
    matrix = np.array([[metrics['tp'],metrics['fn']],[metrics['fp'],np.nan]],dtype=float)
    fig,ax = plt.subplots(figsize=(5,4))
    ax.imshow(matrix,cmap='Blues')
    for (y,x),value in np.ndenumerate(matrix):
        ax.text(x,y,'N/A' if np.isnan(value) else str(int(value)),ha='center',va='center')
    ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['parcel','background'],yticklabels=['parcel','background'],
           xlabel='Prediction',ylabel='Reference',title='IoU 0.50, frozen confidence; TN undefined')
    fig.tight_layout()
    fig.savefig(path,dpi=140)
    plt.close(fig)


def official_metrics(weights, data_yaml, split, size, output, backend_name):
    import torch
    from ultralytics import YOLO
    model = YOLO(str(weights),task='detect')
    previous_threads = torch.get_num_threads()
    try:
        result = model.val(data=str(data_yaml),split=split,imgsz=size,batch=1,device='cpu',
                           conf=.001,iou=.6,rect=False,plots=True,save_json=True,
                           project=str((Path(output)/'official_validation').resolve()),name=f'{split}_{backend_name}_{size}',exist_ok=True,workers=0)
    finally:
        # select_device('cpu') resets this globally; timed inference must keep its declared budget.
        torch.set_num_threads(previous_threads)
    return {'map50':float(result.box.map50),'map50_95':float(result.box.map),
            'ultralytics_internal_precision_max_f1':float(result.box.mp),
            'ultralytics_internal_recall_max_f1':float(result.box.mr),
            'note':'Use separately computed frozen-confidence P/R/F1 for comparison; internal P/R chooses its own confidence on this split.'}


def export_models(weights, output, sizes=(640,512,416)):
    import onnx
    from ultralytics import YOLO
    output = Path(output)
    exports = {}
    for size in sizes:
        stage = output/'exports'/str(size)
        stage.mkdir(parents=True,exist_ok=True)
        local = stage/'best.pt'
        shutil.copy2(weights,local)
        path = Path(YOLO(str(local),task='detect').export(format='onnx',imgsz=size,batch=1,device='cpu',
                                                       dynamic=False,simplify=False,half=False,nms=False,opset=17))
        onnx.checker.check_model(onnx.load(str(path)))
        exports[size] = str(path)
    save_json(output/'onnx_exports.json',{str(k):{'path':v,'bytes':Path(v).stat().st_size,'sha256':sha256(v)} for k,v in exports.items()})
    return exports


def benchmark_and_select(weights, data_root, data_yaml, output, exports, fixed_confidence=None):
    output = Path(output)
    results = []
    for size in (640,512,416):
        print(f'External validation: PyTorch {size}',flush=True)
        torch_detector = Detector(weights,size,'torch')
        val_predictions = predictions_on_split(torch_detector,data_root,'val')
        if fixed_confidence is None:
            sweep = [{'confidence':round(float(c),2),**score_predictions(val_predictions,float(c))} for c in np.arange(.1,.91,.05)]
            operating = max(sweep,key=lambda r:(r['f1'],r['precision']))
            confidence = operating['confidence']
            save_json(output/f'val_confidence_sweep_{size}.json',sweep)
        else:
            confidence = float(fixed_confidence)
        map_metrics = official_metrics(weights,data_yaml,'val',size,output,'torch')
        for backend,model_path in (('torch',weights),('onnx',exports[size])):
            print(f'CPU benchmark and parity: {backend} {size}',flush=True)
            detector = torch_detector if backend=='torch' else Detector(model_path,size,'onnx')
            preds = val_predictions if backend=='torch' else predictions_on_split(detector,data_root,'val')
            metrics = score_predictions(preds,confidence)
            parity = []
            parity_unmatched,parity_boxes,max_coordinate_error,max_score_error = 0,0,0.,0.
            if backend=='onnx':
                for a,b in zip(val_predictions,preds):
                    aa = [(x,s) for x,s in zip(a['boxes'],a['scores']) if s>=confidence]
                    bb = [(x,s) for x,s in zip(b['boxes'],b['scores']) if s>=confidence]
                    parity.append(abs(len(aa)-len(bb)))
                    remaining = set(range(len(bb)))
                    parity_boxes += len(aa)
                    for box,score in aa:
                        match = max(remaining,key=lambda k:iou(box,bb[k][0]),default=None)
                        if match is None or iou(box,bb[match][0])<.98:
                            parity_unmatched += 1
                            continue
                        max_coordinate_error = max(max_coordinate_error,float(np.max(np.abs(np.array(box)-bb[match][0]))))
                        max_score_error = max(max_score_error,abs(score-bb[match][1]))
                        remaining.remove(match)
                    parity_unmatched += len(remaining)
                # Validate ONNX AP as well; no test images are used for this check.
                maps = official_metrics(model_path,data_yaml,'val',size,output,'onnx')
            else: maps = map_metrics
            full = read_truth(data_root,'val')
            subset = [full[k] for k in np.linspace(0,len(full)-1,min(50,len(full))).round().astype(int)]
            warm = cv2.imread(str(subset[0][0]))
            cv2.setNumThreads(1)
            if backend=='torch':
                detector.torch.set_num_threads(1)
                assert detector.torch.get_num_threads()==1
            for _ in range(5): detector.predict(warm,confidence)
            timings = []
            for _ in range(3):
                for path,_ in subset:
                    frame = cv2.imread(str(path))
                    timings.append(detector.predict(frame,confidence)['timing'])
            row = {'backend':backend,'imgsz':size,'confidence':confidence,'nms_iou':.6,
                   'metrics_iou50_fixed_confidence':metrics,'average_precision':maps,
                   'timing':timing_summary(timings),'timed_images':len(timings),'warmup':5,'repeats':3,
                   'timed_algorithm_threads':1,
                   'model_bytes':Path(model_path).stat().st_size,
                   'onnx_count_disagreements_vs_torch':sum(x!=0 for x in parity) if parity else None,
                   'onnx_parity':{'unmatched_boxes':parity_unmatched,'torch_boxes':parity_boxes,
                                  'max_coordinate_error_px':max_coordinate_error,'max_confidence_error':max_score_error} if backend=='onnx' else None,
                   'onnx_parity_pass':backend=='torch' or (parity_unmatched<=max(1,.01*parity_boxes) and max_coordinate_error<=1. and max_score_error<=.002),
                   'path':str(model_path)}
            results.append(row)
            save_json(output/'validation_and_cpu_benchmark.json',{'hardware':environment(),'results':results,'test_used_for_selection':False})
            print(backend,size,'F1',metrics['f1'],'compute FPS',row['timing']['detection_fps'],flush=True)
    reference = next(r for r in results if r['backend']=='torch' and r['imgsz']==640)
    min_f1 = reference['metrics_iou50_fixed_confidence']['f1']-.02
    min_ap = reference['average_precision']['map50_95']-.02
    eligible = [r for r in results if r['onnx_parity_pass'] and r['metrics_iou50_fixed_confidence']['f1']>=min_f1 and r['average_precision']['map50_95']>=min_ap]
    selected = min(eligible,key=lambda r:r['timing']['detection_ms']['mean'])
    selection = {'selected':selected,'rule':'Fastest CPU detection among validation candidates within 0.02 absolute F1 and mAP50-95 of 640 PyTorch; no test/local scores used.',
                 'status':'EXTERNAL_VALIDATION_SELECTION_NOT_LOCAL_TRACKING_READINESS','all_candidates':results}
    save_json(output/'selected_inference.json',selection)
    return selection


def final_test(selection, weights, data_root, data_yaml, output):
    selected = selection['selected']
    output = Path(output)
    marker = output/'test_evaluation_started.json'
    if marker.exists():
        frozen = json.loads(marker.read_text())
        if frozen['selection_sha256']!=sha256(output/'selected_inference.json'):
            raise RuntimeError('Test already opened under another configuration; do not tune/reselect against this test.')
        if (output/'external_test_metrics.json').exists():
            return json.loads((output/'external_test_metrics.json').read_text())
        print('Resuming the same frozen test evaluation after an incomplete run.',flush=True)
    save_json(marker,{'frozen_backend':selected['backend'],'frozen_size':selected['imgsz'],
                      'frozen_confidence':selected['confidence'],'selection_sha256':sha256(output/'selected_inference.json')})
    detector = Detector(selected['path'],selected['imgsz'],selected['backend'])
    predictions = predictions_on_split(detector,data_root,'test')
    scores = score_predictions(predictions,selected['confidence'])
    maps = official_metrics(selected['path'],data_yaml,'test',selected['imgsz'],output,selected['backend'])
    fixed_confusion(scores,output/'test_confusion_fixed_confidence.png')
    summary = {'precision':scores['precision'],'recall':scores['recall'],'f1':scores['f1'],
               'map50':maps['map50'],'map50_95':maps['map50_95'],'fixed_operating_point':selected,
               'instance_diagnostics':scores,'test_used_for_tuning':False}
    save_json(output/'external_test_metrics.json',summary)
    save_json(output/'external_test_predictions.json',predictions)
    return summary
