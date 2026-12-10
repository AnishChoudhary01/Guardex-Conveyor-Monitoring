"""GPU-only external dataset evaluation from already prepared YOLO labels."""
import json
from pathlib import Path
from uuid import uuid4

from conveyor.evaluation import evaluate_frame,summarize
from .experiment import save_json,fixed_confusion
from .portable import sha256


def saved_prediction_scores(root, split, prediction_dir, confidence):
    """Read validator predictions; no second inference or dataset preprocessing."""
    root,prediction_dir = Path(root),Path(prediction_dir)
    source = json.loads((root/'provenance/source_instance_manifest.json').read_text())
    records = []
    for image in source:
        if image['split']!=split: continue
        w,h = image['width'],image['height']
        truth = []
        label = root/'labels'/split/(image['stem']+'.txt')
        for line in label.read_text().splitlines():
            cls,cx,cy,bw,bh = map(float,line.split())
            truth.append({'bbox_xyxy':[(cx-bw/2)*w,(cy-bh/2)*h,(cx+bw/2)*w,(cy+bh/2)*h],
                          'ignore':False,'appearance':'parcel'})
        boxes = []
        predicted = prediction_dir/(image['stem']+'.txt')
        if predicted.exists():
            for line in predicted.read_text().splitlines():
                values = list(map(float,line.split()))
                if len(values)!=6 or values[0]!=0:
                    raise ValueError('Expected single-class YOLO prediction TXT with confidence')
                _,cx,cy,bw,bh,score = values
                if score>=confidence:
                    boxes.append([(cx-bw/2)*w,(cy-bh/2)*h,(cx+bw/2)*w,(cy+bh/2)*h])
        records.append(evaluate_frame(boxes,truth,.5))
    return summarize(records)


def evaluate_gpu(weights, data_yaml, dataset_root, output, split, confidence=.25, batch=16):
    import torch
    from ultralytics import YOLO
    if not torch.cuda.is_available(): raise RuntimeError('Select a Colab GPU runtime before evaluation')
    if split not in ('val','test'): raise ValueError('Only validation/test evaluation is supported')
    output = Path(output)
    output.mkdir(parents=True,exist_ok=True)
    frozen = {'weights_sha256':sha256(weights),'imgsz':640,'confidence':confidence,'nms_iou':.6,
              'dataset_integrity_manifest_sha256':json.loads((output/'dataset_transfer_verification.json').read_text())['integrity_manifest_sha256']}
    if split=='test':
        lock = output/'held_out_test_lock.json'
        if lock.exists() and json.loads(lock.read_text())!=frozen:
            raise RuntimeError('The held-out test has already been opened under a different configuration')
        save_json(lock,frozen)
    destination = output/f'{split}_metrics.json'
    if destination.exists():
        prior = json.loads(destination.read_text())
        if prior['frozen_configuration']!=frozen: raise ValueError('Existing evaluation belongs to another configuration')
        return prior
    # Unique output directory prevents TXT append duplication after an interrupted evaluation.
    name = f'{split}_640_{uuid4().hex[:8]}'
    folder = output/'gpu_evaluation'/name
    model = YOLO(str(weights),task='detect')
    if model.names!={0:'parcel'}: raise ValueError('Expected the trained single-class parcel model')
    metrics = model.val(data=str(data_yaml),split=split,imgsz=640,batch=batch,device=0,workers=2,
                        conf=.001,iou=.6,rect=False,plots=True,save_txt=True,save_conf=True,
                        project=str(output/'gpu_evaluation'),name=name,exist_ok=True)
    counts = saved_prediction_scores(dataset_root,split,folder/'labels',confidence)
    fixed_confusion(counts,output/f'{split}_confusion_fixed_confidence.png')
    result = {'split':split,'device':'GPU','precision':counts['precision'],'recall':counts['recall'],
              'f1':counts['f1'],'map50':float(metrics.box.map50),'map50_95':float(metrics.box.map),
              'instance_counts_iou50':counts,'frozen_configuration':frozen,'plots_and_predictions':str(folder),
              'note':'P/R/F1 at predeclared confidence 0.25 and IoU 0.50; mAP/PR curves use confidence-ranked official GPU validation. No test tuning or CPU benchmarking.'}
    save_json(destination,result)
    return result
