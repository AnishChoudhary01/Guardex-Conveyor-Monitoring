"""Check native non-square video decoding against Ultralytics, outside timed runs."""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
from conveyor.geometry import iou
from parcel_detector.acquire import sha256
from parcel_detector.experiment import save_json
from parcel_detector.inference import Detector


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=Path('reports/parcel_detection/returned_run'))
    args = parser.parse_args()
    os.environ.setdefault('YOLO_CONFIG_DIR',str(Path('artifacts/parcel_detector/runtime_cache/ultralytics').resolve()))
    os.environ.setdefault('MPLCONFIGDIR',str(Path('artifacts/parcel_detector/runtime_cache/matplotlib').resolve()))
    os.environ.setdefault('YOLO_AUTOINSTALL','false')
    path = args.run/'exports/640/best.onnx'
    manifest = json.loads((args.run/'onnx_exports.json').read_text())
    assert sha256(path)==manifest['640']['sha256']
    detector = Detector(path,640,'onnx')
    from ultralytics import YOLO
    reference = YOLO(str(path),task='detect')
    gated = {r['frame']:r for r in json.loads((args.output/'local/raw_compensated_predictions.json').read_text())}
    cap = cv2.VideoCapture('data/input.mp4')
    rows = []
    for frame_id in (60,180,300,480):
        cap.set(cv2.CAP_PROP_POS_FRAMES,frame_id); ok,frame = cap.read()
        assert ok and frame.shape[:2]==(540,960)
        ours = detector.predict(frame,.25,.6)
        result = reference.predict(frame,imgsz=640,rect=False,conf=.25,iou=.6,device='cpu',verbose=False)[0]
        boxes,scores = result.boxes.xyxy.cpu().numpy(),result.boxes.conf.cpu().numpy()
        remaining = set(range(len(boxes)))
        errors,score_errors = [],[]
        for box,score in zip(ours['boxes'],ours['scores']):
            match = max(remaining,key=lambda k:iou(box,boxes[k]),default=None)
            if match is None or iou(box,boxes[match])<.99: break
            errors.append(float(np.abs(np.array(box)-boxes[match]).max()))
            score_errors.append(abs(score-float(scores[match])))
            remaining.remove(match)
        passed = (len(errors)==len(ours['boxes'])==len(boxes) and max(errors,default=0)<=1.
                  and max(score_errors,default=0)<=.002)
        rows.append({'frame':frame_id,'passed':passed,'max_coordinate_error_px':max(errors,default=0),
            'max_score_error':max(score_errors,default=0),'before_roi':ours['boxes'],'scores_before_roi':ours['scores'],
            'ultralytics_boxes':boxes.tolist(),'after_roi':gated[frame_id]['boxes'],
            'ultralytics_scores':scores.tolist(),'input_shape':list(frame.shape)})
    cap.release()
    data = {'passed':all(r['passed'] for r in rows),'confidence':.25,'nms_iou':.6,
        'note':'Native 960x540 frames, identical square 640 letterbox. Untimed post-run check; no model/threshold changes.',
        'results':rows}
    save_json(args.output/'native_geometry_parity.json',data)
    print(json.dumps({'passed':data['passed'],'frames':[{'frame':r['frame'],'before_roi_count':len(r['before_roi']),
        'after_roi_count':len(r['after_roi']),'coordinate_error_px':r['max_coordinate_error_px']} for r in rows]},indent=2))
    if not data['passed']: raise SystemExit('Geometry parity failed; investigate before interpreting local accuracy.')


if __name__=='__main__': main()
