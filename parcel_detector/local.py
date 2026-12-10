"""Detection-only conveyor evaluation with the preserved camera estimator."""
import copy
import csv
import json
import shutil
import subprocess
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from conveyor.evaluation import evaluate_frame,summarize
from conveyor.geometry import polygon_mask,transform_boxes
from conveyor.stabilization import BackgroundStabilizer
from .experiment import save_json
from .acquire import sha256
from .inference import Detector,environment,timing_summary


def reference_annotations(path, object_reviews=None, frame_reviews=None):
    """Only signed, complete frame reviews can become verified evaluation labels."""
    source = json.loads(Path(path).read_text())
    data = copy.deepcopy(source)
    verified = []
    if object_reviews and frame_reviews:
        with Path(object_reviews).open(encoding='utf-8-sig',newline='') as f:
            objects = {(int(r['frame']),int(r['object_index'])):r for r in csv.DictReader(f)}
        with Path(frame_reviews).open(encoding='utf-8-sig',newline='') as f:
            frames = {int(r['frame']):r for r in csv.DictReader(f)}
        for frame in data['frames']:
            frame_id = frame['frame']
            review = frames.get(frame_id,{})
            signed = review.get('decision','').upper() in ('ACCEPT','COMPLETE') and review.get('reviewer') and review.get('reviewed_at')
            if not signed: continue
            updated = []
            complete = True
            for k,obj in enumerate(frame['objects']):
                row = objects.get((frame_id,k),{})
                decision = row.get('decision','').upper()
                if row.get('bbox_xyxy') and json.loads(row['bbox_xyxy'])!=obj['bbox_xyxy']:
                    raise ValueError('Review ledger does not match this source annotation version')
                if not row.get('reviewer') or not row.get('reviewed_at'):
                    complete = False; break
                if decision=='REMOVE': continue
                if decision=='CORRECT':
                    box = json.loads(row['corrected_bbox_xyxy'])
                    if len(box)!=4 or not all(np.isfinite(box)) or not (0<=box[0]<box[2]<=960 and 0<=box[1]<box[3]<=540):
                        raise ValueError('Invalid human-corrected local bbox')
                    obj['bbox_xyxy'],obj['ignore'] = box,False
                elif decision=='ACCEPT_IGNORE' and obj['ignore']:
                    pass
                elif decision=='ACCEPT' and not obj['ignore']:
                    pass
                else:
                    complete = False; break
                obj['occlusion_level'] = row.get('occlusion_level','UNKNOWN').upper()
                obj['touching'] = row.get('touching','UNKNOWN').upper()
                updated.append(obj)
            if complete:
                additions = json.loads(review.get('missing_parcels_xyxy') or '[]')
                for box in additions:
                    if len(box)!=4 or not (0<=box[0]<box[2]<=960 and 0<=box[1]<box[3]<=540):
                        raise ValueError('Invalid added local parcel bbox')
                    updated.append({'bbox_xyxy':box,'ignore':False,'appearance':'human_added_parcel',
                                    'occlusion_level':'UNKNOWN','touching':'UNKNOWN'})
                frame['objects'] = updated
                verified.append(frame_id)
    status = 'HUMAN_VERIFIED' if len(verified)==len(data['frames']) else 'PROVISIONAL_UNVERIFIED_OR_INCOMPLETE'
    return {r['frame']:r for r in data['frames']}, {'status':status,'verified_frames':verified,'source_annotations_sha256':sha256(path),
             'total_frames':len(data['frames']),'legacy_exposed_recording':True,
             'note':'No reviewer-signed complete frame is assumed verified. Partial review does not turn the aggregate into ground truth.'}


class FrameAdapter:
    def __init__(self, first, config):
        self.config = config
        cv2.setRNGSeed(42)
        self.h,self.w = first.shape[:2]
        if [self.w,self.h]!=config['reference_size']:
            raise ValueError('Video dimensions do not match preserved stabilization configuration')
        self.scale = config['processing_width']/self.w
        self.size = (config['processing_width'],round(self.h*self.scale))
        self.stabilizer = BackgroundStabilizer(cv2.resize(first,self.size,interpolation=cv2.INTER_AREA),config['stabilization'],self.scale)
        polygon = np.asarray(config['roi']['parcel_polygon'])*self.scale
        self.offset = (0,max(0,int(polygon[:,1].min())-2))
        self.crop_size = (self.size[0],min(self.size[1],int(polygon[:,1].max())+3)-self.offset[1])
        self.belt = polygon_mask((self.size[1],self.size[0]),[config['roi']['belt_polygon']],self.scale)

    def process(self, frame, detector, mode, confidence):
        start = perf_counter()
        small = cv2.resize(frame,self.size,interpolation=cv2.INTER_AREA)
        matrix,quality = self.stabilizer.update(small)
        inverse = cv2.invertAffineTransform(matrix)
        camera_done = perf_counter()
        if mode=='raw_compensated':
            image = frame
        elif mode=='stabilized':
            warp = inverse.copy()
            warp[:,2] -= self.offset
            image = cv2.warpAffine(small,warp,self.crop_size)
        else: raise ValueError(mode)
        warp_done = perf_counter()
        result = detector.predict(image,confidence)
        if mode=='stabilized':
            raw_boxes = transform_boxes(result['boxes'],matrix,self.scale,self.offset,(self.w,self.h))
        else: raw_boxes = result['boxes']
        reference_boxes = transform_boxes((np.array(raw_boxes)*self.scale).tolist(),inverse) if raw_boxes else []
        keep = []
        for k,box in enumerate(reference_boxes):
            x,y = round((box[0]+box[2])/2),round(box[3]-2)
            if 0<=x<self.size[0] and 0<=y<self.size[1] and self.belt[y,x]: keep.append(k)
        valid = quality['valid']
        boxes = [raw_boxes[k] for k in keep] if valid else []
        scores = [result['scores'][k] for k in keep] if valid else []
        end = perf_counter()
        return {'boxes':boxes,'scores':scores,'fit_valid':valid,'timing':{
            'camera_resize_estimation_ms':1000*(camera_done-start),'warp_ms':1000*(warp_done-camera_done),
            **result['timing'],'pipeline_ms':1000*(end-start)}}


def local_scores(rows, labels, verification):
    result = {}
    for split in ('tune','guard','evaluation'):
        selected = [r for r in rows if r['frame'] in labels and labels[r['frame']]['split']==split]
        scored = [evaluate_frame(r['boxes'],labels[r['frame']]['objects']) for r in selected]
        metric = summarize(scored)
        metric['label_status'] = verification['status']
        metric['interpretation'] = 'Legacy exposed local recording; provisional unless independently signed labels are complete.'
        result[split] = metric
    strata = {}
    verified_ids = set(verification['verified_frames'])
    for attribute,values in [('occlusion_level',('NONE','MILD','MODERATE','HEAVY')),('touching',('YES','NO'))]:
        for value in values:
            matched,total = 0,0
            for row in rows:
                if row['frame'] not in verified_ids: continue
                truth = [o for o in labels[row['frame']]['objects'] if not o['ignore']]
                score = evaluate_frame(row['boxes'],labels[row['frame']]['objects'])
                matched_ids = {p[1] for p in score['matched_pairs']}
                for k,obj in enumerate(truth):
                    if obj.get(attribute)==value:
                        total += 1
                        matched += k in matched_ids
            strata[f'{attribute}_{value}'] = {'matched':matched,'instances':total,'recall':matched/total if total else None,
                                              'note':'Only complete reviewer-signed frames; unknown attributes excluded.'}
    return {'by_legacy_split':result,'verified_occlusion_and_touching_recall':strata}


def benchmark_pipelines(video, config, candidates, output, frames=100):
    results = []
    for candidate in candidates:
        detector = Detector(candidate['path'],candidate['imgsz'],candidate['backend'])
        cap = cv2.VideoCapture(str(video))
        ok,first = cap.read()
        if not ok: raise ValueError('Cannot open local video for pipeline benchmark')
        adapter = FrameAdapter(first,config)
        for _ in range(5): detector.predict(first,candidate['confidence'])
        cap.set(cv2.CAP_PROP_POS_FRAMES,0)
        timings,decode_times = [],[]
        for index in range(frames):
            t = perf_counter(); ok,frame = cap.read(); decode_ms = 1000*(perf_counter()-t)
            if not ok: break
            result = adapter.process(frame,detector,'raw_compensated',candidate['confidence'])
            if index>=10:
                timings.append(result['timing']); decode_times.append(decode_ms)
        cap.release()
        summary = timing_summary(timings)
        if timings:
            summary['pipeline_fps'] = 1000/summary['pipeline_ms']['mean']
            summary['decode_plus_pipeline_ms_mean'] = float(np.mean([t['pipeline_ms']+d for t,d in zip(timings,decode_times)]))
            summary['decode_plus_pipeline_fps'] = 1000/summary['decode_plus_pipeline_ms_mean']
        results.append({'backend':candidate['backend'],'imgsz':candidate['imgsz'],'mode':'raw_compensated',
                        'timed_frames':len(timings),'timing':summary,'repeats':1,'warmup_frames':10,
                        'note':'Sequential 100-frame pipeline cost sample. No overlay/encoding. Accuracy/resolution choices use external validation only.'})
        save_json(Path(output)/'local_pipeline_benchmark.json',{'hardware':environment(),'results':results})
    return results


def browser_video(path):
    """H.264/yuv420p for browser playback; MP4V alone is not HTML5 portable."""
    binary = shutil.which('ffmpeg')
    if not binary:
        import imageio_ffmpeg
        binary = imageio_ffmpeg.get_ffmpeg_exe()
    path = Path(path)
    target = path.with_name(path.stem+'_h264.mp4')
    subprocess.run([binary,'-y','-i',str(path),'-c:v','libx264','-preset','veryfast','-crf','23',
                    '-pix_fmt','yuv420p','-movflags','+faststart','-an',str(target)],
                   check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    return target


def evaluate_video(video, config, candidate, labels, verification, output, browser_encode=False):
    output = Path(output)
    output.mkdir(parents=True,exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    ok,first = cap.read()
    cap.release()
    if not ok: raise ValueError('Cannot read local video')
    summaries = []
    for mode in ('raw_compensated','stabilized'):
        detector = Detector(candidate['path'],candidate['imgsz'],candidate['backend'])
        adapter = FrameAdapter(first,config)
        for _ in range(5): detector.predict(first,candidate['confidence'])
        cap = cv2.VideoCapture(str(video))
        destination = output/f'{mode}_detection.mp4'
        writer = cv2.VideoWriter(str(destination),cv2.VideoWriter_fourcc(*'mp4v'),fps,(first.shape[1],first.shape[0]))
        if not writer.isOpened(): raise RuntimeError('Output video writer unavailable')
        index,invalid,rows,timings = 0,0,[],[]
        start = perf_counter()
        while True:
            begin = perf_counter(); ok,frame = cap.read(); decode_ms = 1000*(perf_counter()-begin)
            if not ok: break
            result = adapter.process(frame,detector,mode,candidate['confidence'])
            if index>=20:
                timings.append({**result['timing'],'decode_plus_pipeline_ms':decode_ms+result['timing']['pipeline_ms']})
            invalid += not result['fit_valid']
            if index in labels: rows.append({'frame':index,'boxes':result['boxes'],'scores':result['scores']})
            annotated = frame.copy()
            for box,score in zip(result['boxes'],result['scores']):
                x1,y1,x2,y2 = map(round,box)
                cv2.rectangle(annotated,(x1,y1),(x2,y2),(0,230,255),2)
                cv2.putText(annotated,f'parcel {score:.2f}',(x1,max(70,y1-3)),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,230,255),1)
            cv2.rectangle(annotated,(0,0),(first.shape[1],60),(15,15,15),-1)
            cv2.putText(annotated,f'YOLOv8n | {mode} | {candidate["backend"]} {candidate["imgsz"]} | frame {index}',(10,24),cv2.FONT_HERSHEY_SIMPLEX,.58,(255,255,255),1)
            cv2.putText(annotated,f'Detection only | local labels: {verification["status"]}',(10,49),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,230,255),1)
            writer.write(annotated)
            if index in (60,180,300,480): cv2.imwrite(str(output/f'{mode}_{index:05d}.jpg'),annotated)
            index += 1
        cap.release(); writer.release()
        elapsed = perf_counter()-start
        check = cv2.VideoCapture(str(destination)); decoded = 0
        while check.read()[0]: decoded += 1
        check.release()
        if decoded!=index: raise RuntimeError('Saved video frame count mismatch')
        browser_path,transcode_seconds = None,None
        if browser_encode:
            transcode_start = perf_counter()
            browser_path = browser_video(destination)
            transcode_seconds = perf_counter()-transcode_start
            check = cv2.VideoCapture(str(browser_path)); browser_frames = 0
            while check.read()[0]: browser_frames += 1
            check.release()
            if browser_frames!=index: raise RuntimeError('Browser video frame count mismatch')
        timing = timing_summary(timings)
        timing['pipeline_fps'] = 1000/timing['pipeline_ms']['mean']
        timing['decode_plus_pipeline_fps'] = 1000/timing['decode_plus_pipeline_ms']['mean']
        summary = {'mode':mode,'configuration':candidate,'label_verification':verification,'metrics':local_scores(rows,labels,verification),'source_fps':fps,
                   'frames':index,'frames_decoded_from_output':decoded,'invalid_camera_fits':invalid,'timing':timing,
                   'export_wall_seconds':elapsed,'export_fps':index/elapsed,'video':str(destination),
                   'browser_video':str(browser_path) if browser_path else None,'browser_transcode_seconds':transcode_seconds,
                   'test_status':'Previously exposed legacy local benchmark, not an unseen test','local_fine_tuning_executed':False}
        summaries.append(summary)
        save_json(output/f'{mode}_predictions.json',rows)
        save_json(output/'local_evaluation.json',{'hardware':environment(),'results':summaries})
    return summaries


def rescore_classical(cache, labels, verification, output):
    data = json.loads(Path(cache).read_text())
    results = []
    for method in data['methods']:
        rows = [{'frame':r['frame'],'boxes':r['predictions']} for r in method['frame_results']]
        results.append({'method':method['method'],'metrics':local_scores(rows,labels,verification),
                        'timing':'Use preserved original timing only on its recorded Windows hardware; no cross-host speed-up claim.'})
    save_json(Path(output)/'classical_rescored_same_labels.json',{'label_verification':verification,'results':results})
    return results
