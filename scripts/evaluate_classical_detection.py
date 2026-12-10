"""Reproducible tuning, final evaluation, performance runs, and detection video."""
import argparse
import copy
import ctypes
import hashlib
import json
import os
import platform
import sys
from pathlib import Path
from time import perf_counter,process_time

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from conveyor.detection import METHODS
from conveyor.evaluation import evaluate_frame,summarize
from conveyor.geometry import polygon_mask
from conveyor.pipeline import DetectionPipeline


def hardware():
    cpu = platform.processor()
    if sys.platform=='win32':
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
            cpu = winreg.QueryValueEx(key,'ProcessorNameString')[0]
        memory = ctypes.create_string_buffer(64)
        ctypes.cast(memory,ctypes.POINTER(ctypes.c_ulong))[0] = 64
        ram = int.from_bytes(memory.raw[8:16],'little') if ctypes.windll.kernel32.GlobalMemoryStatusEx(memory) else None
    else:
        ram = None
    return {'os':platform.platform(),'cpu':cpu,'logical_cpus':os.cpu_count(),'physical_ram_bytes':ram,
            'python':platform.python_version(),'opencv':cv2.__version__,'numpy':np.__version__,
            'opencv_threads':cv2.getNumThreads(),'hardware_type':'host Windows CPU; not an edge-device benchmark'}


def belt_appearance(config):
    sample = config['roi']['belt_appearance_sample']
    cap = cv2.VideoCapture(config['input'])
    cap.set(cv2.CAP_PROP_POS_FRAMES,sample['frame'])
    ok,frame = cap.read()
    cap.release()
    if not ok:
        raise ValueError('Cannot read tuning belt-appearance sample')
    mask = polygon_mask(frame.shape,[sample['polygon']])
    values = cv2.cvtColor(frame,cv2.COLOR_BGR2LAB)[mask>0]
    return np.median(values,axis=0).tolist()


def stats(values):
    return {'mean':float(np.mean(values)),'median':float(np.median(values)),
            'p95':float(np.percentile(values,95)),'max':float(np.max(values))} if values else None


def draw_boxes(image,boxes,color,text=None):
    for box in boxes:
        x1,y1,x2,y2 = map(round,box)
        cv2.rectangle(image,(x1,y1),(x2,y2),color,2)
        if text:
            cv2.putText(image,text,(x1+3,max(40,y1-3)),cv2.FONT_HERSHEY_SIMPLEX,.45,color,1)
    return image


def run(config,method,lab,labels,limit=None,diagnostics=False,save_visuals=False,output=None):
    cap = cv2.VideoCapture(config['input'])
    ok,first = cap.read()
    if not ok:
        raise ValueError('Cannot open video')
    fps = cap.get(cv2.CAP_PROP_FPS)
    pipeline = DetectionPipeline(first,config,'mog2' if method=='mog2_unstabilized' else method,lab)
    cap.set(cv2.CAP_PROP_POS_FRAMES,0)
    records,drifts,timings,invalid,read_times = [],[],[],0,[]
    samples = {}
    count = 0
    writer = None
    if output:
        writer = cv2.VideoWriter(str(output),cv2.VideoWriter_fourcc(*'mp4v'),fps,(960,540))
        if not writer.isOpened():
            raise RuntimeError('Cannot create output video')
    cpu_start,wall_start = process_time(),perf_counter()
    while limit is None or count<limit:
        read_start = perf_counter()
        ok,frame = cap.read()
        if not ok:
            break
        read_ms = 1000*(perf_counter()-read_start)
        result = pipeline.process(frame,diagnostics and count%15==0,method!='mog2_unstabilized')
        if count>=config['benchmark_warmup_frames']:
            timings.append(result['timing'])
            read_times.append(read_ms)
        invalid += not result['fit_valid']
        if result['drift']:
            drifts.append({'frame':count,**result['drift']})
        if count in labels:
            record = evaluate_frame(result['boxes'],labels[count]['objects'],config['evaluation']['iou_threshold'],
                                    config['evaluation']['ignore_prediction_coverage'])
            records.append({'frame':count,'split':labels[count]['split'],'predictions':result['boxes'],**record})
            if save_visuals:
                tile = draw_boxes(frame.copy(),[o['bbox_xyxy'] for o in labels[count]['objects'] if not o['ignore']],(0,255,0))
                draw_boxes(tile,result['boxes'],(0,0,255))
                cv2.putText(tile,f'{method} frame {count} | green label / red detection',(10,30),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,255,255),2)
                cv2.imwrite(str(Path('reports/classical_detection/comparisons')/f'{method}_{count:05d}.jpg'),tile)
                if count in (60,165,300,480):
                    samples[count] = cv2.resize(tile,(480,270))
        if diagnostics and save_visuals and count in (0,180,360,600):
            small = result['small']
            inverse = cv2.invertAffineTransform(result['matrix'])
            # Full small-frame warp is for the offline visual comparison only.
            fixed = cv2.warpAffine(small,inverse,(small.shape[1],small.shape[0]))
            ref = pipeline.stabilizer.reference
            original = cv2.addWeighted(cv2.cvtColor(ref,cv2.COLOR_GRAY2BGR),.5,small,.5,0)
            aligned = cv2.addWeighted(cv2.cvtColor(ref,cv2.COLOR_GRAY2BGR),.5,fixed,.5,0)
            for tile,title in ((original,'Reference / raw'),(aligned,'Reference / compensated')):
                cv2.putText(tile,f'{title} f{count}',(10,25),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,255,255),2)
            cv2.imwrite(f'reports/classical_detection/stabilization_{count:05d}.jpg',np.hstack([original,aligned]))
        if writer:
            annotated = draw_boxes(frame.copy(),result['boxes'],(0,220,255),'parcel proposal')
            cv2.rectangle(annotated,(0,0),(960,68),(20,20,20),-1)
            cv2.putText(annotated,f'Classical detection: {method} | frame {count} | fit {"OK" if result["fit_valid"] else "UNAVAILABLE"}',(12,26),cv2.FONT_HERSHEY_SIMPLEX,.63,(255,255,255),1)
            cv2.putText(annotated,'Detection proposals only | known misses and merges | no tracking/count/speed',(12,54),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,220,255),1)
            writer.write(annotated)
        count += 1
    cpu_seconds,wall_seconds = process_time()-cpu_start,perf_counter()-wall_start
    cap.release()
    if writer:
        writer.release()
    metrics = {split:summarize([r for r in records if r['split']==split]) for split in ('tune','evaluation','guard')}
    timing = {k:stats([t[k] for t in timings]) for k in timings[0]} if timings else {}
    if timing:
        timing['compute_fps'] = 1000/timing['compute_ms']['mean']
        end_to_end = [t['compute_ms']+r for t,r in zip(timings,read_times)]
        timing['decode_compute_ms'] = stats(end_to_end)
        timing['decode_compute_fps'] = 1000/np.mean(end_to_end)
    return {'method':method,'frames':count,'invalid_camera_fits':invalid,'metrics':metrics,'timing':timing,
            'drift_samples':drifts,'frame_results':records,'wall_seconds_including_diagnostics_and_io':wall_seconds,
            'cpu_seconds_including_diagnostics_and_io':cpu_seconds},samples


def tune(config,lab,labels,root):
    # No later evaluation frames are processed by the tuning runs.
    candidates = []
    for model in ('translation','similarity'):
        cfg = copy.deepcopy(config)
        cfg['stabilization']['model'] = model
        result,_ = run(cfg,'appearance',lab,labels,181,True)
        drift = result['drift_samples']
        candidates.append({'model':model,'invalid_fits':result['invalid_camera_fits'],
                           'residual_px':stats([r[model+'_residual_px'] for r in drift]),
                           'before_px':stats([r['before_px'] for r in drift])})
    adequate = [c for c in candidates if c['residual_px'] and c['residual_px']['p95']<1.5 and c['invalid_fits']<3]
    model = adequate[0]['model'] if adequate else min(candidates,key=lambda c:c['residual_px']['p95'] if c['residual_px'] else float('inf'))['model']
    chosen = copy.deepcopy(config)
    chosen['stabilization']['model'] = model
    search = []
    for distance in (18,25,32):
        cfg = copy.deepcopy(chosen)
        cfg['detection']['appearance_distance'] = distance
        result,_ = run(cfg,'appearance',lab,labels,181)
        search.append({'appearance_distance':distance,**result['metrics']['tune']})
    chosen['detection']['appearance_distance'] = max(search,key=lambda r:r['f1'])['appearance_distance']
    chosen['reference_template_path'] = str(root/'reference_template.npz')
    # An offline, frozen appearance model; only the early tuning segment is used.
    cap = cv2.VideoCapture(chosen['input'])
    _,first = cap.read()
    maker = DetectionPipeline(first,chosen,'appearance',lab)
    cap.set(1,0)
    templates = []
    for index in range(181):
        ok,frame = cap.read()
        if not ok:
            raise ValueError('Reference calibration decode failed')
        if index%10==0:
            result = maker.process(frame)
            templates.append(cv2.cvtColor(result['crop'],cv2.COLOR_BGR2LAB))
    cap.release()
    reference = np.median(templates,axis=0).astype(np.uint8)
    np.savez_compressed(chosen['reference_template_path'],lab=reference)
    cv2.imwrite(str(root/'reference_template.jpg'),cv2.cvtColor(reference,cv2.COLOR_LAB2BGR))
    reference_search = []
    for distance in (20,35,50):
        cfg = copy.deepcopy(chosen)
        cfg['detection']['reference_distance'] = distance
        result,_ = run(cfg,'reference',lab,labels,181)
        reference_search.append({'reference_distance':distance,**result['metrics']['tune']})
    chosen['detection']['reference_distance'] = max(reference_search,key=lambda r:r['f1'])['reference_distance']
    methods = []
    for method in (*METHODS,'mog2_unstabilized'):
        result,_ = run(chosen,method,lab,labels,181)
        methods.append({'method':method,**result['metrics']['tune']})
    selected = max(methods,key=lambda r:r['f1'])['method']
    # Prefer the compensated candidate for deliverable if an uncompensated baseline wins.
    if selected=='mog2_unstabilized':
        selected = max((r for r in methods if r['method']!='mog2_unstabilized'),key=lambda r:r['f1'])['method']
    chosen['selected_method'] = selected
    chosen['belt_lab_from_tuning_sample'] = lab
    chosen['config_frozen_before_evaluation'] = True
    (root/'selected_config.json').write_text(json.dumps(chosen,indent=2)+'\n')
    (root/'tuning_results.json').write_text(json.dumps({'stabilization_models':candidates,'appearance_search':search,'reference_search':reference_search,'reference_calibration_frames':list(range(0,181,10)),'method_selection':methods},indent=2)+'\n')
    print(json.dumps({'stabilization':candidates,'appearance_search':search,'method_selection':methods,'selected':selected},indent=2))


def stop_probe(config,method,lab):
    cap = cv2.VideoCapture(config['input'])
    _,first = cap.read()
    pipeline = DetectionPipeline(first,config,method,lab)
    cap.set(1,0)
    snapshot = None
    for _ in range(301):
        ok,frame = cap.read()
        if not ok:
            raise ValueError('Stop-probe source frame unavailable')
        result = pipeline.process(frame)
        snapshot = frame
    counts = []
    for _ in range(240):
        result = pipeline.process(snapshot)
        counts.append(len(result['boxes']))
    cap.release()
    return {'source_frame':300,'synthetic_repeated_frames':240,'first_repeated_count':counts[0],
            'last_repeated_count':counts[-1],'minimum_count':min(counts),'maximum_count':max(counts),
            'note':'Synthetic frozen-image check only; proposal persistence is not stationary-parcel recall or a real belt-stop test.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['tune','evaluate','benchmark','demo'])
    parser.add_argument('--config',type=Path,default=Path('config/classical_detection.json'))
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    cv2.setNumThreads(config['opencv_threads'])
    cv2.setRNGSeed(42)
    root = Path('reports/classical_detection')
    (root/'comparisons').mkdir(parents=True,exist_ok=True)
    annotations_path = Path('data/annotations/conveyor/annotations.json')
    annotations = json.loads(annotations_path.read_text())
    labels = {r['frame']:r for r in annotations['frames']}
    lab = config.get('belt_lab_from_tuning_sample') or belt_appearance(config)
    if args.mode=='tune':
        tune(config,lab,labels,root)
        return
    if 'selected_method' not in config:
        raise ValueError('Use --config reports/classical_detection/selected_config.json after tuning')
    if args.mode=='evaluate':
        results,all_samples = [],{}
        for method in (*METHODS,'mog2_unstabilized'):
            result,samples = run(config,method,lab,labels,diagnostics=method==config['selected_method'],save_visuals=True)
            results.append(result)
            all_samples[method] = samples
            print(method,json.dumps(result['metrics']['evaluation']),flush=True)
        for frame in (60,165,300,480):
            tiles = [all_samples[m][frame] for m in (*METHODS,'mog2_unstabilized')]
            cv2.imwrite(str(root/f'comparison_{frame:05d}.jpg'),np.vstack([np.hstack(tiles[k:k+2]) for k in (0,2,4,6)]))
        payload = {'annotation_sha256':hashlib.sha256(annotations_path.read_bytes()).hexdigest(),
                   'selected_config_sha256':hashlib.sha256(args.config.read_bytes()).hexdigest(),
                   'hardware':hardware(),'methods':results,
                   'synthetic_stop_probes':{m:stop_probe(config,m,lab) for m in ('mog2','appearance','reference','fusion')},
                   'evaluation_notes':'All operating points frozen using tuning segment. Offline diagnostics and image writes affect these runs; use separate benchmark.json for performance.'}
        (root/'evaluation.json').write_text(json.dumps(payload,indent=2)+'\n')
    elif args.mode=='benchmark':
        results = {}
        for method in (*METHODS,'mog2_unstabilized'):
            repeats = []
            # Repeat the chosen deliverable for variability; one full replay per
            # comparison baseline keeps the CPU-cost study proportionate.
            repetitions = config['benchmark_repeats'] if method==config['selected_method'] else 1
            for _ in range(repetitions):
                result,_ = run(config,method,lab,{})
                repeats.append({k:v for k,v in result.items() if k not in ('frame_results','metrics','drift_samples')})
            results[method] = repeats
            print(method,[round(r['timing']['compute_ms']['mean'],2) for r in repeats],flush=True)
        (root/'benchmark.json').write_text(json.dumps({'hardware':hardware(),'methods':results,
            'notes':'Sequential file decode plus resize/background estimation/cropped warp/detection; excludes initialization, first 20 frames, held-out diagnostics, overlays and encoding. Three runs of the chosen method, one full replay of each baseline; desktop host only.'},indent=2)+'\n')
    else:
        result,_ = run(config,config['selected_method'],lab,{},output=root/'detection_only.mp4')
        check = cv2.VideoCapture(str(root/'detection_only.mp4'))
        decoded = 0
        while check.read()[0]:
            decoded += 1
        check.release()
        if decoded!=result['frames']:
            raise RuntimeError(f'Output decode mismatch: {decoded} vs {result["frames"]}')
        (root/'demo_validation.json').write_text(json.dumps({'frames_written':result['frames'],'frames_decoded':decoded,'method':config['selected_method'],
            'wall_seconds_with_overlays_and_encoding':result['wall_seconds_including_diagnostics_and_io'],
            'cpu_seconds_with_overlays_and_encoding':result['cpu_seconds_including_diagnostics_and_io'],
            'output_fps':result['frames']/result['wall_seconds_including_diagnostics_and_io'],
            'timing':result['timing']},indent=2)+'\n')
        print('Saved and decoded',decoded,'detection-only frames')


if __name__=='__main__':
    main()
