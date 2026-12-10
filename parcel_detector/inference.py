"""Identical CPU letterbox/NMS for PyTorch and ONNX YOLOv8n detection."""
import importlib.metadata
import ast
import json
import os
import platform
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np


def environment():
    versions = {}
    for package in ('torch','ultralytics','onnx','onnxruntime','numpy','opencv-python','imageio-ffmpeg'):
        try: versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError: versions[package] = None
    return {'os':platform.platform(),'cpu':platform.processor(),'logical_cpus':os.cpu_count(),
            'packages':versions,'benchmark_device':'CPU, actual host; not an edge-device measurement',
            'algorithm_threads':1}


def letterbox(image, size):
    h,w = image.shape[:2]
    gain = min(size/w,size/h)
    nw,nh = round(w*gain),round(h*gain)
    left,top = round((size-nw)/2-.1),round((size-nh)/2-.1)
    right,bottom = size-nw-left,size-nh-top
    resized = cv2.resize(image,(nw,nh),interpolation=cv2.INTER_LINEAR)
    padded = cv2.copyMakeBorder(resized,top,bottom,left,right,cv2.BORDER_CONSTANT,value=(114,114,114))
    blob = np.ascontiguousarray(padded[:,:,::-1].transpose(2,0,1)[None],dtype=np.float32)/255.
    return blob,gain,(left,top)


def decode(output, original_shape, gain, pad, confidence=.25, nms_iou=.6, max_det=300):
    predictions = np.asarray(output)
    if predictions.ndim!=3 or predictions.shape[0]!=1:
        raise ValueError(f'Unexpected detector output shape {predictions.shape}')
    if predictions.shape[1]==5:
        predictions = predictions[0].T
    elif predictions.shape[2]==5:
        predictions = predictions[0]
    else:
        raise ValueError('Expected raw YOLOv8 single-class [1,5,N] output, no embedded NMS')
    predictions = predictions[np.isfinite(predictions).all(axis=1)&(predictions[:,4]>=confidence)]
    if not len(predictions): return [],[]
    boxes = predictions[:,:4].copy()
    boxes[:,:2] -= boxes[:,2:]/2
    scores = predictions[:,4]
    keep = cv2.dnn.NMSBoxes(boxes.tolist(),scores.tolist(),confidence,nms_iou)
    if len(keep)==0: return [],[]
    keep = np.asarray(keep).reshape(-1)[:max_det]
    boxes,scores = boxes[keep],scores[keep]
    boxes[:,2:] += boxes[:,:2]
    boxes[:,[0,2]] = (boxes[:,[0,2]]-pad[0])/gain
    boxes[:,[1,3]] = (boxes[:,[1,3]]-pad[1])/gain
    boxes[:,[0,2]] = boxes[:,[0,2]].clip(0,original_shape[1])
    boxes[:,[1,3]] = boxes[:,[1,3]].clip(0,original_shape[0])
    good = (boxes[:,2]>boxes[:,0])&(boxes[:,3]>boxes[:,1])
    return boxes[good].tolist(),scores[good].astype(float).tolist()


class Detector:
    def __init__(self, path, size, backend='torch', threads=1):
        self.path,self.size,self.backend = Path(path),size,backend
        cv2.setNumThreads(threads)
        if backend=='torch':
            import torch
            from ultralytics import YOLO
            torch.set_num_threads(threads)
            self.torch = torch
            owner = YOLO(str(path),task='detect')
            if list(owner.names.values())!=['parcel']:
                raise ValueError('Use trained single-class parcel weights, not stock COCO weights')
            self.model = owner.model.cpu().float().eval()
            self.model.fuse(verbose=False)
            self.names = owner.names
        elif backend=='onnx':
            import onnxruntime as ort
            options = ort.SessionOptions()
            options.intra_op_num_threads = threads
            options.inter_op_num_threads = threads
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.session = ort.InferenceSession(str(path),sess_options=options,providers=['CPUExecutionProvider'])
            metadata = self.session.get_modelmeta().custom_metadata_map
            names = ast.literal_eval(metadata.get('names','{}'))
            if names!={0:'parcel'}:
                raise ValueError('ONNX metadata must declare exactly class 0: parcel')
            self.input_name = self.session.get_inputs()[0].name
            shape = self.session.get_inputs()[0].shape
            if shape!=[1,3,size,size]:
                raise ValueError(f'ONNX input {shape} does not match requested static size {size}')
            self.names = {0:'parcel'}
        else: raise ValueError(backend)

    def predict(self, image, confidence=.25, nms_iou=.6):
        start = perf_counter()
        tensor,gain,pad = letterbox(image,self.size)
        pre = perf_counter()
        if self.backend=='torch':
            with self.torch.inference_mode():
                raw = self.model(self.torch.from_numpy(tensor))
                raw = raw[0] if isinstance(raw,(list,tuple)) else raw
                output = raw.detach().cpu().numpy()
        else:
            output = self.session.run(None,{self.input_name:tensor})[0]
        forward = perf_counter()
        boxes,scores = decode(output,image.shape,gain,pad,confidence,nms_iou)
        end = perf_counter()
        return {'boxes':boxes,'scores':scores,'timing':{
            'preprocess_ms':1000*(pre-start),'forward_ms':1000*(forward-pre),
            'postprocess_ms':1000*(end-forward),'detection_ms':1000*(end-start)}}


def timing_summary(rows):
    output = {}
    for key in rows[0] if rows else []:
        values = [r[key] for r in rows]
        output[key] = {'mean':float(np.mean(values)),'median':float(np.median(values)),
                       'p95':float(np.percentile(values,95))}
    if 'detection_ms' in output:
        output['detection_fps'] = 1000/output['detection_ms']['mean']
    return output
