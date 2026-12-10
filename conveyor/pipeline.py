"""Resize, compensate camera drift in a cropped ROI, and return raw-image boxes."""
from time import perf_counter

import cv2
import numpy as np

from .detection import ParcelDetector,make_masks
from .geometry import transform_boxes
from .stabilization import BackgroundStabilizer


class DetectionPipeline:
    def __init__(self, first_frame, config, method, belt_lab):
        self.config = config
        self.width,self.height = first_frame.shape[1],first_frame.shape[0]
        if [self.width,self.height]!=config['reference_size']:
            raise ValueError('Configure reference_size and ROI coordinates for this source')
        self.scale = config['processing_width']/self.width
        self.size = (config['processing_width'],round(self.height*self.scale))
        resized = cv2.resize(first_frame,self.size,interpolation=cv2.INTER_AREA)
        self.stabilizer = BackgroundStabilizer(resized,config['stabilization'],self.scale)
        polygon = np.asarray(config['roi']['parcel_polygon'])*self.scale
        self.offset = (0,max(0,int(polygon[:,1].min())-2))
        self.crop_size = (self.size[0],min(self.size[1],int(polygon[:,1].max())+3)-self.offset[1])
        shape = (self.crop_size[1],self.crop_size[0])
        search,belt = make_masks(shape,config['roi'],self.scale,self.offset)
        reference_lab = None
        if method in ('reference','fusion','fusion_watershed'):
            reference_lab = np.load(config['reference_template_path'])['lab'].astype(np.float32)
            if reference_lab.shape[:2]!=shape:
                raise ValueError('Reference template dimensions do not match ROI/processing width')
        self.detector = ParcelDetector(method,config['detection'],search,belt,belt_lab,reference_lab)
        self.ones = np.full(resized.shape[:2],255,np.uint8)

    def process(self, frame, diagnostics=False, stabilization=True):
        start = perf_counter()
        small = cv2.resize(frame,self.size,interpolation=cv2.INTER_AREA)
        resize_done = perf_counter()
        if stabilization:
            matrix,fit = self.stabilizer.update(small)
        else:
            matrix,fit = np.eye(2,3),{'valid':True,'estimation_ms':0.}
        estimate_done = perf_counter()
        inverse = cv2.invertAffineTransform(matrix)
        crop_matrix = inverse.copy()
        crop_matrix[:,2] -= self.offset
        # Warp only the smaller parcel search rectangle; no full-resolution warp.
        crop = cv2.warpAffine(small,crop_matrix,self.crop_size,flags=cv2.INTER_LINEAR)
        valid = cv2.warpAffine(self.ones,crop_matrix,self.crop_size,flags=cv2.INTER_NEAREST)
        warp_done = perf_counter()
        boxes,mask = self.detector.detect(crop,valid)
        boxes = transform_boxes(boxes,matrix,self.scale,self.offset,(self.width,self.height))
        # Never publish stale uncompensated detections after camera-fit failure.
        if not fit['valid']:
            boxes = []
        end = perf_counter()
        timing = {'resize_ms':1000*(resize_done-start),'estimate_ms':1000*(estimate_done-resize_done),
                  'warp_ms':1000*(warp_done-estimate_done),'detect_ms':1000*(end-warp_done),
                  'compute_ms':1000*(end-start)}
        drift = self.stabilizer.validate(small,fit) if diagnostics and stabilization else None
        return {'boxes':boxes,'fit_valid':fit['valid'],'matrix':matrix,'timing':timing,
                'drift':drift,'crop':crop,'mask':mask,'small':small}
