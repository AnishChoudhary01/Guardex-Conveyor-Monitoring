"""CPU OpenCV proposal baselines. No identity, count, or speed state."""
from collections import deque

import cv2
import numpy as np

from .geometry import nms, polygon_mask

METHODS = ('mog2','temporal','edges','appearance','reference','fusion','fusion_watershed')


class ParcelDetector:
    def __init__(self, method, config, roi, belt, belt_lab, reference_lab=None):
        if method not in METHODS:
            raise ValueError(method)
        self.method,self.config = method,config
        self.roi,self.belt = roi,belt
        self.belt_lab = np.asarray(belt_lab,np.float32)
        self.reference_lab = reference_lab
        self.mog = cv2.createBackgroundSubtractorMOG2(config['mog_history'],config['mog_variance_threshold'],True)
        self.previous = deque(maxlen=config['temporal_lag'])

    def _separate(self, binary):
        cfg = self.config
        dist = cv2.distanceTransform(binary,cv2.DIST_L2,5)
        # Per-component distance peaks; a global threshold would erase small boxes.
        count,labels,stats,_ = cv2.connectedComponentsWithStats(binary)
        output = []
        for label in range(1,count):
            x,y,w,h,pixels = stats[label]
            if pixels<cfg['min_area']:
                continue
            component = np.uint8(labels[y:y+h,x:x+w]==label)*255
            local = dist[y:y+h,x:x+w]
            peaks = (local>=cv2.dilate(local,np.ones((cfg['watershed_peak_spacing'],)*2,np.uint8))-.01)
            peaks &= local>max(2.,cfg['watershed_peak_fraction']*local.max())
            n,seeds = cv2.connectedComponents(np.uint8(peaks))
            if n<=2 or n>7:
                output.append((component,(x,y)))
                continue
            markers = np.where(component==0,1,0).astype(np.int32)
            markers[seeds>0] = seeds[seeds>0]+1
            terrain = np.uint8(255-cv2.normalize(local,None,0,255,cv2.NORM_MINMAX))
            cv2.watershed(cv2.cvtColor(terrain,cv2.COLOR_GRAY2BGR),markers)
            for k in range(2,n+1):
                part = np.uint8((markers==k)&(component>0))*255
                if cv2.countNonZero(part)>=cfg['min_area']:
                    output.append((part,(x,y)))
        return output

    def detect(self, crop, valid_mask):
        cfg = self.config
        gray = cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
        available = self.roi & valid_mask
        if self.method=='mog2':
            mask = np.uint8(self.mog.apply(crop)==255)*255
        elif self.method=='temporal':
            mask = cv2.inRange(cv2.absdiff(gray,self.previous[0]),cfg['temporal_threshold'],255) if self.previous else np.zeros_like(gray)
            self.previous.append(gray.copy())
        elif self.method=='edges':
            mask = cv2.Canny(gray,*cfg['canny_thresholds'])
            mask = cv2.dilate(mask,np.ones((3,3),np.uint8))
        else:
            lab = cv2.cvtColor(crop,cv2.COLOR_BGR2LAB).astype(np.float32)
            delta = lab-self.belt_lab
            delta[:,:,0] *= cfg['lightness_weight']
            appearance = np.uint8(np.linalg.norm(delta,axis=2)>cfg['appearance_distance'])*255
            reference = None
            if self.method in ('reference','fusion','fusion_watershed'):
                if self.reference_lab is None:
                    raise ValueError('Build a tuning-only reference template before this method')
                difference = lab-self.reference_lab
                reference = np.uint8(np.linalg.norm(difference,axis=2)>cfg['reference_distance'])*255
            mask = reference if self.method=='reference' else appearance
            if self.method in ('fusion','fusion_watershed'):
                fg = np.uint8(self.mog.apply(crop)==255)*255
                edges = cv2.dilate(cv2.Canny(gray,*cfg['canny_thresholds']),np.ones((5,5),np.uint8))
                # Frozen-reference proposals survive a stop; motion/appearance add
                # evidence where the temporal-median reference contains a parcel.
                mask = reference | (appearance & fg & edges)
        mask &= available
        mask = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones(tuple(reversed(cfg['close_kernel'])),np.uint8))
        mask = cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones(tuple(reversed(cfg['open_kernel'])),np.uint8))
        mask &= available
        parts = self._separate(mask) if self.method=='fusion_watershed' else [(mask,(0,0))]
        boxes = []
        for part,(ox,oy) in parts:
            contours,_ = cv2.findContours(part,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                x,y,w,h = cv2.boundingRect(contour)
                a = cv2.contourArea(contour)
                x,y = x+ox,y+oy
                if a<cfg['min_area'] or w<cfg['min_width'] or h<cfg['min_height']:
                    continue
                if not cfg['aspect_range'][0]<=w/max(1,h)<=cfg['aspect_range'][1] or a/(w*h)<cfg['min_fill']:
                    continue
                # A parcel base must lie on/near the belt; elevated tops may lie above it.
                px,py = min(self.belt.shape[1]-1,x+w//2),min(self.belt.shape[0]-1,y+h-2)
                if px<0 or py<0 or not self.belt[py,px]:
                    continue
                boxes.append([x,y,x+w,y+h])
        return nms(boxes,cfg['nms_iou']),mask


def make_masks(shape, roi_config, scale, offset):
    search = polygon_mask(shape,[roi_config['parcel_polygon']],scale,offset)
    exclusions = polygon_mask(shape,roi_config['exclude_polygons'],scale,offset)
    search[exclusions>0] = 0
    belt = polygon_mask(shape,[roi_config['belt_polygon']],scale,offset)
    return search,belt
