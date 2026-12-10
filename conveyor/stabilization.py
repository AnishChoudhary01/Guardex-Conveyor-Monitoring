"""Direct-to-reference background LK + RANSAC, with held-out validation points.

No parcel or belt features are selected. Only the configured background masks
are used; the caller must configure stationary regions for a different camera.
"""
from time import perf_counter

import cv2
import numpy as np

from .geometry import polygon_mask


def fit_motion(reference, current, threshold):
    """Fit similarity with RANSAC and translation using its consensus set."""
    similarity, inliers = cv2.estimateAffinePartial2D(reference,current,method=cv2.RANSAC,
                                                     ransacReprojThreshold=threshold,
                                                     maxIters=500,confidence=.99,refineIters=10)
    if similarity is None or inliers is None:
        return None
    keep = inliers.ravel().astype(bool)
    if keep.sum()<3:
        return None
    delta = np.median(current[keep]-reference[keep],axis=0)
    translation = np.array([[1.,0.,delta[0]],[0.,1.,delta[1]]])
    return translation,similarity,keep


class BackgroundStabilizer:
    def __init__(self, first_frame, config, scale):
        self.config = config
        self.scale = scale
        self.reference = cv2.cvtColor(first_frame,cv2.COLOR_BGR2GRAY)
        self.training_mask = polygon_mask(self.reference.shape,config['background_polygons'],scale)
        self.validation_mask = polygon_mask(self.reference.shape,config['validation_polygons'],scale)
        if np.any((self.training_mask>0)&(self.validation_mask>0)):
            raise ValueError('Fit and validation background masks must be disjoint')
        def corners(mask):
            p = cv2.goodFeaturesToTrack(self.reference,config['max_features'],.015,5,mask=mask)
            if p is None or len(p)<config['min_features']:
                raise ValueError('Not enough stationary reference features')
            return p
        self.fit_points = corners(self.training_mask)
        self.check_points = corners(self.validation_mask)
        self.last = np.eye(2,3)

    def _track(self, gray, points):
        current, status, _ = cv2.calcOpticalFlowPyrLK(self.reference,gray,points,None,
                                                    winSize=(21,21),maxLevel=3)
        if current is None:
            return np.empty((0,2)),np.empty((0,2))
        back, status_back, _ = cv2.calcOpticalFlowPyrLK(gray,self.reference,current,None,
                                                      winSize=(21,21),maxLevel=3)
        keep = (status.ravel()==1)&(status_back.ravel()==1)
        keep &= np.linalg.norm(back-points,axis=2).ravel()<.75
        keep &= np.isfinite(current).all(axis=(1,2))
        ref,cur = points.reshape(-1,2)[keep],current.reshape(-1,2)[keep]
        keep2 = np.linalg.norm(cur-ref,axis=1)<self.config['max_reference_displacement_px']*self.scale
        return ref[keep2],cur[keep2]

    def update(self, frame):
        start = perf_counter()
        gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        ref,cur = self._track(gray,self.fit_points)
        result = fit_motion(ref,cur,self.config['ransac_threshold_px']*self.scale) if len(ref)>=self.config['min_features'] else None
        valid = False
        translation = similarity = self.last
        inlier_fraction = 0.
        if result is not None:
            translation,similarity,keep = result
            inlier_fraction = float(keep.mean())
            selected = translation if self.config['model']=='translation' else similarity
            residual = np.linalg.norm(cv2.transform(ref[None],selected)[0]-cur,axis=1)
            scale = np.hypot(similarity[0,0],similarity[0,1])
            valid = inlier_fraction>=.6 and .95<scale<1.05 and np.median(residual)<=self.config['max_fit_residual_px']*self.scale
            if valid:
                self.last = selected
        return self.last.copy(),{'valid':bool(valid),'fit_points':len(ref),'inlier_fraction':inlier_fraction,
                                 'translation':translation,'similarity':similarity,
                                 'candidate_available':result is not None,
                                 'estimation_ms':1000*(perf_counter()-start)}

    def validate(self, frame, fit):
        """Offline diagnostic only, excluded from production latency."""
        gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        ref,cur = self._track(gray,self.check_points)
        if len(ref)<8 or not fit.get('candidate_available',True):
            return None
        out = {'points':len(ref),'fit_valid':fit['valid'],'before_px':float(np.median(np.linalg.norm(cur-ref,axis=1))/self.scale)}
        for name in ('translation','similarity'):
            error = cv2.transform(ref[None],fit[name])[0]-cur
            out[name+'_residual_px'] = float(np.median(np.linalg.norm(error,axis=1))/self.scale)
        return out
