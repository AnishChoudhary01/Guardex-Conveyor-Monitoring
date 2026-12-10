import cv2
import numpy as np


def polygon_mask(shape, polygons, scale=1.0, offset=(0,0)):
    mask = np.zeros(shape[:2], np.uint8)
    for polygon in polygons:
        p = np.round(np.asarray(polygon)*scale - np.asarray(offset)).astype(np.int32)
        cv2.fillPoly(mask, [p], 255)
    return mask


def transform_boxes(boxes, matrix, scale=1.0, offset=(0,0), bounds=None):
    result = []
    for x1,y1,x2,y2 in boxes:
        pts = np.array([[x1,y1],[x2,y1],[x2,y2],[x1,y2]],np.float32)
        pts += offset
        pts = cv2.transform(pts[None],matrix)[0] / scale
        box = [float(pts[:,0].min()),float(pts[:,1].min()),float(pts[:,0].max()),float(pts[:,1].max())]
        if bounds:
            box = [max(0,min(bounds[0],box[0])),max(0,min(bounds[1],box[1])),max(0,min(bounds[0],box[2])),max(0,min(bounds[1],box[3]))]
        result.append(box)
    return result


def intersection(a,b):
    return max(0,min(a[2],b[2])-max(a[0],b[0])) * max(0,min(a[3],b[3])-max(a[1],b[1]))


def area(a):
    return max(0,a[2]-a[0])*max(0,a[3]-a[1])


def iou(a,b):
    inter = intersection(a,b)
    return inter / max(1e-9,area(a)+area(b)-inter)


def nms(boxes, threshold):
    keep = []
    for box in sorted(boxes,key=area,reverse=True):
        if all(iou(box,k)<threshold for k in keep):
            keep.append(box)
    return keep
