import json
import unittest
from pathlib import Path

import cv2
import numpy as np

from conveyor.detection import ParcelDetector
from conveyor.evaluation import evaluate_frame
from conveyor.geometry import polygon_mask,transform_boxes
from conveyor.stabilization import BackgroundStabilizer,fit_motion


class PhaseTwoTests(unittest.TestCase):
    def test_ransac_rejects_wrong_matches(self):
        rng = np.random.default_rng(9)
        reference = rng.uniform(0,200,(60,2)).astype(np.float32)
        current = reference+[4.,-3.]
        current[:12] = rng.uniform(0,200,(12,2))
        translation,similarity,inliers = fit_motion(reference,current.astype(np.float32),1.)
        np.testing.assert_allclose(translation[:,2],[4,-3],atol=.05)
        self.assertGreaterEqual(int(inliers.sum()),45)

    def test_background_transform_and_independent_validation(self):
        rng = np.random.default_rng(4)
        image = rng.integers(0,256,(160,240,3),np.uint8)
        cfg = {'background_polygons':[[[5,5],[105,5],[105,140],[5,140]]],
               'validation_polygons':[[[130,5],[230,5],[230,140],[130,140]]],
               'max_features':70,'min_features':12,'ransac_threshold_px':1.5,
               'model':'translation','max_reference_displacement_px':100,'max_fit_residual_px':2.}
        moved = cv2.warpAffine(image,np.array([[1.,0.,4.],[0.,1.,3.]]),(240,160))
        stabilizer = BackgroundStabilizer(image,cfg,1.)
        matrix,result = stabilizer.update(moved)
        self.assertTrue(result['valid'])
        np.testing.assert_allclose(matrix[:,2],[4,3],atol=.2)
        validation = stabilizer.validate(moved,result)
        self.assertLess(validation['translation_residual_px'],.3)
        self.assertGreater(validation['before_px'],4.)

    def test_source_box_mapping(self):
        boxes = transform_boxes([[10,20,30,40]],np.array([[1.,0.,4.],[0.,1.,3.]]),.5,(0,10))
        np.testing.assert_allclose(boxes,[[28,66,68,106]])

    def test_iou_matching_duplicate_merge_and_ignore(self):
        obj = lambda box,ignore=False: {'bbox_xyxy':box,'ignore':ignore,'appearance':'test'}
        truth = [obj([0,0,10,10]),obj([20,0,30,10]),obj([40,0,50,10],True)]
        result = evaluate_frame([[0,0,10,10],[0,0,10,10],[0,0,30,10],[40,0,50,10]],truth)
        self.assertEqual((result['tp'],result['fp'],result['fn']),(1,2,1))
        self.assertEqual(result['duplicate_detections'],1)
        self.assertEqual(result['merged_detections'],1)
        self.assertEqual(result['ignored_predictions'],1)

    def test_appearance_survives_repeated_stationary_image(self):
        cfg = json.loads(Path('config/classical_detection.json').read_text())['detection']
        image = np.full((120,180,3),100,np.uint8)
        cv2.rectangle(image,(40,30),(110,85),(220,220,220),-1)
        mask = np.full(image.shape[:2],255,np.uint8)
        lab = cv2.cvtColor(np.uint8([[[100,100,100]]]),cv2.COLOR_BGR2LAB)[0,0]
        detector = ParcelDetector('appearance',cfg,mask,mask,lab)
        initial,_ = detector.detect(image,mask)
        for _ in range(60):
            boxes,_ = detector.detect(image,mask)
        self.assertEqual(initial,boxes)
        self.assertEqual(len(boxes),1)

    def test_background_masks_do_not_select_belt(self):
        config = json.loads(Path('config/classical_detection.json').read_text())
        background = polygon_mask((540,960),config['stabilization']['background_polygons'])
        belt = polygon_mask((540,960),[config['roi']['belt_polygon']])
        self.assertFalse(np.any((background>0)&(belt>0)))

    def test_annotation_integrity(self):
        data = json.loads(Path('data/annotations/conveyor/annotations.json').read_text())
        self.assertEqual(len(data['frames']),40)
        self.assertEqual(len({r['frame'] for r in data['frames']}),40)
        for record in data['frames']:
            for obj in record['objects']:
                x1,y1,x2,y2 = obj['bbox_xyxy']
                self.assertTrue(0<=x1<x2<=960 and 0<=y1<y2<=540)


if __name__=='__main__':
    unittest.main()
