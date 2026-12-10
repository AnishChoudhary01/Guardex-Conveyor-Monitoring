import csv
import json
import tempfile
import unittest
from unittest.mock import Mock,patch
from types import SimpleNamespace
import zipfile
from pathlib import Path

import cv2
import numpy as np

from parcel_detector.dataset import polygon_to_box,safe_extract
from parcel_detector.inference import letterbox,decode
from parcel_detector.local import reference_annotations,FrameAdapter
from parcel_detector.experiment import official_metrics


class ParcelDetectorTests(unittest.TestCase):
    def test_official_validation_restores_inference_thread_budget(self):
        for fails in (False,True):
            with self.subTest(validation_raises=fails),tempfile.TemporaryDirectory() as temp:
                state = {'threads':1}
                torch = SimpleNamespace(get_num_threads=lambda:state['threads'],
                    set_num_threads=lambda n:state.update(threads=n))
                def validate(**kwargs):
                    state['threads'] = 3  # Ultralytics select_device('cpu') side effect.
                    if fails: raise RuntimeError('interrupted validation')
                    return SimpleNamespace(box=SimpleNamespace(map50=.4,map=.2,mp=.5,mr=.3))
                yolo = Mock(return_value=SimpleNamespace(val=validate))
                with patch.dict('sys.modules',{'torch':torch,'ultralytics':SimpleNamespace(YOLO=yolo)}):
                    if fails:
                        with self.assertRaises(RuntimeError): official_metrics('best.pt','data.yaml','val',640,temp,'torch')
                    else:
                        self.assertEqual(official_metrics('best.pt','data.yaml','val',640,temp,'torch')['map50'],.4)
                self.assertEqual(state['threads'],1)

    def test_polygon_instance_conversion(self):
        box,kind = polygon_to_box('0 0.1 0.2 0.6 0.2 0.7 0.8 0.1 0.7')
        np.testing.assert_allclose(box,[.4,.5,.6,.6])
        self.assertEqual(kind,'polygon')

    def test_invalid_labels_are_rejected(self):
        for line in ['1 0 0 1 0 1 1','0 nan 0 1 0 1 1','0 -.1 0 1 0 1 1','0 0 0 0 0 0 0','0 .1 .2 .3']:
            with self.subTest(line=line),self.assertRaises(ValueError): polygon_to_box(line)

    def test_empty_is_not_a_polygon(self):
        with self.assertRaises(ValueError): polygon_to_box('')

    def test_zip_traversal_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with zipfile.ZipFile(root/'bad.zip','w') as zf: zf.writestr('../escape.txt','bad')
            with self.assertRaises(ValueError): safe_extract(root/'bad.zip',root/'destination')
            self.assertFalse((root/'escape.txt').exists())

    def test_letterbox_nms_and_source_coordinate_roundtrip(self):
        image = np.zeros((540,960,3),np.uint8)
        tensor,gain,pad = letterbox(image,640)
        self.assertEqual(tensor.shape,(1,3,640,640))
        self.assertEqual(pad,(0,140))
        one = [200*gain,150*gain+140,200*gain,200*gain,.9]
        two = one.copy(); two[4] = .8
        low = [0,0,5,5,.01]
        raw = np.array([one,two,low],np.float32).T[None]
        boxes,scores = decode(raw,image.shape,gain,pad,.25,.6)
        self.assertEqual(len(boxes),1)
        np.testing.assert_allclose(boxes[0],[100,50,300,250],atol=1e-4)
        self.assertAlmostEqual(scores[0],.9,places=5)

    def test_coco_output_is_not_accepted_as_single_class(self):
        with self.assertRaises(ValueError): decode(np.zeros((1,84,100)),(540,960,3),1,(0,0))

    def test_pending_reviews_are_not_verified(self):
        _,status = reference_annotations('data/annotations/conveyor/annotations.json',
                                         'reports/dataset_research/object_review.csv','reports/dataset_research/frame_review.csv')
        self.assertEqual(status['status'],'PROVISIONAL_UNVERIFIED_OR_INCOMPLETE')
        self.assertEqual(status['verified_frames'],[])

    def test_signed_complete_review_applies_corrections(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = {'frames':[{'frame':0,'split':'evaluation','objects':[
                {'bbox_xyxy':[10,10,20,20],'ignore':False,'appearance':'carton'}]}]}
            (root/'labels.json').write_text(json.dumps(source))
            object_row = {'frame':0,'object_index':0,'bbox_xyxy':'[10,10,20,20]',
                          'decision':'CORRECT','corrected_bbox_xyxy':'[12,11,23,25]',
                          'occlusion_level':'MILD','touching':'NO','reviewer':'Human reviewer','reviewed_at':'2026-12-10'}
            frame_row = {'frame':0,'decision':'COMPLETE','reviewer':'Human reviewer',
                         'reviewed_at':'2026-12-10','missing_parcels_xyxy':'[[30,30,40,40]]'}
            for filename,row in [('objects.csv',object_row),('frames.csv',frame_row)]:
                with (root/filename).open('w',newline='') as stream:
                    writer = csv.DictWriter(stream,fieldnames=row.keys()); writer.writeheader(); writer.writerow(row)
            labels,status = reference_annotations(root/'labels.json',root/'objects.csv',root/'frames.csv')
            self.assertEqual(status['status'],'HUMAN_VERIFIED')
            self.assertEqual(labels[0]['objects'][0]['bbox_xyxy'],[12,11,23,25])
            self.assertEqual(len(labels[0]['objects']),2)
            self.assertEqual(json.loads((root/'labels.json').read_text()),source)

    def test_coordinate_only_and_image_warp_routes(self):
        first = cv2.imread('data/annotations/conveyor/frame_00000.jpg')
        if first is None: self.skipTest('Original locally extracted image is unavailable')
        config = json.loads(Path('reports/classical_detection/selected_config.json').read_text())
        class FakeDetector:
            def __init__(self,box): self.box = box
            def predict(self,image,confidence):
                return {'boxes':[self.box],'scores':[.9],'timing':{'detection_ms':0.}}
        native = [350.,130.,640.,320.]
        adapter = FrameAdapter(first,config)
        result = adapter.process(first,FakeDetector(native),'raw_compensated',.25)
        self.assertTrue(result['fit_valid'])
        np.testing.assert_allclose(result['boxes'],[native],atol=.1)
        adapter = FrameAdapter(first,config)
        crop = np.array(native)*adapter.scale
        crop[[1,3]] -= adapter.offset[1]
        result = adapter.process(first,FakeDetector(crop.tolist()),'stabilized',.25)
        np.testing.assert_allclose(result['boxes'],[native],atol=.1)


if __name__=='__main__': unittest.main()
