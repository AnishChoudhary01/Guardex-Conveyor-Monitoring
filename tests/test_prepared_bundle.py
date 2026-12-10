import ast
import json
import tempfile
import hashlib
import unittest
from unittest.mock import patch
import zipfile
from collections import Counter
from pathlib import Path

from parcel_detector.gpu_evaluation import saved_prediction_scores
from parcel_detector.portable import EXPECTED_SPLITS,extract_prepared,import_prepared_folder


class PreparedBundleTests(unittest.TestCase):
    def test_zip_preserves_manifest_membership_and_splits(self):
        path = Path('artifacts/parcel_detector/package_seg_parcel_prepared.zip')
        if not path.exists(): self.skipTest('Prepared archive is generated locally')
        with zipfile.ZipFile(path) as zf:
            manifest = json.loads(zf.read('integrity_manifest.json'))
            self.assertEqual(manifest['split_counts'],EXPECTED_SPLITS)
            self.assertEqual(manifest['names'],{'0':'parcel'})
            self.assertEqual(set(zf.namelist()),{r['path'] for r in manifest['files']}|{'integrity_manifest.json'})
            for kind in ('image','label'):
                counts = Counter(r['split'] for r in manifest['files'] if r['kind']==kind)
                self.assertEqual(dict(counts),EXPECTED_SPLITS)
            self.assertIn(b'path: .',zf.read('data.yaml'))

    def test_notebook_reuses_approved_training_without_local_work(self):
        nb = json.loads(Path('notebooks/train_parcel_detector.ipynb').read_text(encoding='utf-8'))
        bundle = None
        for cell in nb['cells']:
            if cell['cell_type']!='code': continue
            code = ''.join(cell['source'])
            compile(code,'notebook','exec')
            tree = ast.parse(code)
            if code.startswith('BUNDLE = '): bundle = ast.literal_eval(tree.body[0].value)
            calls = {n.func.id for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)}
            self.assertFalse(calls & {'acquire','prepare','evaluate_video','benchmark_and_select','benchmark_pipelines'})
        self.assertIsNotNone(bundle)
        embedded = ast.parse(bundle['parcel_detector/experiment.py'])
        original = ast.parse(Path('parcel_detector/experiment.py').read_text())
        function = lambda tree:next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='train_external')
        self.assertEqual(ast.dump(function(embedded)),ast.dump(function(original)))
        self.assertNotIn('parcel_detector/acquire.py',bundle)
        self.assertNotIn('parcel_detector/dataset.py',bundle)
        self.assertNotIn('parcel_detector/local.py',bundle)
        self.assertNotIn('parcel_detector/inference.py',bundle)

    def test_gpu_saved_predictions_have_fixed_confidence_scores(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root/'provenance').mkdir()
            (root/'labels/test').mkdir(parents=True)
            (root/'predictions').mkdir()
            (root/'provenance/source_instance_manifest.json').write_text(json.dumps([
                {'split':'test','stem':'sample','width':100,'height':100}]))
            (root/'labels/test/sample.txt').write_text('0 0.5 0.5 0.2 0.2\n')
            (root/'predictions/sample.txt').write_text('0 0.5 0.5 0.2 0.2 0.8\n0 0.1 0.1 0.1 0.1 0.1\n')
            score = saved_prediction_scores(root,'test',root/'predictions',.25)
            self.assertEqual((score['tp'],score['fp'],score['fn']),(1,0,0))
            score = saved_prediction_scores(root,'test',root/'predictions',.05)
            self.assertEqual((score['tp'],score['fp'],score['fn']),(1,1,0))

    def test_wrong_uploaded_zip_is_rejected_before_extraction(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root/'wrong.zip').write_bytes(b'not the prepared archive')
            with self.assertRaises(ValueError): extract_prepared(root/'wrong.zip',root/'output','0'*64)
            self.assertFalse((root/'output').exists())

    def test_extracted_drive_folder_is_copied_without_changing_source(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root/'uploaded_folder'
            entries = []
            for split in ('train','val','test'):
                for kind,relative,data in [('image',f'images/{split}/sample.jpg',b'image-bytes'),
                                           ('label',f'labels/{split}/sample.txt',b'0 .5 .5 .2 .2\n')]:
                    path = source/relative
                    path.parent.mkdir(parents=True,exist_ok=True); path.write_bytes(data)
                    entries.append({'path':relative,'kind':kind,'split':split,'bytes':len(data),
                                    'sha256':hashlib.sha256(data).hexdigest()})
            manifest = {'names':{'0':'parcel'},'split_counts':{'train':1,'val':1,'test':1},'files':entries}
            blob = json.dumps(manifest).encode()
            (source/'integrity_manifest.json').write_bytes(blob)
            expected_hash = hashlib.sha256(blob).hexdigest()
            with patch('parcel_detector.portable.EXPECTED_SPLITS',{'train':1,'val':1,'test':1}):
                yaml,_,verification = import_prepared_folder(source,root/'local_copy',expected_hash)
            self.assertTrue(yaml.exists())
            self.assertFalse((source/'data_colab.yaml').exists())
            self.assertEqual(verification['input_kind'],'drive_folder')
            self.assertIsNone(verification['archive_sha256'])
            self.assertEqual(verification['integrity_manifest_sha256'],expected_hash)
            self.assertFalse(verification['splits_regenerated'])
            with self.assertRaises(ValueError): import_prepared_folder(source,root/'bad','0'*64)


if __name__=='__main__': unittest.main()
