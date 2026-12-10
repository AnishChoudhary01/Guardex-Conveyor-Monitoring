"""ZIP the existing approved detection dataset; never regenerate its contents."""
import argparse
import hashlib
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from parcel_detector.portable import EXPECTED_SPLITS,sha256


def package(root, archive, report):
    root,archive,report = Path(root),Path(archive),Path(report)
    source_audit = Path('reports/parcel_detection/dataset')
    audit = json.loads((source_audit/'audit.json').read_text())
    records = json.loads((source_audit/'manifest.json').read_text())
    if not audit['training_ready']: raise ValueError('Existing local dataset audit did not pass')
    counts = Counter(row['split'] for row in records)
    if dict(counts)!=EXPECTED_SPLITS: raise ValueError('Existing manifest split counts changed')
    payload = []
    for row in records:
        filename = Path(row['image'].replace('\\','/')).name
        for kind,relative in [('image',f'images/{row["split"]}/{filename}'),
                              ('label',f'labels/{row["split"]}/{row["stem"]}.txt')]:
            path = root/relative
            if not path.is_file(): raise ValueError(f'Prepared file absent: {relative}')
            payload.append((relative,path,kind,row['split'],row.get('file_sha256') if kind=='image' else None))
    extras = {
        'provenance/local_audit.json':source_audit/'audit.json',
        'provenance/source_instance_manifest.json':source_audit/'manifest.json',
        'provenance/acquisition.json':source_audit/'acquisition.json',
        'provenance/statistics.csv':source_audit/'statistics.csv',
        'provenance/annotation_previews.jpg':source_audit/'annotation_previews.jpg',
        'LICENSE.txt':source_audit/'upstream_notices/0_LICENSE.txt',
        'DATASET_ATTRIBUTION.md':Path('reports/parcel_detection/DATASET_ATTRIBUTION.md'),
        'approved_training_config.json':Path('config/yolo_training.json'),
    }
    payload += [(relative,path,'provenance',None,None) for relative,path in extras.items()]
    archive.parent.mkdir(parents=True,exist_ok=True)
    temporary = archive.with_suffix('.zip.part')
    manifest = {'schema_version':1,'format':'preprocessed YOLO detection boxes; no polygons',
                'names':{'0':'parcel'},'split_counts':dict(counts),'instances':sum(len(r['boxes']) for r in records),
                'original_dataset_archive_sha256':audit['archive_sha256'],
                'prepared_locally':True,'split_regeneration':False,'files':[]}
    def put(zf,relative,data,kind,split=None):
        item = zipfile.ZipInfo(relative,date_time=(2026,12,10,0,0,0))
        item.compress_type = zipfile.ZIP_DEFLATED
        item.external_attr = 0o100644<<16
        zf.writestr(item,data,compress_type=zipfile.ZIP_DEFLATED,compresslevel=6)
        manifest['files'].append({'path':relative,'sha256':hashlib.sha256(data).hexdigest(),
                                  'bytes':len(data),'kind':kind,'split':split})
    print('Packaging existing prepared images and labels; no preprocessing...',flush=True)
    with zipfile.ZipFile(temporary,'w',allowZip64=True) as zf:
        for relative,path,kind,split,source_hash in sorted(payload):
            data = path.read_bytes()
            if source_hash and hashlib.sha256(data).hexdigest()!=source_hash:
                raise ValueError(f'Prepared image differs from the completed audit: {relative}')
            put(zf,relative,data,kind,split)
        portable_yaml = b'path: .\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: parcel\n'
        put(zf,'data.yaml',portable_yaml,'configuration')
        blob = json.dumps(manifest,indent=2).encode()+b'\n'
        item = zipfile.ZipInfo('integrity_manifest.json',date_time=(2026,12,10,0,0,0))
        item.compress_type = zipfile.ZIP_DEFLATED
        zf.writestr(item,blob,compress_type=zipfile.ZIP_DEFLATED,compresslevel=6)
    with zipfile.ZipFile(temporary) as zf:
        if zf.testzip(): raise ValueError('Packaged ZIP CRC failed')
    temporary.replace(archive)
    result = {'archive':str(archive),'bytes':archive.stat().st_size,
              'size_mb_decimal':archive.stat().st_size/1e6,'size_mib':archive.stat().st_size/2**20,
              'sha256':sha256(archive),'split_counts':dict(counts),'images':len(records),'labels':len(records),
              'instances':manifest['instances'],'zip_crc_ok':True,'payload_files':len(manifest['files']),
              'integrity_manifest_sha256':hashlib.sha256(blob).hexdigest(),
              'preprocessing_repeated':False,'splits_regenerated':False,
              'approved_training_config_sha256':sha256('config/yolo_training.json')}
    report.parent.mkdir(parents=True,exist_ok=True)
    report.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('data/parcel_dataset/package_detection'))
    parser.add_argument('--archive',type=Path,default=Path('artifacts/parcel_detector/package_seg_parcel_prepared.zip'))
    parser.add_argument('--report',type=Path,default=Path('reports/parcel_detection/dataset_bundle.json'))
    args = parser.parse_args()
    package(args.root,args.archive,args.report)
