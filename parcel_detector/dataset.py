"""Strict polygon-to-detection conversion and split-integrity auditing."""
import argparse
import csv
import hashlib
import json
import re
import shutil
import stat
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

import cv2
import numpy as np

from .acquire import acquire, sha256


def safe_extract(archive, destination):
    destination = Path(destination).resolve()
    destination.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        if sum(i.file_size for i in zf.infolist())>1500*1024*1024:
            raise ValueError('Expanded archive exceeds limit')
        for info in zf.infolist():
            normalized = info.filename.replace('\\','/')
            relative = PurePosixPath(normalized)
            if relative.is_absolute() or '..' in relative.parts or ':' in normalized:
                raise ValueError(f'Unsafe archive path: {info.filename}')
            if stat.S_ISLNK(info.external_attr>>16):
                raise ValueError('Symlinks in dataset archive are not accepted')
            target = destination.joinpath(*relative.parts).resolve()
            if not target.is_relative_to(destination):
                raise ValueError('Archive path escapes extraction directory')
            if info.is_dir():
                target.mkdir(parents=True,exist_ok=True)
            else:
                target.parent.mkdir(parents=True,exist_ok=True)
                with zf.open(info) as source, target.open('wb') as sink:
                    shutil.copyfileobj(source,sink)


def polygon_to_box(line):
    tokens = line.split()
    values = np.array([float(t) for t in tokens],dtype=np.float64)
    if not len(values) or not np.isfinite(values).all() or values[0]!=0:
        raise ValueError('Non-finite values or class ID other than 0')
    if len(values)==5:
        cx,cy,w,h = values[1:]
        if w<=0 or h<=0 or min(cx-w/2,cy-h/2)<-1e-6 or max(cx+w/2,cy+h/2)>1+1e-6:
            raise ValueError('Invalid source detection bbox')
        return values[1:].tolist(),'source_box'
    if len(values)<7 or (len(values)-1)%2:
        raise ValueError('Polygon requires at least three x/y pairs')
    points = values[1:].reshape(-1,2)
    if points.min()<-1e-6 or points.max()>1+1e-6:
        raise ValueError('Polygon coordinate outside [0,1]')
    points = np.clip(points,0,1)
    if abs(cv2.contourArea(points.astype(np.float32)))<=1e-10:
        raise ValueError('Degenerate polygon')
    low,high = points.min(axis=0),points.max(axis=0)
    if np.any(high-low<=1e-7):
        raise ValueError('Zero-size polygon bbox')
    return [*(low+high)/2,*(high-low)],'polygon'


def parent_key(stem):
    # Roboflow variants of the same original must remain in one split.
    return re.sub(r'\.rf\.[0-9a-f]+$','',stem,flags=re.I)


def recording_key(stem):
    name = parent_key(stem)
    # Common named source recordings; audit the unrecognized remainder separately.
    if re.search('wugu',name,re.I):
        return 'Wugu'
    match = re.search(r'ZL[_-]?(20\d{2})[_-]?(\d{2})[_-]?(\d{2})',name,re.I)
    if match:
        return 'ZL_'+'_'.join(match.groups())
    match = re.split(r'[_-](?:frame|frames)[_-]?\d+',name,flags=re.I)
    return match[0] if len(match)>1 else None


def perceptual_hash(image):
    gray = cv2.cvtColor(cv2.resize(image,(32,32)),cv2.COLOR_BGR2GRAY)
    coefficients = cv2.dct(gray.astype(np.float32))[:8,:8].ravel()
    bits = coefficients>np.median(coefficients[1:])
    return int.from_bytes(np.packbits(bits).tobytes(),'big')


def validate_prepared(output, records):
    output = Path(output)
    expected_images,expected_labels = set(),set()
    instances = 0
    for record in records:
        filename = Path(record['image'].replace('\\','/')).name
        image = output/'images'/record['split']/filename
        label = output/'labels'/record['split']/(record['stem']+'.txt')
        expected_images.add(image.resolve()); expected_labels.add(label.resolve())
        if not image.exists() or sha256(image)!=record['file_sha256']:
            raise ValueError(f'Prepared image missing or changed: {image}')
        lines = [line for line in label.read_text().splitlines() if line.strip()]
        if len(lines)!=len(record['boxes']):
            raise ValueError('Converted instance count changed')
        for line in lines:
            values = [float(token) for token in line.split()]
            if len(values)!=5: raise ValueError('Detection label must have five columns')
            polygon_to_box(line)  # validates class, finiteness and bbox extents
            instances += 1
    actual_images = {p.resolve() for p in (output/'images').rglob('*') if p.is_file()}
    # Ultralytics writes train.cache/val.cache beside labels; those are metadata,
    # not extra training annotations, and must not break a resumed notebook audit.
    actual_labels = {p.resolve() for p in (output/'labels').rglob('*.txt') if p.is_file()}
    if actual_images!=expected_images or actual_labels!=expected_labels:
        raise ValueError('Unexpected/stale files in prepared dataset; use a fresh directory')
    return {'images':len(expected_images),'label_files':len(expected_labels),'instances':instances,
            'image_bytes_match_originals':True,'five_column_single_class_boxes_valid':True,
            'unexpected_files':0}


def locate_pairs(raw):
    images = sorted(p for p in Path(raw).rglob('*') if p.suffix.lower() in ('.jpg','.jpeg','.png','.bmp','.webp'))
    pairs = []
    for image in images:
        parts = list(image.parts)
        split = next((p for p in parts if p in ('train','val','valid','test')),None)
        if split is None or 'images' not in parts:
            continue
        split = 'val' if split=='valid' else split
        label_parts = parts.copy()
        label_parts[label_parts.index('images')] = 'labels'
        label = Path(*label_parts).with_suffix('.txt')
        pairs.append((split,image,label))
    if not pairs:
        raise ValueError('No split/images paths found in extracted dataset')
    return pairs


def prepare(archive, output, report, acquisition=None):
    output,report = Path(output).resolve(),Path(report)
    report.mkdir(parents=True,exist_ok=True)
    raw = output.parent/'package_seg_original'
    marker = raw/'.archive_sha256'
    archive_hash = sha256(archive)
    if marker.exists() and marker.read_text().strip()!=archive_hash:
        raise ValueError('Extracted source belongs to another archive; use a new output directory')
    if not marker.exists():
        safe_extract(archive,raw)
        marker.write_text(archive_hash+'\n')
    records,errors = [],[]
    formats = Counter()
    encoded,pixels,parents,groups = (defaultdict(list) for _ in range(4))
    source_label_set = set()
    for split,image,label in locate_pairs(raw):
        item = {'split':split,'image':str(image.relative_to(raw)),'stem':image.stem,
                'parent':parent_key(image.stem),'recording':recording_key(image.stem),'boxes':[],'errors':[]}
        decoded = cv2.imread(str(image))
        if decoded is None:
            item['errors'].append('corrupt_image')
        else:
            item['width'],item['height'] = decoded.shape[1],decoded.shape[0]
            item['file_sha256'] = sha256(image)
            item['pixel_sha256'] = hashlib.sha256(str(decoded.shape).encode()+decoded.tobytes()).hexdigest()
            item['phash'] = perceptual_hash(decoded)
        if not label.exists():
            item['errors'].append('missing_annotation_not_assumed_negative')
        else:
            source_label_set.add(label.resolve())
            for number,line in enumerate(label.read_text(encoding='utf-8-sig').splitlines(),1):
                if not line.strip():
                    continue
                try:
                    box,kind = polygon_to_box(line)
                    formats[kind] += 1
                    item['boxes'].append(box)
                except (ValueError,TypeError) as exc:
                    item['errors'].append(f'label_line_{number}: {exc}')
            if len({tuple(np.round(b,8)) for b in item['boxes']})!=len(item['boxes']):
                item['errors'].append('duplicate_instance_bbox_requires_review')
        index = len(records)
        records.append(item)
        for table,key in ((encoded,item.get('file_sha256')),(pixels,item.get('pixel_sha256')),(parents,item['parent']),(groups,item['recording'])):
            if key is not None:
                table[key].append(index)
        if item['errors']:
            errors.append({'image':item['image'],'errors':item['errors']})
    def collisions(table):
        return [[records[i]['image'] for i in indices] for indices in table.values()
                if len({records[i]['split'] for i in indices})>1]
    exact_cross,decoded_cross,parent_cross,recording_cross = (collisions(t) for t in (encoded,pixels,parents,groups))
    # Hash-near candidates are warnings, never automatically labelled duplicates.
    lookup = np.array([int(i).bit_count() for i in range(256)],dtype=np.uint8)
    near = []
    for a,b in (('train','val'),('train','test'),('val','test')):
        aa = [r for r in records if r['split']==a and 'phash' in r]
        bb = [r for r in records if r['split']==b and 'phash' in r]
        values = np.array([r['phash'] for r in bb],dtype=np.uint64)
        for r in aa:
            if not len(values):
                continue
            distances = lookup[np.bitwise_xor(values,np.uint64(r['phash'])).view(np.uint8).reshape(-1,8)].sum(axis=1)
            for k in np.flatnonzero(distances<=4):
                other = bb[int(k)]
                if r['pixel_sha256']==other['pixel_sha256'] or r['parent']==other['parent']:
                    continue
                near.append({'a':r['image'],'b':other['image'],'hamming':int(distances[k]),'status':'candidate_not_confirmed_duplicate'})
    orphan = [str(p.relative_to(raw)) for p in raw.rglob('*.txt')
              if 'labels' in p.parts and p.resolve() not in source_label_set]
    split_stats = {}
    for split in ('train','val','test'):
        subset = [r for r in records if r['split']==split]
        counts = [len(r['boxes']) for r in subset]
        split_stats[split] = {'images':len(subset),'instances':sum(counts),'empty_label_images':sum(n==0 and not r['errors'] for n,r in zip(counts,subset)),
                              'recording_groups':dict(Counter(r['recording'] or 'UNRESOLVED' for r in subset)),
                              'width_range':[min((r.get('width',0) for r in subset),default=0),max((r.get('width',0) for r in subset),default=0)],
                              'height_range':[min((r.get('height',0) for r in subset),default=0),max((r.get('height',0) for r in subset),default=0)]}
    expected = (acquisition or {}).get('expected_counts_from_fetched_config',{})
    counts_match = all(split_stats[k]['images']==n for k,n in expected.items())
    blockers = []
    if errors: blockers.append('invalid_images_or_labels')
    if orphan: blockers.append('orphan_labels')
    if exact_cross or decoded_cross: blockers.append('cross_split_exact_duplicates')
    if parent_cross: blockers.append('cross_split_augmentation_parents')
    if recording_cross: blockers.append('cross_split_inferred_recording_groups')
    if expected and not counts_match: blockers.append('source_config_archive_count_mismatch')
    if any(not split_stats[s]['images'] for s in ('train','val','test')): blockers.append('missing_split')
    stats = {'archive_sha256':archive_hash,'split_statistics':split_stats,'source_label_formats':dict(formats),
             'invalid_records':errors,'orphan_labels':orphan,'cross_split_file_duplicates':exact_cross,
             'cross_split_decoded_duplicates':decoded_cross,'cross_split_parent_collisions':parent_cross,
             'cross_split_recording_collisions':recording_cross,'near_duplicate_candidates':near,
             'source_counts_match_fetched_config':counts_match,'training_ready':not blockers,'blocking_issues':blockers,
             'same_split_duplicate_file_groups':sum(len(v)>1 for v in encoded.values()),
             'recording_group_note':'Heuristic filename inference plus publisher grouping, not proof of scene independence. pHash <=4 is a triage warning; visually similar packages can be false positives. Test images are decoded for automated integrity/hash checks only, not previewed or used for tuning.',
             'test_previewed':False,'classes':{'0':'parcel'}}
    (report/'audit.json').write_text(json.dumps(stats,indent=2)+'\n')
    (report/'manifest.json').write_text(json.dumps(records,indent=2)+'\n')
    licence_files = [p for p in raw.rglob('*') if p.is_file() and re.search(r'(license|licence|readme)',p.name,re.I)]
    licence_dir = report/'upstream_notices'
    licence_dir.mkdir(exist_ok=True)
    for k,path in enumerate(licence_files):
        if path.stat().st_size<1024*1024:
            shutil.copy2(path,licence_dir/f'{k}_{path.name}')
    stats['upstream_notice_paths'] = [str(p.relative_to(raw)) for p in licence_files]
    (report/'audit.json').write_text(json.dumps(stats,indent=2)+'\n')
    if blockers:
        print(json.dumps(stats,indent=2),flush=True)
        raise ValueError('Dataset is not training-ready; review audit.json. No conversion accepted.')
    by_key = {(r['split'],r['stem']):r for r in records}
    for split,image,label in locate_pairs(raw):
        image_out = output/'images'/split/image.name
        label_out = output/'labels'/split/(image.stem+'.txt')
        image_out.parent.mkdir(parents=True,exist_ok=True)
        label_out.parent.mkdir(parents=True,exist_ok=True)
        if image_out.exists() and sha256(image_out)!=sha256(image):
            raise ValueError('Destination image name collision or changed source')
        if not image_out.exists(): shutil.copy2(image,image_out)
        record = by_key[(split,image.stem)]
        label_out.write_text(''.join('0 '+' '.join(f'{v:.9f}' for v in box)+'\n' for box in record['boxes']))
    yaml = f'path: {json.dumps(str(output).replace(chr(92),"/"))}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: parcel\n'
    (output/'data.yaml').write_text(yaml)
    try:
        stats['prepared_output_validation'] = validate_prepared(output,records)
    except ValueError:
        stats['training_ready'] = False
        stats['blocking_issues'].append('prepared_output_validation_failed')
        (report/'audit.json').write_text(json.dumps(stats,indent=2)+'\n')
        raise
    (report/'audit.json').write_text(json.dumps(stats,indent=2)+'\n')
    with (report/'statistics.csv').open('w',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['split','images','instances','empty_label_images'])
        for split,counts in split_stats.items():
            writer.writerow([split,counts['images'],counts['instances'],counts['empty_label_images']])
    # Fixed train/val examples, including empty and dense scenes; no test previews.
    tiles = []
    selected = []
    for split in ('train','val'):
        subset = [r for r in records if r['split']==split]
        by_count = sorted(subset,key=lambda r:len(r['boxes']))
        selected += [by_count[k] for k in sorted({0,len(by_count)//3,2*len(by_count)//3,len(by_count)-1})]
    for record in selected:
        image = cv2.imread(str(raw/record['image']))
        h,w = image.shape[:2]
        for cx,cy,bw,bh in record['boxes']:
            cv2.rectangle(image,(round((cx-bw/2)*w),round((cy-bh/2)*h)),(round((cx+bw/2)*w),round((cy+bh/2)*h)),(0,255,0),2)
        image = cv2.resize(image,(480,360))
        cv2.rectangle(image,(0,0),(480,30),(0,0,0),-1)
        cv2.putText(image,f'{record["split"]} | {len(record["boxes"])} parcel boxes',(8,22),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,255,255),1)
        tiles.append(image)
    cv2.imwrite(str(report/'annotation_previews.jpg'),np.vstack([np.hstack(tiles[k:k+2]) for k in range(0,len(tiles),2)]))
    (report/'preview_manifest.json').write_text(json.dumps([r['image'] for r in selected],indent=2)+'\n')
    print(json.dumps({'training_ready':True,'split_statistics':split_stats,'near_duplicate_candidates':len(near)},indent=2),flush=True)
    return stats,output/'data.yaml'


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path,default=Path('data/external/package-seg/package-seg.zip'))
    parser.add_argument('--output',type=Path,default=Path('data/parcel_dataset/package_detection'))
    parser.add_argument('--report',type=Path,default=Path('reports/parcel_detection/dataset'))
    args = parser.parse_args()
    meta = json.loads((args.report/'acquisition.json').read_text()) if (args.report/'acquisition.json').exists() else None
    prepare(args.archive,args.output,args.report,meta)
