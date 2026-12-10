"""Prepare human-review artifacts without changing labels or training a model."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np


def overlap(a, b):
    inter = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    areas = [(x[2]-x[0])*(x[3]-x[1]) for x in (a,b)]
    return inter / max(1, areas[0]+areas[1]-inter)


def text_lines(image, lines, origin, color=(245,245,245), scale=.55, step=24):
    x,y = origin
    for line in lines:
        cv2.putText(image,line,(x,y),cv2.FONT_HERSHEY_SIMPLEX,scale,color,1,cv2.LINE_AA)
        y += step


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--annotations',type=Path,default=Path('data/annotations/conveyor/annotations.json'))
    parser.add_argument('--output',type=Path,default=Path('reports/dataset_research'))
    args = parser.parse_args()
    annotations_bytes = args.annotations.read_bytes()
    data = json.loads(annotations_bytes)
    records = data['frames']
    previews = args.output/'annotation_previews'
    previews.mkdir(parents=True,exist_ok=True)
    # Never overwrite a human's review decisions on rerun.
    object_ledger = args.output/'object_review.csv'
    frame_ledger = args.output/'frame_review.csv'
    object_rows, frame_rows, tiles, audit_records = [], [], [], []
    total_appearance, split_counts = Counter(), {}
    problems, hash_mismatches = [], []
    index_rows = []
    for record in records:
        frame_id = record['frame']
        source = args.annotations.parent/record['image']
        if hashlib.sha256(source.read_bytes()).hexdigest()!=record['image_sha256']:
            hash_mismatches.append(frame_id)
        raw = cv2.imread(str(source))
        if raw is None or raw.shape[:2]!=(540,960):
            raise ValueError(f'Invalid annotation image {source}')
        annotated = raw.copy()
        descriptions = []
        flags = []
        valid = [o for o in record['objects'] if not o['ignore']]
        split = split_counts.setdefault(record['split'],{'frames':0,'scored':0,'ignored':0,'appearance':Counter()})
        split['frames'] += 1
        split['scored'] += len(valid)
        split['ignored'] += len(record['objects'])-len(valid)
        for object_id,obj in enumerate(record['objects']):
            box = obj['bbox_xyxy']
            x1,y1,x2,y2 = box
            if not (0<=x1<x2<=960 and 0<=y1<y2<=540):
                problems.append({'frame':frame_id,'object':object_id,'problem':'invalid_box'})
            if not obj['ignore']:
                total_appearance[obj['appearance']] += 1
                split['appearance'][obj['appearance']] += 1
            local_flags = []
            if obj['ignore']:
                local_flags.append('legacy_ignore_needs_human_decision')
            if x1==0 or x2==960 or y1==0 or y2==540:
                local_flags.append('image_boundary')
            if any(overlap(box,other['bbox_xyxy'])>=.25 for j,other in enumerate(record['objects']) if j!=object_id):
                local_flags.append('bbox_overlap_not_proof_of_occlusion')
            if frame_id in (150,165,180,195,210) and obj['appearance']=='dark_wrapping':
                local_flags.append('inspect_bottom_edge_and_shadow_extent')
            flags.extend(local_flags)
            color = (145,145,145) if obj['ignore'] else tuple(int(v) for v in cv2.cvtColor(np.uint8([[[object_id*29%180,220,255]]]),cv2.COLOR_HSV2BGR)[0,0])
            cv2.rectangle(annotated,(x1,y1),(x2,y2),color,2)
            tag = f'{object_id}' + (' IGNORE?' if obj['ignore'] else ' ?')
            tx,ty = min(x1+3,850),max(18,y1-5)
            cv2.rectangle(annotated,(tx-2,ty-16),(min(960,tx+110),ty+3),(0,0,0),-1)
            cv2.putText(annotated,tag,(tx,ty),cv2.FONT_HERSHEY_SIMPLEX,.52,color,2,cv2.LINE_AA)
            descriptions.append(f'{object_id}: {obj["appearance"]} {box}' + (' IGNORE? VERIFY' if obj['ignore'] else ' UNVERIFIED'))
            object_rows.append({'frame':frame_id,'legacy_split':record['split'],'object_index':object_id,
                                'bbox_xyxy':json.dumps(box),'appearance':obj['appearance'],'legacy_ignore':obj['ignore'],
                                'review_flags':';'.join(local_flags),'decision':'PENDING','corrected_bbox_xyxy':'',
                                'occlusion_level':'UNKNOWN','touching':'UNKNOWN','reviewer':'','reviewed_at':'','notes':''})
        page = np.full((810,1920,3),20,np.uint8)
        page[70:610,:960] = raw
        page[70:610,960:] = annotated
        status = 'LEGACY EVALUATION: KEEP OUT OF TRAINING' if record['split']=='evaluation' else record['split'].upper()
        text_lines(page,[f'Frame {frame_id} | t={frame_id/29.97002997:.2f}s | {status}',
                         'Original at native resolution (left) | assistant draft boxes (right) | NONE HUMAN VERIFIED'],(12,26),scale=.7,step=28)
        for k,description in enumerate(descriptions):
            col,row = k%2,k//2
            text_lines(page,[description],(12+col*960,638+row*24),scale=.52)
        text_lines(page,['Check missing/extra parcels, bounds excluding shadows, cropped objects, and each IGNORE decision.',
                         'Reviewers: enter corrections and occlusion attributes in object_review.csv; additions in frame_review.csv.'],(12,766),scale=.6,step=24)
        preview_name = f'annotation_previews/frame_{frame_id:05d}.jpg'
        if not cv2.imwrite(str(args.output/preview_name),page):
            raise IOError(preview_name)
        tile = cv2.resize(annotated,(640,360))
        heading = np.full((52,640,3),20,np.uint8)
        text_lines(heading,[f'Frame {frame_id} | {record["split"]} | UNVERIFIED',f'{len(valid)} scored + {len(record["objects"])-len(valid)} legacy ignored'],(8,20),scale=.5,step=23)
        tiles.append(np.vstack([heading,tile]))
        frame_rows.append({'frame':frame_id,'legacy_split':record['split'],'preview':preview_name,
                           'decision':'PENDING','missing_parcels_xyxy':'','spurious_objects':'',
                           'reviewer':'','reviewed_at':'','notes':''})
        audit_records.append({'frame':frame_id,'legacy_split':record['split'],'flags':sorted(set(flags)),
                              'annotation_status':'UNVERIFIED','preview':preview_name})
        index_rows.append(f'| {frame_id} | {frame_id/29.97002997:.2f} | {record["split"]} | {len(valid)} | [raw + labels]({preview_name}) | PENDING |')
    for offset in range(0,len(tiles),8):
        subset = tiles[offset:offset+8]
        while len(subset)<8:
            subset.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(subset[k:k+2]) for k in range(0,8,2)])
        cv2.imwrite(str(args.output/f'review_sheet_{offset//8+1}.jpg'),sheet)
    for path,rows in [(object_ledger,object_rows),(frame_ledger,frame_rows)]:
        if not path.exists():
            with path.open('w',newline='',encoding='utf-8') as f:
                writer = csv.DictWriter(f,fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
    audit = {'annotation_sha256':hashlib.sha256(annotations_bytes).hexdigest(),'frames':len(records),
             'scored_instances':sum(not o['ignore'] for r in records for o in r['objects']),
             'ignored_instances':sum(o['ignore'] for r in records for o in r['objects']),
             'independently_human_verified_instances':None,'review_status':'PENDING_INDEPENDENT_HUMAN_REVIEW',
             'appearance_counts':dict(total_appearance),'split_counts':split_counts,
             'invalid_boxes':problems,'image_hash_mismatches':hash_mismatches,'frame_review_triage':audit_records,
             'notes':'Geometry and overlap checks are triage only, not semantic label validation. Existing annotations and images are never changed. CSV ledgers are not overwritten on rerun.'}
    (args.output/'annotation_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    index = '# Dataset research — Human annotation review\n\nAll labels remain **unverified**. Each linked preview preserves the raw image beside the draft boxes at native resolution. Numbers are frame-local annotation indices, not tracking IDs. Grey boxes marked IGNORE? require a human decision.\n\nOpen the native previews and complete `object_review.csv` plus `frame_review.csv`. Do not use the draft labels for training or final accuracy claims. Do not change Classical detection originals; approved corrections should become a new versioned annotation file. Review ledgers are retained on rerun.\n\n'
    index += '\n'.join(f'- [Overview sheet {i}](review_sheet_{i}.jpg)' for i in range(1,6))
    index += '\n\n| Frame | Time s | Legacy split | Scored boxes | Full preview | Human status |\n|---|---:|---|---:|---|---|\n'+'\n'.join(index_rows)+'\n'
    (args.output/'ANNOTATION_REVIEW.md').write_text(index,encoding='utf-8')
    if problems or hash_mismatches:
        raise SystemExit('Integrity failures: inspect annotation_audit.json')
    print(json.dumps({k:audit[k] for k in ['frames','scored_instances','ignored_instances','appearance_counts','review_status']},indent=2))


if __name__=='__main__':
    main()
