"""IoU matching and explicitly defined diagnostics; no SciPy dependency."""
from collections import Counter

import numpy as np

from .geometry import area,intersection,iou


def evaluate_frame(predictions, objects, threshold=.5, ignore_coverage=.5):
    truth = [o for o in objects if not o['ignore']]
    ignored = [o['bbox_xyxy'] for o in objects if o['ignore']]
    overlap = np.array([[iou(p,o['bbox_xyxy']) for o in truth] for p in predictions])
    # Maximum-cardinality bipartite matching, with high-IoU neighbours tried first.
    # This maximizes TP count at the specified threshold; it is not COCO AP.
    neighbours = [sorted([g for g in range(len(truth)) if overlap[p,g]>=threshold],
                         key=lambda g:overlap[p,g],reverse=True) for p in range(len(predictions))]
    owner = {}
    def augment(p,visited):
        for g in neighbours[p]:
            if g in visited:
                continue
            visited.add(g)
            if g not in owner or augment(owner[g],visited):
                owner[g] = p
                return True
        return False
    for p in sorted(range(len(predictions)),key=lambda p:max([overlap[p,g] for g in neighbours[p]],default=0),reverse=True):
        augment(p,set())
    matched_predictions = set(owner.values())
    excluded = {p for p,box in enumerate(predictions) if p not in matched_predictions and
                any(intersection(box,ignore)/max(1e-9,area(box))>=ignore_coverage for ignore in ignored)}
    false_positives = [p for p in range(len(predictions)) if p not in matched_predictions and p not in excluded]
    duplicates = sum(any(overlap[p,g]>=threshold for g in owner) for p in false_positives)
    # Structural merge flag: a prediction covers >=50% of two labelled parcels,
    # with each parcel representing >=10% of its area. Not all merges are FP.
    merges = sum(sum(intersection(p,o['bbox_xyxy'])/max(1e-9,area(o['bbox_xyxy']))>=.5 and
                     area(o['bbox_xyxy'])/max(1e-9,area(p))>=.1 for o in truth)>=2
                 for k,p in enumerate(predictions) if k not in excluded)
    return {'tp':len(owner),'fp':len(false_positives),'fn':len(truth)-len(owner),
            'merged_detections':int(merges),'duplicate_detections':int(duplicates),
            'ignored_predictions':len(excluded),'ground_truth':len(truth),
            'matched_ious':[float(overlap[p,g]) for g,p in owner.items()],
            'matched_pairs':[[p,g] for g,p in owner.items()],
            'matched_by_appearance':dict(Counter(truth[g]['appearance'] for g in owner)),
            'truth_by_appearance':dict(Counter(o['appearance'] for o in truth))}


def summarize(records):
    keys = ('tp','fp','fn','merged_detections','duplicate_detections','ignored_predictions','ground_truth')
    result = {k:sum(r[k] for r in records) for k in keys}
    tp,fp,fn = result['tp'],result['fp'],result['fn']
    result.update(frames=len(records),precision=tp/(tp+fp) if tp+fp else 0.,
                  recall=tp/(tp+fn) if tp+fn else 0.,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.)
    scores = [v for r in records for v in r['matched_ious']]
    result['mean_matched_iou'] = float(np.mean(scores)) if scores else None
    totals,matched = Counter(),Counter()
    for r in records:
        totals.update(r['truth_by_appearance'])
        matched.update(r['matched_by_appearance'])
    result['recall_by_appearance'] = {k:{'matched':matched[k],'total':n,'recall':matched[k]/n} for k,n in totals.items()}
    return result
