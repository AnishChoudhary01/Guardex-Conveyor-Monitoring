"""Original conveyor video: YOLO + sparse optical-flow tracking, counting and px/s."""
import argparse
import csv
import json
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from conveyor.geometry import area, intersection, iou, polygon_mask, transform_boxes
from conveyor.stabilization import BackgroundStabilizer
from parcel_detector.inference import Detector


def center(box):
    return (np.asarray(box[:2]) + box[2:]) / 2


class ParcelBoxes:
    """Conservative face-box grouping using geometry and the pixels between boxes."""
    def __init__(self, image, belt_lab=(118,126,138)):
        self.lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
        self.edges = cv2.Canny(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), 45, 110)
        self.belt_lab = np.asarray(belt_lab, float)*[.5,1,1]
        self.cache = {}
        self.surface_cache = {}
        light, aa, bb = cv2.split(self.lab)
        # Additional evidence for the light/warm carton faces in this footage.
        # Other appearances retain the conservative geometry/bridge checks.
        masks = [(light > 160) & (np.abs(aa-128) < 17) & (np.abs(bb-128) < 19),
                 (light > 70) & (bb > 145) & (aa > 118)]
        self.surfaces = [cv2.connectedComponentsWithStats(cv2.morphologyEx(
            mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3,3),np.uint8)))[1:3] for mask in masks]

    def surface(self, box):
        key = tuple(np.round(box,1))
        if key in self.surface_cache: return self.surface_cache[key]
        h,w = self.edges.shape
        x1,y1,x2,y2 = np.round(box).astype(int)
        y1 += max(0,int(.4*(y2-y1)))  # Do not anchor a tall box to background above a parcel.
        x1,y1,x2,y2 = max(0,x1),max(0,y1),min(w,x2),min(h,y2)
        best, score = None, 0
        if x2>x1 and y2>y1:
            for kind,(labels,stats) in enumerate(self.surfaces):
                counts = np.bincount(labels[y1:y2,x1:x2].ravel(),minlength=len(stats))
                for label in np.argsort(counts[1:])[-3:]+1:
                    x,y,ww,hh,pixels = stats[label]
                    if counts[label] < max(12,.08*(x2-x1)*(y2-y1)): continue
                    if pixels < 80 or ww > .65*w or hh > .8*h: continue
                    if abs(y+hh-box[3]) > .3*max(hh,box[3]-box[1]): continue
                    if counts[label] > score: best,score = (kind,int(label),(x,y,x+ww,y+hh)),counts[label]
        self.surface_cache[key] = best
        return best

    def shared_surface(self, a, b):
        first,second = self.surface(a),self.surface(b)
        return first[2] if first is not None and second is not None and first[:2]==second[:2] else None

    def feature_mask(self, box):
        surface = self.surface(box)
        if surface is None: return None
        return ((self.surfaces[surface[0]][0] == surface[1]).astype(np.uint8)*255)

    def same_parcel(self, a, b):
        key = tuple(sorted((tuple(np.round(a,1)),tuple(np.round(b,1)))))
        if key not in self.cache:
            self.cache[key] = self._same_parcel(a,b)
        return self.cache[key]

    def _same_parcel(self, a, b):
        a, b = np.asarray(a), np.asarray(b)
        wa, ha = a[2:]-a[:2]; wb, hb = b[2:]-b[:2]
        if min(wa, ha, wb, hb) < 6:
            return False
        vertical_overlap = max(0, min(a[3], b[3])-max(a[1], b[1]))
        if vertical_overlap/min(ha, hb) < .55 or abs(a[3]-b[3]) > .45*max(ha, hb):
            return False
        contained = intersection(a, b)/max(1., min(area(a), area(b)))
        # A label/face almost wholly inside an aligned object is not a new parcel.
        if contained > .65 and abs(a[3]-b[3]) < .22*max(ha,hb):
            return True
        surface_region = self.shared_surface(a,b)
        gap = max(0, max(a[0], b[0])-min(a[2], b[2]))
        if surface_region is None and gap > min(24, max(6, .65*min(wa, wb))):
            return False
        left, right = sorted((a, b), key=lambda box:center(box)[0])
        x1, x2 = int(center(left)[0]), int(center(right)[0])
        y1, y2 = int(max(a[1], b[1])), int(min(a[3], b[3]))
        h, w = self.edges.shape
        x1, x2 = max(0, x1), min(w, x2)
        y1, y2 = max(0, y1), min(h, y2)
        if x2-x1 < 4 or y2-y1 < 6:
            return False
        # Each column must continue the same surface. A narrow exposed-belt gap
        # remains visible here instead of disappearing into a whole-strip median.
        strip = self.lab[y1+(y2-y1)//6:y2-(y2-y1)//6, x1:x2]
        for band in ([] if surface_region is not None else np.array_split(strip, 3, axis=0)):
            profile = np.median(band, axis=0)
            profile[:, 0] *= .5  # Tolerate shading between faces of the same carton.
            end_width = max(1,len(profile)//6)
            first, last = np.median(profile[:end_width],axis=0), np.median(profile[-end_width:],axis=0)
            if np.linalg.norm(first[1:]-last[1:]) > 25:
                return False
            # Ink/address labels are internal texture, not an exposed-belt gap.
            gap_pixels = np.linalg.norm(profile-self.belt_lab, axis=1) < 14
            if min(np.linalg.norm(first-self.belt_lab),np.linalg.norm(last-self.belt_lab)) > 18 and \
                    np.convolve(gap_pixels.astype(int), np.ones(3, int), mode='valid').max(initial=0) >= 3:
                return False
        # A long seam spanning the union height is evidence of separate touching
        # parcels. Short print edges and a carton crease ending at its top face
        # do not, by themselves, split an object.
        top, bottom = max(0,int(min(a[1],b[1]))), min(h,int(max(a[3],b[3])))
        if surface_region is not None:
            top,bottom = min(top,surface_region[1]),max(bottom,surface_region[3])
        height = bottom-top
        seam = self.edges[top:bottom, x1:x2]
        # Connected edges also catch an occlusion boundary that bends rather
        # than forming one straight line between neighboring parcels.
        margin = max(2,int(.25*min(wa,wb)))
        connected = cv2.dilate(self.edges[top:bottom,max(0,x1-margin):min(w,x2+margin)],
                               np.ones((3,3),np.uint8))
        _, _, stats, _ = cv2.connectedComponentsWithStats(connected)
        if any(s[cv2.CC_STAT_HEIGHT] >= .85*height and s[cv2.CC_STAT_WIDTH] < .8*height
               for s in stats[1:]):
            return False
        lines = cv2.HoughLinesP(seam, 1, np.pi/180, max(12,int(.45*height)),
            minLineLength=max(10,int(.78*height)), maxLineGap=3)
        if lines is not None:
            for xx1, yy1, xx2, yy2 in lines[:,0]:
                if abs(yy2-yy1) >= .78*height and abs(xx2-xx1) < .7*abs(yy2-yy1):
                    return False
        return True

    def merge(self, boxes):
        groups = [np.asarray(box, float) for box in sorted(boxes, key=area, reverse=True)]
        changed = True
        while changed:
            changed = False
            for i in range(len(groups)):
                for j in range(i+1, len(groups)):
                    if self.same_parcel(groups[i], groups[j]):
                        groups[i] = np.r_[np.minimum(groups[i][:2],groups[j][:2]),
                                          np.maximum(groups[i][2:],groups[j][2:])]
                        groups.pop(j); changed = True
                        break
                if changed: break
        return groups


class Track:
    def __init__(self, identity, box, t):
        self.id, self.box = identity, np.asarray(box, float)
        self.points = None
        self.history = deque(maxlen=90)
        self.speeds = []
        self.hits, self.last_seen, self.observed = 0, t, True
        self.armed, self.counted, self.cross_time = False, False, None
        self.previous_side, self.previous_time = None, None
        self.speed_at_crossing = None
        self.duplicate_of = None

    def velocity(self, window):
        if not self.history:
            return None
        recent = [(t, p) for t, p in self.history if t >= self.history[-1][0] - window]
        if len(recent) < 4 or recent[-1][0] - recent[0][0] < .15:
            return None
        times = np.array([r[0] for r in recent]); times -= times.mean()
        positions = np.array([r[1] for r in recent])
        return (times[:, None] * positions).sum(axis=0) / np.dot(times, times)


def seed_points(gray, raw_box, support=None):
    x1, y1, x2, y2 = np.round(raw_box).astype(int)
    h, w = gray.shape
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    y1 += int(.35*(y2-y1))  # Parcel body, not background above an oversized face box.
    if x2-x1 < 6 or y2-y1 < 6:
        return None
    mask = None if support is None else support[y1:y2,x1:x2]
    points = cv2.goodFeaturesToTrack(gray[y1:y2, x1:x2], 30, .02, 4, mask=mask)
    return None if points is None else points + np.float32([x1, y1])


def propagate(tracks, previous_gray, gray, previous_inverse, inverse, dt, window):
    """Track parcel surface features; camera compensation precedes speed measurement."""
    groups = [(tr, tr.points) for tr in tracks if tr.points is not None and len(tr.points) >= 4]
    for tr in tracks:
        tr.observed = False
    updated = set()
    if previous_gray is not None and groups:
        old = np.concatenate([p for _, p in groups]).astype(np.float32)
        new, valid, _ = cv2.calcOpticalFlowPyrLK(previous_gray, gray, old, None,
            winSize=(21, 21), maxLevel=2)
        if new is not None:
            back, back_valid, _ = cv2.calcOpticalFlowPyrLK(gray, previous_gray, new, None,
                winSize=(21, 21), maxLevel=2)
            good = (valid.ravel() == 1) & (back_valid.ravel() == 1)
            good &= np.linalg.norm(back-old, axis=2).ravel() < 1.
            good &= np.isfinite(new).all(axis=(1, 2))
            good &= (new[:, 0, 0] >= 0) & (new[:, 0, 0] < gray.shape[1])
            good &= (new[:, 0, 1] >= 0) & (new[:, 0, 1] < gray.shape[0])
            delta = cv2.transform(new, inverse) - cv2.transform(old, previous_inverse)
            offset = 0
            for tr, points in groups:
                region = slice(offset, offset+len(points)); offset += len(points)
                keep = good[region].copy()
                motion = delta[region, 0]
                if keep.sum() >= 4:
                    median = np.median(motion[keep], axis=0)
                    keep &= np.linalg.norm(motion-median, axis=1) < 2.5
                if keep.sum() >= 4:
                    shift = np.median(motion[keep], axis=0)
                    tr.box += np.tile(shift, 2)
                    tr.points, tr.observed = new[region][keep], True
                    updated.add(tr.id)
                else:
                    tr.points = None
    for tr in tracks:
        if tr.id not in updated:
            velocity = tr.velocity(window)
            if velocity is not None:
                tr.box += np.tile(velocity * dt, 2)


def associate(tracks, proposals, gray, t, box_filter=None, matrix=None):
    """Greedy one-to-one matching to flow-predicted boxes; no extra tracker dependency."""
    pairs = []
    for ti, tr in enumerate(tracks):
        for di, (box, raw) in enumerate(proposals):
            distance = np.linalg.norm(center(tr.box)-center(box))
            overlap = iou(tr.box, box)
            if distance < 40 or overlap > .15:
                if box_filter is not None and not box_filter.same_parcel(raw,transform_boxes([tr.box],matrix)[0]):
                    continue  # Nearby background/neighbor parcels must not steal this detection.
                pairs.append((distance + 25*(1-overlap), ti, di))
    used_tracks, used_detections = set(), set()
    for _, ti, di in sorted(pairs):
        if ti in used_tracks or di in used_detections:
            continue
        tr = tracks[ti]; box, raw_box = proposals[di]
        if not tr.observed:
            if np.linalg.norm(center(tr.box)-center(box)) > 15:
                tr.history.clear()  # A box correction is not a physical velocity measurement.
            tr.box = np.array(box)
        if tr.points is None or len(tr.points) < 8:
            tr.points = seed_points(gray, raw_box, None if box_filter is None else box_filter.feature_mask(raw_box))
        tr.observed = True
        used_tracks.add(ti); used_detections.add(di)
    return used_detections


def reconcile_face_tracks(tracks, proposals, box_filter, matrix):
    """Retire duplicate face IDs only with shared current image/detection support.

    Keep the surviving motion history and anchor unchanged: a larger detection
    union must not be interpreted as displacement or another line crossing.
    """
    changed = True
    while changed:
        changed = False
        for i, a in enumerate(tracks):
            for j in range(i+1, len(tracks)):
                b = tracks[j]
                # Never retrospectively merge two already counted parcels as
                # their apparent boxes converge near the perspective/exit edge.
                if a.counted and b.counted: continue
                raw_a, raw_b = transform_boxes([a.box, b.box], matrix)
                if not box_filter.same_parcel(raw_a, raw_b): continue
                if box_filter.shared_surface(raw_a,raw_b) is None and not any(
                        box_filter.same_parcel(raw, raw_a) and box_filter.same_parcel(raw, raw_b)
                        for _, raw in proposals): continue
                survivor, duplicate = sorted((a, b), key=lambda tr:(tr.counted, area(tr.box), tr.hits), reverse=True)
                duplicate.duplicate_of = survivor.id
                tracks.remove(duplicate)
                changed = True
                break
            if changed: break
    return tracks


def observe(tr, t, line_x, scale, window):
    """Count observed right-to-left crossings once; predictions alone cannot count."""
    tr.last_seen, tr.hits = t, tr.hits+1
    tr.history.append((t, center(tr.box).copy()))
    side = line_x - center(tr.box)[0]  # Positive after crossing toward the left.
    if side < -4 and not tr.counted:
        tr.armed = True
        tr.cross_time = None
    if not tr.counted and tr.previous_side is not None and tr.previous_side < 0 <= side:
        fraction = -tr.previous_side / (side-tr.previous_side)
        tr.cross_time = tr.previous_time + fraction*(t-tr.previous_time)
    velocity = tr.velocity(window)
    if velocity is not None:
        tr.speeds.append(float(np.linalg.norm(velocity)/scale))
    crossed = tr.armed and not tr.counted and side > 4 and tr.hits >= 3
    if crossed:
        tr.counted = True
        tr.cross_time = t if tr.cross_time is None else tr.cross_time
        tr.speed_at_crossing = None if velocity is None else float(np.linalg.norm(velocity)/scale)
    tr.previous_side, tr.previous_time = side, t
    return crossed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path('data/input.mp4'))
    parser.add_argument('--model', type=Path, default=Path('artifacts/parcel_detector/run_20261210_120217_utc/exports/640/best.onnx'))
    parser.add_argument('--output', type=Path, default=Path('output'))
    parser.add_argument('--line-x', type=float, default=360, help='Vertical counting line in first-frame native pixels')
    parser.add_argument('--confidence', type=float, default=.25)
    parser.add_argument('--detect-every', type=int, default=3)
    parser.add_argument('--max-gap', type=float, default=.6, help='Prediction-only lifetime in video seconds')
    parser.add_argument('--speed-window', type=float, default=.8)
    parser.add_argument('--show', action='store_true')
    args = parser.parse_args()
    if args.detect_every < 1 or args.max_gap <= 0 or args.speed_window < .15:
        parser.error('Use detect-every >= 1, max-gap > 0 and speed-window >= 0.15')
    cv2.setNumThreads(1); cv2.setRNGSeed(42)
    args.output.mkdir(parents=True, exist_ok=True)
    config = json.loads(Path('reports/classical_detection/selected_config.json').read_text())
    cap = cv2.VideoCapture(str(args.input)); ok, first = cap.read()
    if not ok: raise SystemExit(f'Cannot read {args.input}')
    fps = cap.get(cv2.CAP_PROP_FPS)
    h, w = first.shape[:2]
    if [w, h] != config['reference_size'] or not np.isfinite(fps) or fps <= 0:
        raise SystemExit('This configuration requires the original 960x540 video with valid FPS.')
    if not 0 < args.line_x < w: parser.error('line-x must be inside the video')
    scale = config['processing_width']/w
    size = (config['processing_width'], round(h*scale))
    stabilizer = BackgroundStabilizer(cv2.resize(first, size, interpolation=cv2.INTER_AREA), config['stabilization'], scale)
    belt = polygon_mask((size[1], size[0]), [config['roi']['belt_polygon']], scale)
    detector = Detector(args.model, 640, 'onnx', threads=1)
    direction = np.array(config['motion_direction'], float); direction /= np.linalg.norm(direction)
    header_height = 104
    writer = cv2.VideoWriter(str(args.output/'annotated.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h+header_height))
    if not writer.isOpened(): raise SystemExit('Cannot open output video writer')
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    tracks, all_tracks, belt_samples = [], [], []
    previous_gray, previous_inverse, previous_t = None, np.eye(2, 3), None
    total, index, invalid_fits, fallback_timestamps = 0, 0, 0, 0
    while True:
        ok, frame = cap.read()
        if not ok: break
        t = cap.get(cv2.CAP_PROP_POS_MSEC)/1000
        if not np.isfinite(t) or (previous_t is not None and t <= previous_t):
            t = index/fps; fallback_timestamps += 1
        if previous_t is not None and t <= previous_t:
            raise RuntimeError('Non-monotonic video timestamps')
        dt = 0 if previous_t is None else t-previous_t
        small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        matrix, quality = stabilizer.update(small); inverse = cv2.invertAffineTransform(matrix)
        tracks = [tr for tr in tracks if t-tr.last_seen <= args.max_gap]
        if quality['valid']:
            propagate(tracks, previous_gray, gray, previous_inverse, inverse, dt, args.speed_window)
            if index % args.detect_every == 0:
                detections = detector.predict(frame, args.confidence, .4)
                box_filter = ParcelBoxes(small, config['belt_lab_from_tuning_sample'])
                raw_boxes = box_filter.merge([np.asarray(raw)*scale for raw in detections['boxes']])
                proposals = []
                for raw_small in raw_boxes:
                    box = transform_boxes([raw_small], inverse)[0]
                    x, y = round((box[0]+box[2])/2), round(box[3]-2)
                    if not (0 <= x < size[0] and 0 <= y < size[1] and belt[y, x]): continue
                    proposals.append((box, raw_small))
                tracks = reconcile_face_tracks(tracks, proposals, box_filter, matrix)
                used = associate(tracks, proposals, gray, t, box_filter, matrix)
                for di, (box, raw) in enumerate(proposals):
                    if di in used: continue
                    if any(box_filter.same_parcel(raw, transform_boxes([tr.box], matrix)[0])
                           for tr in tracks): continue
                    tr = Track(len(all_tracks)+1, box, t)
                    tr.points = seed_points(gray, raw, box_filter.feature_mask(raw))
                    tracks.append(tr); all_tracks.append(tr)
            for tr in tracks:
                if tr.observed: total += int(observe(tr, t, args.line_x*scale, scale, args.speed_window))
        else:
            invalid_fits += 1
            for tr in tracks: tr.observed = False
        velocities = {tr.id:tr.velocity(args.speed_window) for tr in tracks}
        positive = [float(np.dot(v, direction)/scale) for tr in tracks
                    if tr.observed and (v := velocities[tr.id]) is not None and np.dot(v, direction)/scale > 10]
        moving_consensus = float(np.median(positive)) if len(positive) >= 2 else None
        stationary_background = {tr.id for tr in tracks if moving_consensus is not None
            and (v := velocities[tr.id]) is not None and abs(np.dot(v, direction)/scale) < .15*moving_consensus}
        moving = []
        for tr in tracks:
            velocity = velocities[tr.id]
            if tr.observed and tr.hits >= 3 and velocity is not None and tr.id not in stationary_background:
                moving.append(float(np.dot(velocity, direction)/scale))
        belt_speed = float(np.median(moving)) if moving else None
        if belt_speed is not None: belt_samples.append(belt_speed)
        line_y = np.asarray(config['roi']['parcel_polygon'])[:, 1]*scale
        line = cv2.transform(np.float32([[[args.line_x*scale, line_y.min()], [args.line_x*scale, line_y.max()]]]), matrix)[0]/scale
        cv2.line(frame, tuple(np.round(line[0]).astype(int)), tuple(np.round(line[1]).astype(int)), (0, 230, 255), 2)
        for tr in tracks:
            if tr.hits < 3 or tr.id in stationary_background: continue
            raw = transform_boxes([tr.box], matrix, scale, bounds=(w, h))[0]
            x1, y1, x2, y2 = map(round, raw)
            color = (40, 220, 40) if tr.observed else (160, 160, 160)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            velocity = tr.velocity(args.speed_window)
            speed = 'N/A' if velocity is None else f'{np.linalg.norm(velocity)/scale:.1f} px/s'
            label = f'#{tr.id} {"~" if not tr.observed else ""}{speed}'
            cv2.rectangle(frame, (max(0, x1), max(0, y1-21)), (min(w, x1+150), max(21, y1)), (20,20,20), -1)
            cv2.putText(frame, label, (max(0, x1), max(16, y1-5)), cv2.FONT_HERSHEY_SIMPLEX, .47, color, 1, cv2.LINE_AA)
        header = np.full((header_height, w, 3), 20, np.uint8)
        belt_text = 'N/A - no measured tracks' if belt_speed is None else f'{belt_speed:.1f} px/s'
        for row, text in enumerate((f'TOTAL PASSED (estimated): {total}    |    BELT SPEED: {belt_text}',
                'Each ID shows object speed | green: observed/flow tracked | gray: predicted only',
                f't={t:.2f}s | native reference pixels/second | belt assumes no slip | right to left')):
            cv2.putText(header, text, (12, 27+30*row), cv2.FONT_HERSHEY_SIMPLEX, .57, (245, 245, 245), 1, cv2.LINE_AA)
        result = np.vstack((header, frame)); writer.write(result)
        if args.show:
            cv2.imshow('Conveyor count and speeds', result)
            if cv2.waitKey(1) & 255 == ord('q'): break
        previous_gray, previous_inverse, previous_t = gray, inverse, t
        index += 1
        if index % 120 == 0: print(f'{index} frames | estimated line crossings: {total}', flush=True)
    cap.release(); writer.release(); cv2.destroyAllWindows()
    rows = [{'track_id':tr.id, 'passed_line':tr.counted, 'crossing_video_seconds':tr.cross_time if tr.counted else None,
             'speed_at_crossing_px_s':tr.speed_at_crossing,
             'median_object_speed_px_s':float(np.median(tr.speeds)) if tr.speeds else None}
            for tr in all_tracks if tr.hits >= 3 and tr.duplicate_of is None]
    with (args.output/'objects.csv').open('w', newline='') as f:
        fields = ['track_id','passed_line','crossing_video_seconds','speed_at_crossing_px_s','median_object_speed_px_s']
        csv_writer = csv.DictWriter(f, fieldnames=fields); csv_writer.writeheader(); csv_writer.writerows(rows)
    summary = {'input':str(args.input), 'frames':index, 'source_fps':fps, 'native_size':[w,h],
        'estimated_total_passed':total, 'units':'first-frame native reference pixels/second',
        'median_belt_speed_px_s':float(np.median(belt_samples)) if belt_samples else None,
        'invalid_camera_frames':invalid_fits, 'fps_timestamp_fallback_frames':fallback_timestamps,
        'line_reference_x':args.line_x, 'confidence':args.confidence, 'detect_every':args.detect_every,
        'no_slippage_assumed':True, 'count_verified':False,
        'limitations':'Unseen parcels cannot initialize tracks. Partial boxes, identity switches and touching parcels can miscount. Perspective affects pixel speeds; no physical calibration.'}
    (args.output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
