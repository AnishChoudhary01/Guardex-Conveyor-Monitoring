"""Exploratory Video inspection masks and background motion; not a parcel detector."""
import json
from pathlib import Path

import cv2
import numpy as np


def main():
    root = Path('reports/video_inspection')
    cap = cv2.VideoCapture('data/input.mp4')
    if not cap.isOpened():
        raise SystemExit('Cannot open data/input.mp4')
    # Include elevated parcel silhouettes as well as the visible belt surface.
    roi = np.zeros((540, 960), np.uint8)
    cv2.fillPoly(roi, [np.array([(0, 70), (959, 125), (959, 475), (0, 270)])], 255)
    mog = cv2.createBackgroundSubtractorMOG2(history=180, varThreshold=25, detectShadows=True)
    targets = {55, 165, 331, 496}
    panels, records, shifts, residuals = [], [], [], []
    previous = None
    count = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        fg = mog.apply(frame)
        if count % 15 == 0:
            # A manually chosen stationary cage/wall patch, away from the belt.
            patch = gray[5:130, 300:450].copy()
            if previous is not None:
                points = cv2.goodFeaturesToTrack(previous, 100, .02, 8)
                if points is not None:
                    nxt, valid, _ = cv2.calcOpticalFlowPyrLK(previous, patch, points, None)
                    back, valid_back, _ = cv2.calcOpticalFlowPyrLK(patch, previous, nxt, None)
                    keep = (valid.ravel() == 1) & (valid_back.ravel() == 1)
                    keep &= np.linalg.norm(back - points, axis=2).ravel() < 1
                    delta = (nxt - points).reshape(-1, 2)[keep]
                    if len(delta) >= 8:
                        shift = np.median(delta, axis=0)
                        shifts.append(shift.tolist())
                        residuals.append(float(np.median(np.linalg.norm(delta - shift, axis=1))))
            previous = patch
        if count in targets:
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            brown = cv2.inRange(hsv, (8, 45, 45), (35, 255, 255)) & roi
            adaptive = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                             cv2.THRESH_BINARY_INV, 31, 7) & roi
            foreground = np.uint8(fg == 255) * 255 & roi
            foreground = cv2.morphologyEx(foreground, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
            labels = ['Original + trial ROI', 'HSV brown only', 'Adaptive threshold', 'MOG2 foreground']
            masks = [None, brown, adaptive, foreground]
            row = []
            record = {'frame': count}
            for label, mask in zip(labels, masks):
                panel = frame.copy() if mask is None else cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
                if mask is None:
                    contours, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(panel, contours, -1, (0, 255, 255), 2)
                else:
                    components, _, stats, _ = cv2.connectedComponentsWithStats(mask)
                    record[label + '_components_area_ge_400'] = int(sum(stats[1:, cv2.CC_STAT_AREA] >= 400))
                    cv2.imwrite(str(root / f'probe_{count:05d}_{label.split()[0].lower()}.png'), mask)
                panel = cv2.resize(panel, (480, 270))
                cv2.rectangle(panel, (0, 0), (480, 30), (0, 0, 0), -1)
                cv2.putText(panel, f'{count / cap.get(cv2.CAP_PROP_FPS):.2f}s {label}', (5, 22),
                            cv2.FONT_HERSHEY_SIMPLEX, .52, (0, 255, 255), 1)
                row.append(panel)
            panels.append(np.hstack(row))
            records.append(record)
        count += 1
    cap.release()
    cv2.imwrite(str(root / 'feasibility_comparison.jpg'), np.vstack(panels))
    results = {'frames_processed': count, 'trial_roi_vertices': [[0,70],[959,125],[959,475],[0,270]],
               'probe_component_counts_not_object_counts': records,
               'background_patch_xywh': [300, 5, 150, 125],
               'background_sample_interval_frames': 15,
               'background_valid_pairs': len(shifts),
               'background_pair_median_dx_dy_pixels': np.median(shifts, axis=0).tolist() if shifts else None,
               'background_pair_shift_norm_p95_pixels': float(np.percentile(np.linalg.norm(shifts, axis=1), 95)) if shifts else None,
               'background_feature_residual_median_pixels': float(np.median(residuals)) if residuals else None,
               'limitations': 'Exploratory thresholds only. No labels, accuracy, or production detector. Background motion uses one patch, not full camera calibration.'}
    (root / 'feasibility_probes.json').write_text(json.dumps(results, indent=2) + '\n')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
