"""Video inspection only: inspect video metadata and save representative frames."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path('data/input.mp4'))
    parser.add_argument('--output', type=Path, default=Path('reports/video_inspection'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(args.input))
    if not cap.isOpened():
        raise SystemExit(f'Cannot open {args.input}')
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 0:
        cap.release()
        raise SystemExit('Video has no valid nominal frame rate; inspect timestamps separately.')
    declared_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    targets = set(np.linspace(0, max(0, declared_count - 1), 12).round().astype(int))
    samples, brightness = [], []
    index = 0
    width = height = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        height, width = frame.shape[:2]
        if index in targets:
            path = args.output / f'frame_{index:05d}.jpg'
            cv2.imwrite(str(path), frame)
            thumb = cv2.resize(frame, (480, round(height * 480 / width)))
            cv2.putText(thumb, f'{index / fps:.2f}s | frame {index}', (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 255, 255), 2)
            samples.append(thumb)
        brightness.append(float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean()))
        index += 1
    cap.release()
    if not index:
        raise SystemExit('Video opened but no frames could be decoded.')
    metadata = {
        'input': str(args.input), 'opencv_version': cv2.__version__,
        'width': width, 'height': height, 'fps_metadata': fps,
        'frame_count_metadata': declared_count, 'frames_decoded': index,
        'duration_seconds_frame_count_over_fps': index / fps if fps else None,
        'last_frame_time_seconds_at_nominal_fps': (index - 1) / fps if fps else None,
        'whole_frame_gray_mean_range': [min(brightness), max(brightness)],
        'note': 'Whole-frame brightness varies with scene content; not an illumination measurement.',
    }
    (args.output / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    if samples:
        blank = np.zeros_like(samples[0])
        samples += [blank] * ((-len(samples)) % 3)
        sheet = np.vstack([np.hstack(samples[i:i+3]) for i in range(0, len(samples), 3)])
        cv2.imwrite(str(args.output / 'contact_sheet.jpg'), sheet)
    print(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()
