"""Extract a deterministic 40-frame annotation subset, without running detection."""
import json
from pathlib import Path

import cv2
import numpy as np


def main():
    root = Path('data/annotations/conveyor')
    root.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture('data/input.mp4')
    selected = set(range(0, 600, 15))
    tiles, manifest = [], []
    index = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if index in selected:
            cv2.imwrite(str(root / f'frame_{index:05d}.jpg'), frame)
            split = 'tune' if index <= 180 else ('evaluation' if index >= 240 else 'guard')
            manifest.append({'frame': index, 'split': split})
            tile = np.zeros((300, 480, 3), np.uint8)
            tile[30:] = cv2.resize(frame, (480, 270))
            cv2.putText(tile, f'FRAME {index} | {split} | coordinates at half size', (5, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, .48, (0, 255, 255), 1)
            for x in range(0, 480, 40):
                cv2.line(tile, (x, 30), (x, 299), (100, 100, 100), 1)
                cv2.putText(tile, str(x), (x + 1, 42), cv2.FONT_HERSHEY_SIMPLEX, .3, (0, 255, 255), 1)
            for y in range(40, 270, 40):
                cv2.line(tile, (0, y + 30), (479, y + 30), (100, 100, 100), 1)
                cv2.putText(tile, str(y), (1, y + 29), cv2.FONT_HERSHEY_SIMPLEX, .3, (0, 255, 255), 1)
            tiles.append(tile)
        index += 1
    cap.release()
    for offset in range(0, len(tiles), 8):
        sheet = np.vstack([np.hstack(tiles[k:k + 2]) for k in range(offset, offset + 8, 2)])
        cv2.imwrite(str(root / f'annotation_sheet_{offset // 8 + 1}.jpg'), sheet)
    (root / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'Extracted {len(manifest)} frames; no detector-generated labels.')


if __name__ == '__main__':
    main()
