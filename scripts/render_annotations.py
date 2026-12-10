"""Render the authored labels for visual quality review."""
import json
from pathlib import Path

import cv2
import numpy as np


def main():
    root = Path('data/annotations/conveyor')
    records = json.loads((root / 'annotations.json').read_text())['frames']
    tiles = []
    for record in records:
        image = cv2.imread(str(root / record['image']))
        for k, obj in enumerate(record['objects']):
            x1,y1,x2,y2 = obj['bbox_xyxy']
            color = (0, 200, 255) if obj['ignore'] else (0, 255, 0)
            cv2.rectangle(image, (x1,y1), (x2,y2), color, 2)
            cv2.putText(image, str(k), (x1+3,y1+16), cv2.FONT_HERSHEY_SIMPLEX, .5, color, 1)
        cv2.putText(image, f"frame {record['frame']} | {record['split']}", (10,30), cv2.FONT_HERSHEY_SIMPLEX,.7,(0,255,255),2)
        cv2.imwrite(str(root / f"labelled_{record['frame']:05d}.jpg"), image)
        tiles.append(cv2.resize(image,(480,270)))
    for offset in range(0,40,8):
        sheet = np.vstack([np.hstack(tiles[k:k+2]) for k in range(offset,offset+8,2)])
        cv2.imwrite(str(root / f'label_review_{offset//8+1}.jpg'),sheet)


if __name__ == '__main__':
    main()
