"""Optional CPU evaluation of a completed Colab result bundle; no training."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from parcel_detector.local import reference_annotations,evaluate_video,rescore_classical
from parcel_detector.acquire import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True,help='Extracted Colab result directory')
    parser.add_argument('--video',type=Path,default=Path('data/input.mp4'))
    parser.add_argument('--output',type=Path,default=Path('reports/parcel_detection/local_cpu'))
    parser.add_argument('--objects',type=Path,default=Path('reports/dataset_research/object_review.csv'))
    parser.add_argument('--frames',type=Path,default=Path('reports/dataset_research/frame_review.csv'))
    args = parser.parse_args()
    expected = json.loads(Path('reports/classical_detection/artifact_audit.json').read_text())['input_sha256']
    if sha256(args.video)!=expected:
        raise SystemExit('Wrong original video: do not apply the preserved frame-index annotations to a different recording.')
    config = json.loads(Path('reports/classical_detection/selected_config.json').read_text())
    candidate = json.loads((args.run/'selected_inference.json').read_text())['selected']
    if candidate['backend']=='torch':
        candidate['path'] = str(args.run/'weights'/'best.pt')
    else:
        candidate['path'] = str(args.run/'exports'/str(candidate['imgsz'])/'best.onnx')
    if not Path(candidate['path']).exists():
        raise SystemExit('Trained artifact missing; run the Colab notebook first.')
    labels,status = reference_annotations('data/annotations/conveyor/annotations.json',args.objects,args.frames)
    print('Local label status:',status['status'])
    results = evaluate_video(args.video,config,candidate,labels,status,args.output)
    rescore_classical('reports/classical_detection/evaluation.json',labels,status,args.output)
    print(json.dumps([{'mode':r['mode'],'metrics':r['metrics']['by_legacy_split']['evaluation'],
                       'pipeline_fps':r['timing']['pipeline_fps']} for r in results],indent=2))


if __name__=='__main__': main()
