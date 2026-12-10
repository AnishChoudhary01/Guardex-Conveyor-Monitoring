"""Evaluate returned Colab artifacts locally; never trains or opens external test images."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from parcel_detector.acquire import sha256
from parcel_detector.experiment import benchmark_and_select,save_json
from parcel_detector.inference import environment
from parcel_detector.local import benchmark_pipelines,evaluate_video,reference_annotations,rescore_classical
from parcel_detector.reporting import prefer_pipeline_timing,table_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--data',type=Path,default=Path('data/parcel_dataset/package_detection'))
    parser.add_argument('--output',type=Path,default=Path('reports/parcel_detection/returned_run'))
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    runtime_cache = Path('artifacts/parcel_detector/runtime_cache').resolve()
    (runtime_cache/'ultralytics/Ultralytics').mkdir(parents=True,exist_ok=True)
    (runtime_cache/'matplotlib').mkdir(parents=True,exist_ok=True)
    os.environ.setdefault('YOLO_CONFIG_DIR',str(runtime_cache/'ultralytics'))
    os.environ.setdefault('MPLCONFIGDIR',str(runtime_cache/'matplotlib'))
    os.environ.setdefault('YOLO_AUTOINSTALL','false')
    weights = args.run/'weights/best.pt'
    training = json.loads((args.run/'training_summary.json').read_text())
    assert sha256(weights)==training['sha256'],'Checkpoint checksum mismatch'
    previous_receipt = args.output/'artifact_verification.json'
    if previous_receipt.exists() and json.loads(previous_receipt.read_text())['training_summary']['sha256']!=training['sha256']:
        raise SystemExit('This output contains another checkpoint. Supply a fresh --output directory to preserve the prior experiment.')
    bundle = json.loads(Path('reports/parcel_detection/dataset_bundle.json').read_text())
    assert sha256(args.run/'integrity_manifest.json')==bundle['integrity_manifest_sha256'],'Different prepared dataset manifest'
    assert sha256(args.run/'approved_training_config.json')==bundle['approved_training_config_sha256'],'Different approved configuration'
    manifest = json.loads((args.run/'onnx_exports.json').read_text())
    exports = {size:args.run/f'exports/{size}/best.onnx' for size in (640,512,416)}
    import onnx
    for size,path in exports.items():
        assert sha256(path)==manifest[str(size)]['sha256'],'ONNX checksum mismatch'
        onnx.checker.check_model(onnx.load(str(path)))
    video = Path('data/input.mp4')
    expected = json.loads(Path('reports/classical_detection/artifact_audit.json').read_text())['input_sha256']
    assert sha256(video)==expected,'Video checksum mismatch'
    counts = {split:len(list((args.data/'images'/split).glob('*'))) for split in ('train','val','test')}
    assert counts=={'train':1638,'val':267,'test':292},counts
    # A separate portable YAML changes paths only; prepared dataset/splits stay unchanged.
    yaml = args.output/'data_local.yaml'
    yaml.write_text('path: '+json.dumps(args.data.resolve().as_posix())+'\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: parcel\n')
    save_json(args.output/'artifact_verification.json',{
        'training_summary':training,'checkpoint_sha256_verified':True,'onnx_hashes_and_graphs_verified':True,
        'dataset_split_counts':counts,'source_video_sha256':expected,
        'stabilization_config_sha256':sha256('reports/classical_detection/selected_config.json'),
        'external_test_used_for_selection':False,'local_fine_tuning_executed':False})
    (args.output/'pip_freeze.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True))
    (args.output/'requirements-cpu-measured.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','list','--format=freeze'],text=True))
    hardware = environment()
    if sys.platform=='win32':
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
            hardware['cpu_model'] = winreg.QueryValueEx(key,'ProcessorNameString')[0].strip()
        import ctypes
        class MemoryStatus(ctypes.Structure):
            _fields_ = [('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(x,ctypes.c_ulonglong) for x in (
                'total_phys','avail_phys','total_page','avail_page','total_virtual','avail_virtual','avail_extended')]
        memory = MemoryStatus(); memory.length = ctypes.sizeof(memory)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory))
        hardware['physical_ram_bytes'] = memory.total_phys
    save_json(args.output/'hardware.json',hardware)
    selection_path = args.output/'selected_inference.json'
    if selection_path.exists():
        selection = json.loads(selection_path.read_text())
        assert all(r['confidence']==.25 for r in selection['all_candidates'])
        assert all(sha256(r['path'])==(training['sha256'] if r['backend']=='torch' else manifest[str(r['imgsz'])]['sha256']) for r in selection['all_candidates'])
        print('Resuming completed CPU validation benchmark.',flush=True)
    else:
        selection = benchmark_and_select(weights,args.data,yaml,args.output,exports,fixed_confidence=.25)
    table_rows(args.output)
    config = json.loads(Path('reports/classical_detection/selected_config.json').read_text())
    pipeline_path = args.output/'local_pipeline_benchmark.json'
    if pipeline_path.exists():
        pipeline = json.loads(pipeline_path.read_text())['results']
        if len(pipeline)!=6: pipeline = benchmark_pipelines(video,config,selection['all_candidates'],args.output)
    else:
        pipeline = benchmark_pipelines(video,config,selection['all_candidates'],args.output)
    selection = prefer_pipeline_timing(selection,pipeline,args.output)
    print('Selected by external validation quality + measured CPU pipeline cost:',selection['selected']['backend'],selection['selected']['imgsz'],flush=True)
    labels,status = reference_annotations('data/annotations/conveyor/annotations.json',
        'reports/dataset_research/object_review.csv','reports/dataset_research/frame_review.csv')
    rescore_classical('reports/classical_detection/evaluation.json',labels,status,args.output/'local')
    results = evaluate_video(video,config,selection['selected'],labels,status,args.output/'local',browser_encode=True)
    print(json.dumps([{'mode':r['mode'],'local_metrics_provisional':r['metrics']['by_legacy_split']['evaluation'],
        'pipeline_fps':r['timing']['pipeline_fps']} for r in results],indent=2),flush=True)


if __name__=='__main__':
    main()
