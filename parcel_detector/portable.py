"""Verify and extract a locally prepared dataset ZIP; no acquisition/conversion."""
import hashlib
import json
import shutil
import stat
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath
from time import monotonic

EXPECTED_SPLITS = {'train':1638,'val':267,'test':292}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''): digest.update(block)
    return digest.hexdigest()


def extract_prepared(archive, destination, expected_archive_hash):
    """Check transfer integrity/membership, retain every prepared file unchanged."""
    archive,destination = Path(archive),Path(destination).resolve()
    if sha256(archive)!=expected_archive_hash:
        raise ValueError('Prepared ZIP SHA256 mismatch; use the supplied archive, not a fresh source dataset')
    destination.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        if sum(i.file_size for i in zf.infolist())>1500*1024*1024:
            raise ValueError('Unexpected uncompressed archive size')
        names = [i.filename for i in zf.infolist() if not i.is_dir()]
        if len(names)!=len(set(names)): raise ValueError('Duplicate archive member paths')
        for info in zf.infolist():
            name = info.filename.replace('\\','/')
            relative = PurePosixPath(name)
            if relative.is_absolute() or '..' in relative.parts or ':' in name or stat.S_ISLNK(info.external_attr>>16):
                raise ValueError('Unsafe archive member')
            target = destination.joinpath(*relative.parts).resolve()
            if not target.is_relative_to(destination): raise ValueError('Archive path escapes destination')
            if info.is_dir(): target.mkdir(parents=True,exist_ok=True)
            else:
                target.parent.mkdir(parents=True,exist_ok=True)
                with zf.open(info) as src,target.open('wb') as dst: shutil.copyfileobj(src,dst)
    return verify_prepared_directory(destination, archive_hash=expected_archive_hash, expected_members=names)


def verify_prepared_directory(destination, expected_manifest_hash=None, archive_hash=None, expected_members=None, input_kind='zip'):
    destination = Path(destination).resolve()
    manifest_path = destination/'integrity_manifest.json'
    manifest_hash = sha256(manifest_path)
    if expected_manifest_hash and manifest_hash!=expected_manifest_hash:
        raise ValueError('Prepared folder integrity manifest differs from the supplied dataset')
    manifest = json.loads(manifest_path.read_text())
    if manifest['split_counts']!=EXPECTED_SPLITS or manifest['names']!={'0':'parcel'}:
        raise ValueError('Prepared dataset split/class metadata changed')
    expected_paths = {row['path'] for row in manifest['files']}|{'integrity_manifest.json'}
    if expected_members is not None and set(expected_members)!=expected_paths:
        raise ValueError('Archive membership differs from integrity manifest')
    counts = Counter()
    labels = Counter()
    for row in manifest['files']:
        path = destination/row['path']
        if path.stat().st_size!=row['bytes'] or sha256(path)!=row['sha256']:
            raise ValueError(f'Transfer integrity failure: {row["path"]}')
        if row['kind']=='image': counts[row['split']] += 1
        if row['kind']=='label': labels[row['split']] += 1
    if dict(counts)!=EXPECTED_SPLITS or dict(labels)!=EXPECTED_SPLITS:
        raise ValueError('Prepared image/label counts differ from frozen splits')
    # Reject stale extra training inputs on a reused runtime. Ultralytics label
    # .cache files are metadata, so only annotation TXT files are counted here.
    expected_images = {r['path'] for r in manifest['files'] if r['kind']=='image'}
    expected_labels = {r['path'] for r in manifest['files'] if r['kind']=='label'}
    image_extensions = {'.jpg','.jpeg','.png','.bmp','.webp'}
    actual_images = {p.relative_to(destination).as_posix() for p in (destination/'images').rglob('*')
                     if p.is_file() and p.suffix.lower() in image_extensions}
    actual_labels = {p.relative_to(destination).as_posix() for p in (destination/'labels').rglob('*.txt') if p.is_file()}
    if actual_images!=expected_images or actual_labels!=expected_labels:
        raise ValueError('Unexpected/stale extracted image or label files; use a fresh extraction directory')
    # A runtime-only path file; packaged data.yaml and all image/label bytes stay intact.
    runtime_yaml = destination/'data_colab.yaml'
    runtime_yaml.write_text(f'path: {json.dumps(destination.as_posix())}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: parcel\n')
    verification = {'archive_sha256':archive_hash,'integrity_manifest_sha256':manifest_hash,'input_kind':input_kind,
                    'images':dict(counts),'labels':dict(labels),
                    'payload_files_verified':len(manifest['files']),'all_payload_hashes_match':True,
                    'source_downloads':False,'polygons_converted':False,'splits_regenerated':False,
                    'verification':'Basic packaged-file integrity only; full preprocessing/label/leakage audit was completed locally.'}
    return runtime_yaml,manifest,verification


def import_prepared_folder(source, destination, expected_manifest_hash, progress=True):
    """Resume verified local files and stream missing files without Drive stat copies."""
    source,destination = Path(source).resolve(),Path(destination).resolve()
    if not source.is_dir(): raise ValueError('DATASET_DRIVE_PATH must point to the extracted dataset folder or ZIP')
    if not (source/'integrity_manifest.json').is_file():
        candidates = [p for p in source.iterdir() if p.is_dir() and (p/'integrity_manifest.json').is_file()]
        if len(candidates)==1: source = candidates[0].resolve()
        else:
            raise ValueError('Choose the folder containing images/, labels/, data.yaml and integrity_manifest.json. The Drive upload may still be incomplete.')
    manifest_bytes = (source/'integrity_manifest.json').read_bytes()
    if hashlib.sha256(manifest_bytes).hexdigest()!=expected_manifest_hash:
        raise ValueError('Drive folder has the wrong integrity manifest; use the extracted prepared dataset')
    manifest = json.loads(manifest_bytes)
    destination.mkdir(parents=True,exist_ok=True)
    rows = manifest['files']
    total,copied,reused = len(rows),0,0
    start,last_update = monotonic(),0.
    if progress: print(f'Folder transfer: {total:,} files. Resuming verified local copies; Drive small-file I/O can be slow. ZIP upload is the recommended route.',flush=True)
    for index,row in enumerate(rows,1):
        relative = row['path']
        parts = PurePosixPath(relative)
        if parts.is_absolute() or '..' in parts.parts or ':' in relative or '\\' in relative:
            raise ValueError('Unsafe prepared dataset path')
        # Resolve only the local destination. Resolving/stat-ing every remote
        # component and copy2 metadata creates thousands of extra Drive requests.
        src,dst = source.joinpath(*parts.parts),(destination/relative).resolve()
        if not dst.is_relative_to(destination): raise ValueError('Unsafe local dataset path')
        if dst.is_file() and dst.stat().st_size==row['bytes'] and sha256(dst)==row['sha256']:
            reused += 1
            if progress and (index==total or monotonic()-last_update>=2):
                print(f'Folder transfer {index:,}/{total:,} | reused {reused:,}, copied {copied:,} | {monotonic()-start:.0f}s',flush=True)
                last_update = monotonic()
            continue
        if progress and monotonic()-last_update>=2:
            print(f'Copying {index:,}/{total:,}: {relative} | reused {reused:,}, copied {copied:,} | {monotonic()-start:.0f}s',flush=True)
            last_update = monotonic()
        dst.parent.mkdir(parents=True,exist_ok=True)
        temporary = dst.with_name(dst.name+'.transfer-part')
        digest,size = hashlib.sha256(),0
        try:
            with src.open('rb') as reader,temporary.open('wb') as writer:
                for block in iter(lambda:reader.read(1024*1024),b''):
                    writer.write(block); digest.update(block); size += len(block)
        except OSError as exc:
            raise OSError(f'Drive read failed at {relative}. Existing verified local files are retained; rerun to resume, or upload the prepared ZIP directly.') from exc
        if size!=row['bytes'] or digest.hexdigest()!=row['sha256']:
            raise ValueError(f'Drive transfer hash mismatch: {relative}; original/local verified files were not replaced')
        temporary.replace(dst)
        copied += 1
    (destination/'integrity_manifest.json').write_bytes(manifest_bytes)
    if progress: print(f'Transfer complete: reused {reused:,}, copied {copied:,}. Verifying local files...',flush=True)
    yaml,manifest,verification = verify_prepared_directory(destination,expected_manifest_hash=expected_manifest_hash,input_kind='drive_folder')
    verification.update(files_reused=reused,files_copied=copied,transfer_seconds=monotonic()-start)
    return yaml,manifest,verification
