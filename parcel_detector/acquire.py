"""Acquire the documented Package-Seg archive with bounded, atomic downloads."""
import argparse
import hashlib
import json
import re
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

CONFIG_URL = 'https://raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/cfg/datasets/package-seg.yaml'
DOC_URL = 'https://docs.ultralytics.com/datasets/segment/package-seg/'
ARCHIVE_URL = 'https://github.com/ultralytics/assets/releases/download/v0.0.0/package-seg.zip'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def download(url, target, max_bytes=350*1024*1024):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix+'.part')
    request = urllib.request.Request(url, headers={'User-Agent': 'Guardex-Parcel-Research/1.0'})
    total = 0
    with urllib.request.urlopen(request, timeout=90) as response, temporary.open('wb') as stream:
        advertised = int(response.headers.get('Content-Length',0))
        if advertised>max_bytes:
            raise ValueError('Download exceeds the configured size bound')
        headers = {k:response.headers.get(k) for k in ('Content-Length','ETag','Last-Modified')}
        while True:
            block = response.read(1024*1024)
            if not block:
                break
            total += len(block)
            if total>max_bytes:
                raise ValueError('Download exceeds the configured size bound')
            stream.write(block)
        if advertised and total!=advertised:
            raise ValueError('Incomplete HTTP response')
    temporary.replace(target)
    return {'bytes':total, 'http_headers':headers, 'sha256':sha256(target)}


def acquire(cache, report):
    cache,report = Path(cache),Path(report)
    cache.mkdir(parents=True,exist_ok=True)
    report.mkdir(parents=True,exist_ok=True)
    config = report/'upstream_package_seg.yaml'
    archive = cache/'package-seg.zip'
    manifest_path = report/'acquisition.json'
    if archive.exists() and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if sha256(archive)!=manifest['archive']['sha256']:
            raise ValueError('Cached archive hash changed; do not silently replace the dataset')
        text = (report/'upstream_package_seg.yaml').read_text(encoding='utf-8')
        manifest['expected_counts_from_fetched_config'] = {s:int(n) for s,n in re.findall(r'^(train|val|test):.*?#.*?\b(\d+)\s+images',text,re.MULTILINE)}
        manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
        print('Reusing pinned archive',manifest['archive']['sha256'],flush=True)
        return archive,manifest
    download(CONFIG_URL,config,max_bytes=1024*1024)
    config_text = config.read_text(encoding='utf-8')
    match = re.search(r'^download:\s*(\S+)',config_text,re.MULTILINE)
    if not match or match.group(1)!=ARCHIVE_URL:
        raise ValueError('Official dataset download URL changed; inspect source before acquiring')
    if 'CC BY 4.0' not in config_text:
        raise ValueError('Expected dataset licence declaration not found in official config')
    print('Downloading documented Package-Seg archive...',flush=True)
    info = download(ARCHIVE_URL,archive)
    with zipfile.ZipFile(archive) as zf:
        if sum(i.file_size for i in zf.infolist())>1500*1024*1024:
            raise ValueError('Unexpected expanded archive size')
        bad = zf.testzip()
        if bad:
            raise ValueError(f'ZIP CRC failure: {bad}')
        files = [i.filename for i in zf.infolist() if not i.is_dir()]
    expected = {split:int(n) for split,n in re.findall(r'^(train|val|test):.*?#.*?\b(\d+)\s+images',config_text,re.MULTILINE)}
    manifest = {'acquired_at_utc':datetime.now(timezone.utc).isoformat(),
                'documentation_url':DOC_URL,'config_url':CONFIG_URL,'config_sha256':sha256(config),
                'archive':{'url':ARCHIVE_URL,**info},'zip_crc_ok':True,'archive_file_count':len(files),
                'expected_counts_from_fetched_config':expected,'dataset_licence_declaration':'CC BY 4.0',
                'creator':'factorypackage, factory_package Dataset, 2024; curated release by Ultralytics',
                'upstream_source':'https://universe.roboflow.com/factorypackage/factory_package',
                'licence_source':CONFIG_URL,'licence_terms_url':'https://creativecommons.org/licenses/by/4.0/',
                'integrity_note':'SHA256 pins these downloaded bytes; no independent publisher digest/signature has been verified.'}
    manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(manifest,indent=2),flush=True)
    print('First archive entries:',files[:15],flush=True)
    return archive,manifest


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache',type=Path,default=Path('data/external/package-seg'))
    parser.add_argument('--report',type=Path,default=Path('reports/parcel_detection/dataset'))
    args = parser.parse_args()
    acquire(args.cache,args.report)
