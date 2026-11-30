"""Verify the downloaded G snapshot against pinned Hugging Face object metadata."""
import argparse
import hashlib
import json
from pathlib import Path
from .io_utils import sha256, write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory',type=Path,required=True)
    p.add_argument('--metadata',type=Path,required=True)
    a=p.parse_args(); metadata=json.loads(a.metadata.read_text())
    assert metadata['repo_id']=='facebook/dinov3-vitl16-pretrain-lvd1689m'
    assert metadata['revision']=='ea8dc2863c51be0a264bab82070e3e8836b02d51'
    checks={}
    for name in ('config.json','preprocessor_config.json','model.safetensors','README.md'):
        path=a.directory/name; item=metadata['files'][name]
        assert path.stat().st_size==item['size'], name
        checks[name]=sha256(path)
        if item['lfs_sha256']:
            assert checks[name]==item['lfs_sha256'],name
        else:
            content=path.read_bytes()
            assert hashlib.sha1(b'blob '+str(len(content)).encode()+b'\0'+content).hexdigest()==item['blob_id'],name
    write_json(a.directory/'provenance.json',dict(repo_id=metadata['repo_id'],revision=metadata['revision'],
              sha256=checks,metadata_sha256=sha256(a.metadata),status='verified_against_official_objects'))

if __name__=='__main__': main()
