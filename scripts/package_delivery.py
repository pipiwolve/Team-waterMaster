"""Build a self-contained ZIP with SHA-256 manifest and CRC verification."""
from pathlib import Path
import argparse,hashlib,json,zipfile
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--zip',type=Path,required=True);a=p.parse_args();target=a.zip.resolve()
if target.exists():p.error('Archive exists; choose a new path to preserve it.')
if target.is_relative_to(ROOT):p.error('Place the ZIP outside the project directory.')
def eligible(path):return path.is_file() and '__pycache__' not in path.parts and 'matplotlib-cache' not in path.parts and path.suffix!='.pyc' and path.name!='manifest_sha256.json'
files=sorted(p for p in ROOT.rglob('*') if eligible(p))
manifest={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
mp=ROOT/'manifest_sha256.json';mp.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
target.parent.mkdir(parents=True,exist_ok=True)
with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for path in [*files,mp]:z.write(path,ROOT.name+'/'+path.relative_to(ROOT).as_posix())
with zipfile.ZipFile(target) as z:
    assert z.testzip() is None,'ZIP CRC failure'
    assert len(z.namelist())==len(files)+1
print(json.dumps({'archive':str(target),'files':len(files)+1,'bytes':target.stat().st_size,
    'archive_sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'crc':'passed'},ensure_ascii=False,indent=2))
