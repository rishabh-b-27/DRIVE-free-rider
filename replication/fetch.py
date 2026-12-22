"""Retrieve only the necessary public upstream modules and verify Git blob IDs."""
from pathlib import Path
import hashlib,json,urllib.request
ROOT=Path(__file__).resolve().parent
REV='06aefeaa293b964cc7a64a3d39ec24e37107fcbd'
for name,want in json.loads((ROOT/'sources.json').read_text()).items():
    dest=ROOT/'upstream'/name
    blob=dest.read_bytes() if dest.is_file() else urllib.request.urlopen(
        f'https://raw.githubusercontent.com/philippaltmann/DRIVE/{REV}/{name}',timeout=45).read()
    if hashlib.sha1(b'blob %d\0'%len(blob)+blob).hexdigest()!=want:
        raise ValueError(f'Unexpected source version for {name}')
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_bytes(blob)
print('Verified upstream source hashes.')
