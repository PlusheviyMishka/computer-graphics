"""Download CC0 ambientCG materials and adapt roughness to this Blinn-Phong demo.

Requires Pillow only for the roughness conversion. Runtime uses the saved PNGs.
"""
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
import hashlib
import json
import urllib.request
import zipfile
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'assets' / 'textures'
ASSETS = ('Metal046B', 'Marble012', 'WoodFloor051', 'Rock030')


def download(asset):
    url = f'https://ambientcg.com/get?file={asset}_1K-PNG.zip'
    request = urllib.request.Request(url, headers={'User-Agent': 'TextureMappingLab/1.0'})
    with urllib.request.urlopen(request, timeout=120) as response:
        archive = response.read()
    with zipfile.ZipFile(BytesIO(archive)) as bundle:
        for suffix in ('Color', 'Roughness'):
            name = next(n for n in bundle.namelist() if n.endswith(f'_{suffix}.png'))
            data = bundle.read(name)
            if suffix == 'Color':
                # Preserve the original albedo bytes, without retouching.
                (OUTPUT / f'{asset}_albedo.png').write_bytes(data)
            else:
                with Image.open(BytesIO(data)) as image:
                    # Artistic specular strength for Blinn-Phong, not a PBR conversion.
                    gloss = ImageOps.invert(image.convert('L'))
                    gloss.save(OUTPUT / f'{asset}_specular.png')
    print(f'Downloaded {asset}', flush=True)
    return {'asset': asset, 'source': f'https://ambientcg.com/a/{asset}',
            'download': url, 'license': 'CC0-1.0',
            'archive_sha256': hashlib.sha256(archive).hexdigest(),
            'specular_conversion': '1 - roughness (linear grayscale); artistic Blinn-Phong strength'}


if __name__ == '__main__':
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        manifest = list(pool.map(download, ASSETS))
    (OUTPUT / 'downloaded_materials.json').write_text(json.dumps(manifest, indent=2) + '\n')
