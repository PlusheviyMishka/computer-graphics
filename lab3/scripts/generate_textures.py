"""Reproducible original PNG materials; Pillow is needed only to regenerate assets."""
from pathlib import Path
import math
from PIL import Image

out = Path(__file__).resolve().parents[1] / 'assets' / 'textures'
out.mkdir(parents=True, exist_ok=True)
size = 256
for name in ('copper', 'ceramic', 'energy'):
    maps = [Image.new('RGB', (size, size)) for _ in range(3)]
    for y in range(size):
        for x in range(size):
            seam = x % 64 < 3 or y % 64 < 3
            if name == 'copper':
                grain = int(8 * math.sin(x * 1.7 + math.sin(y * .3)))
                color = (115+grain, 62+grain, 30+grain) if not seam else (22, 25, 29)
                spec = (210, 180, 140) if not seam else (0, 0, 0)
                emission = (0, 0, 0)
            elif name == 'ceramic':
                color = ((180, 205, 210) if (x//64+y//64) % 2 else (48, 75, 96)) if not seam else (15, 22, 28)
                spec = emission = (0, 0, 0)
            else:
                wave = math.sin(2*math.pi*x/64 + 1.8*math.sin(2*math.pi*y/128))
                glow = max(0, 1-abs(wave)*6)
                color = (15+int(15*glow), 30+int(60*glow), 45+int(100*glow))
                spec = (100, 150, 180) if glow < .2 else (0, 0, 0)
                emission = (int(20*glow), int(180*glow), int(255*glow))
            for image, pixel in zip(maps, (color, spec, emission)):
                image.putpixel((x, y), pixel)
    maps[0].save(out / f'{name}_albedo.png')
    if name != 'ceramic':
        maps[1].save(out / f'{name}_specular.png')
    if name == 'energy':
        maps[2].save(out / f'{name}_emissive.png')
Image.new('RGB', (1, 1), (0, 0, 0)).save(out / 'black.png')
