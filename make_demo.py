"""Write two made-up georeferenced field images to data/demo, to try the app without your own drone data."""
import os
import numpy as np, cv2, rasterio
from rasterio.transform import from_origin


def field(seed, growth):
    rng = np.random.default_rng(seed)
    img = np.full((1600, 2200, 3), (132, 160, 190), np.uint8)                        # bare soil, BGR
    img = np.clip(img + cv2.GaussianBlur(rng.normal(0, 30, img.shape[:2]), (0, 0), 3)[..., None], 0, 255).astype(np.uint8)
    for x0, y0, x1, y1, colour, gap in ((100, 100, 1050, 750, (50, 140, 70), 14), (1150, 100, 2100, 750, (60, 175, 120), 26),
                                        (100, 870, 1050, 1500, (40, 110, 45), 40), (1150, 870, 2100, 1500, (70, 190, 200), 18)):
        for y in range(y0, y1, gap):
            for x in range(x0, x1, 9):
                r = int(gap * 0.35 * growth + rng.integers(1, 4))
                c = tuple(int(v) for v in np.clip(np.array(colour) + rng.integers(-18, 19), 0, 255))
                cv2.circle(img, (x + int(rng.integers(-3, 4)), y + int(rng.integers(-2, 3))), r, c, -1)
    return img


os.makedirs('data/demo', exist_ok=True)
for name, growth in (('demo_field_20260115', 0.7), ('demo_field_20260220', 1.15)):
    rgb = field(1, growth)[..., ::-1].transpose(2, 0, 1)
    with rasterio.open('data/demo/%s.tif' % name, 'w', driver='GTiff', width=rgb.shape[2], height=rgb.shape[1], count=3,
                       dtype='uint8', crs='EPSG:32643', transform=from_origin(700000, 3170000, 0.05, 0.05), compress='deflate') as out:
        out.write(rgb)
    print('wrote data/demo/%s.tif' % name)
