"""Draw the reference bone mask by hand, then save it in manual_mask.npy.

Left click: add a point | Right click: remove the last point | Enter: finish the contour
"""
from pathlib import Path

import matplotlib
matplotlib.use('TkAgg')  # opens a real window, needed for the clicks
import matplotlib.pyplot as plt
import numpy as np
import pydicom
from pydicom.data import get_testdata_file
from skimage import draw

OUTPUT = Path(__file__).parent / 'manual_mask.npy'

# raw CT image in HU, same as load_image('ct') in the notebook
ds = pydicom.dcmread(get_testdata_file('CT_small.dcm'))
hu_image = ds.pixel_array * float(ds.RescaleSlope) + float(ds.RescaleIntercept)

# (name, True = add to the bone, False = remove from the bone)
contours = [('VERTEBRA', True), ('RIB on the left', True), ('SPINAL CANAL (hole)', False)]

manual = np.zeros(hu_image.shape, dtype=bool)
fig, ax = plt.subplots(figsize=(9, 9))
ax.imshow(hu_image, cmap='gray', vmin=-200, vmax=900)
ax.axis('off')

for name, is_bone in contours:
    ax.set_title(name + '\nleft click: add | right click: undo | Enter: finish')
    fig.canvas.draw()
    points = plt.ginput(n=-1, timeout=0)
    if len(points) < 3:
        raise SystemExit(name + ': at least 3 points are needed, nothing saved. Run again.')
    x = [p[0] for p in points]
    y = [p[1] for p in points]
    rr, cc = draw.polygon(y, x, hu_image.shape)  # rows (y) first, then columns (x)
    manual[rr, cc] = is_bone
    ax.plot(x + x[:1], y + y[:1], 'r-' if is_bone else 'c-')

np.save(OUTPUT, manual)
print('saved:', OUTPUT, '|', manual.sum(), 'pixels')
ax.set_title('Saved. You can close the window.')
plt.show()
