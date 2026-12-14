### Collecting the all actual training data from two folders with TIFFs

```python
import logging
logging.basicConfig(level=logging.INFO)
# NB: only a little more verbose logging

import cellpose_data as CD

# scans the both folders to discover all availalbe image (raw+mask) pairs
tiffs = CD.tiff_items('raw', 'masks', 'metadata.csv')

# reads all images and
#   takes 2D images as-is
#   (lazily!) breaks 3D ones into a series of (2D) XY,YZ,XY planes
# with TIFFs: all _original_ (not yet the ortho planes) data is now loaded in memory
tiffs_2D = CD.ortho_planes(tiffs)

# instantiate all images into memory
# (the original 3D images are not held, and Python can release them from memory)
tiffs_2D_inMem = CD.materialize(tiffs_2D, 'all 2D images')
# NB: the param is only a header for the size report to be printed out in the end
```

The `materialize()` on ST data can produce similar output:

```
# INFO:cellpose_data:data: 30007 image(s), 12,557,104,128 pixels (12557.10 Mpx), largest 1036x1070 (1,108,520 pixels); loaded 37801.3 MiB (images 13850.6 + masks 23950.8), cellpose's train_seg adds ~335310.9 MiB more
````

### Writing out the all actual training data

This is **not mandatory**, it's merely a debug, and perhaps a target to "pickle-in/out".

```python
import tifffile as T

# loop over all actual 2D images (which would instantiate them again)
for i,img in enumerate(tiffs_2D):
    T.imwrite(f"raw{i}.tif", img.load_raw())
    T.imwrite(f"mask{i}.tif", img.load_mask())

# when materialize() has been executed,
# but(!) it can produce _a lot_ files
r,m = tiffs_2D_inMem
for i,img in enumerate(r):
    T.imwrite(f"raw{i}.tif", img)
    T.imwrite(f"mask{i}.tif", m[i])
```

