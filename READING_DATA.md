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
# NB example output for CTC ST data:
# INFO:cellpose_data:8515 item(s) -> 30007 2D item(s): 773 volume(s) sliced into 6805 YX, 7730 ZY, 7730 ZX planes (anisotropy 3.96825, 4.83092, 4.9505, 7.93651, 11.1111)

# instantiate all images into memory
# (the original 2D and 3D images are not held, and Python can release them from memory)
tiffs_2D_inMem = CD.materialize(tiffs_2D, 'all 2D images')
# NB: the param is only a header for the size report to be printed out in the end
```

The `materialize()` on ST data can produce similar output:

```
# INFO:cellpose_data:data: 30007 image(s), 12,557,104,128 pixels (12557.10 Mpx), largest 1036x1070 (1,108,520 pixels); loaded 37801.3 MiB (images 13850.6 + masks 23950.8), cellpose's train_seg adds ~335310.9 MiB more
````


### Collecting the all actual training data from OME-Zarr

```python
import logging
logging.basicConfig(level=logging.INFO)
# NB: only a little more verbose logging

import cellpose_data as CD

# scans the OME-Zarr to discover non-empty image (raw+mask) pairs
# NB: so all 3D mask images are (already) read(!) and tested for non-emptiness
zarrs = []
zarrs += CD.zarr_items('data.ome.zarr/BF-C2DL-HSC_01', 'masks')
zarrs += CD.zarr_items('data.ome.zarr/BF-C2DL-HSC_02', 'masks')
zarrs += CD.zarr_items('data.ome.zarr/BF-C2DL-MuSC_01', 'masks')
zarrs += CD.zarr_items('data.ome.zarr/BF-C2DL-MuSC_02', 'masks')
zarrs += CD.zarr_items('data.ome.zarr/DIC-C2DH-HeLa_01', 'masks')
zarrs += CD.zarr_items('data.ome.zarr/DIC-C2DH-HeLa_02', 'masks')
zarrs += CD.zarr_items('data.ome.zarr/Fluo-C2DL-MSC_01', 'masks')
zarrs += CD.zarr_items('data.ome.zarr/Fluo-C2DL-MSC_02', 'masks')
zarrs += CD.zarr_items('data.ome.zarr/Fluo-C3DH-A549_01', 'masks')
zarrs += CD.zarr_items('data.ome.zarr/Fluo-C3DH-A549_02', 'masks')
zarrs += CD.zarr_items('data.ome.zarr/Fluo-C3DH-H157_01', 'masks')
zarrs += CD.zarr_items('data.ome.zarr/Fluo-C3DH-H157_02', 'masks')
zarrs += CD.zarr_items('data.ome.zarr/Fluo-C3DL-MDA231_01', 'masks')
zarrs += CD.zarr_items('data.ome.zarr/Fluo-C3DL-MDA231_02', 'masks')
zarrs += CD.zarr_items('data.ome.zarr/Fluo-N2DH-GOWT1_01', 'masks')
zarrs += CD.zarr_items('data.ome.zarr/Fluo-N2DH-GOWT1_02', 'masks')
zarrs += CD.zarr_items('data.ome.zarr/Fluo-N2DL-HeLa_01', 'masks')
zarrs += CD.zarr_items('data.ome.zarr/Fluo-N2DL-HeLa_02', 'masks')
zarrs += CD.zarr_items('data.ome.zarr/Fluo-N3DH-CE_01', 'masks')
zarrs += CD.zarr_items('data.ome.zarr/Fluo-N3DH-CE_02', 'masks')
zarrs += CD.zarr_items('data.ome.zarr/Fluo-N3DH-CHO_01', 'masks')
zarrs += CD.zarr_items('data.ome.zarr/Fluo-N3DH-CHO_02', 'masks')
zarrs += CD.zarr_items('data.ome.zarr/PhC-C2DH-U373_01', 'masks')
zarrs += CD.zarr_items('data.ome.zarr/PhC-C2DH-U373_02', 'masks')
zarrs += CD.zarr_items('data.ome.zarr/PhC-C2DL-PSC_01', 'masks')
zarrs += CD.zarr_items('data.ome.zarr/PhC-C2DL-PSC_02', 'masks')

# reads all images and
#   takes 2D images as-is
#   (lazily!) breaks 3D ones into a series of (2D) XY,YZ,XY planes
# with ZARRs: all _original 3D masks_ (not yet the ortho planes) data is now loaded in memory
zarrs_2D = CD.ortho_planes(zarrs)
# NB example output for CTC ST data:
# INFO:cellpose_data:8515 item(s) -> 30007 2D item(s): 773 volume(s) sliced into 6805 YX, 7730 ZY, 7730 ZX planes (anisotropy 3.96825, 4.83092, 4.9505, 7.93651, 11.1111)

# instantiate all images into memory
# (the original 2D and 3D images are not held, and Python can release them from memory)
zarrs_2D_inMem = CD.materialize(zarrs_2D, 'all 2D images')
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

# variant 1.
# loop over all actual 2D images (which would instantiate them again)
# but(!) it can produce _a lot_ files
for i,img in enumerate(tiffs_2D):
    T.imwrite(f"raw{i}.tif", img.load_raw())
    T.imwrite(f"mask{i}.tif", img.load_mask())

# variant 2. -- when materialize() has been executed
# but(!) it can produce _a lot_ files
r,m = tiffs_2D_inMem
for i,img in enumerate(r):
    T.imwrite(f"raw{i}.tif", img)
    T.imwrite(f"mask{i}.tif", m[i])

# variant 3. -- the best variant for debug:
r,m = tiffs_2D_inMem # repeated, see above
CD.save_npz('raw_and_masks.npz', tiffs_2D, loaded=(r,m))
# NB: the last param allows to reuse the materialized arrays (and not materialize the input again)
# counter part:
tiffs_2D = CD.npz_items('raw_and_masks.npz')
```


### Running the training

```python
# imgs_2D is all available as a list of 2D images (raw+mask)
imgs_2D = tiffs_2D # see above

rng = np.random.default_rng(0)
order = rng.permutation(len(imgs_2D))

# that is going to be split into 5% test and  95% train
n_test = max(2, round(0.05 * len(imgs_2D)))
test_2Ds = [ imgs_2D[i] for i in sorted(order[:n_test])]
train_2Ds = [ imgs_2D[i] for i in sorted(order[n_test:])]

# example uses zero-based GPU #2 -- see nvidia-smi listing
# tune to your needs :)
model = CD.load_builtin_model(gpu=2)
train_res = CD.train(model, train_2Ds, test_2Ds, n_epochs=5, batch_size=50, model_name="30k-1500test_bs=50")
```

