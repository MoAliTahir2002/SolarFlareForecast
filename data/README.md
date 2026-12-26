# Data

`features.csv.gz` is the table every result in this repository is computed from: one row per SDOBenchmark sample with 64 image features, the active region number, the set (training or test) and the peak flux label. `case_thumbnails.npz` holds the twelve small image patches shown in figure 4.

The images themselves (about 3.6 GB) are not stored here. To rebuild the table from them:

```
git clone --depth 1 --branch data-full https://github.com/i4Ds/SDOBenchmark.git sdobenchmark-data
python extract_features.py --data-root sdobenchmark-data     # about 10 minutes on one core
python train_cnn.py                                          # about 11 minutes on one core
python run_all.py --data-root sdobenchmark-data
```

The folder passed as `--data-root` must contain `training/` and `test/`, each with a `meta_data.csv`. `extract_features.py` also writes `cache/cnn_inputs.npz` (about 130 MB, not committed), which `train_cnn.py` needs.

The dataset is the work of the SDOBenchmark project by i4Ds at FHNW. The images come from NASA's Solar Dynamics Observatory, courtesy of NASA/SDO and the AIA and HMI science teams. Check the dataset's own terms before redistributing the images.
