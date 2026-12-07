# Multi-Camera Structure-from-Motion Revisited

HMCSfM is the implementation of our paper, “Multi-Camera Structure-from-Motion Revisited,” for reconstructing 3D scenes from image sequences captured by camera rigs. It takes a COLMAP database containing image features and matches as input and outputs a COLMAP-compatible sparse reconstruction. In hierarchical mode, it partitions the input into overlapping clusters, reconstructs each cluster independently, and merges the resulting models.

If you use HMCSfM in your work, please cite:

```bibtex

@inproceedings{cui2026hmcsfm,
  author    = {Cui, Hainan and Tao, Peilin and Rong, Mengqi and Peng, Yabin and Shen, Shuhan},
  title     = {Multi-Camera Structure-from-Motion Revisited},
  booktitle = {IEEE Transactions on Image Processing},
  year      = {2026},
}

@inproceedings{tao2025mgsfm,
  author    = {Tao, Peilin and Cui, Hainan and Tu, Diantao and Shen, Shuhan},
  title     = {{MGSfM: Multi-Camera Driven Global Structure-from-Motion}},
  booktitle = {IEEE International Conference on Computer Vision (ICCV)},
  year      = {2025},
}
```

## Build

Install Git, CMake 3.28 or newer, Ninja, a C++17 compiler, and the [COLMAP build dependencies](https://colmap.github.io/install.html#build-from-source). Install a compatible CUDA toolkit and CUDA-enabled Ceres (with cuDSS for sparse GPU solvers). From the HMCSfM source directory, build the CUDA version with:

```bash
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCUDA_ENABLED=ON -DGUI_ENABLED=OFF
cmake --build build-cuda --parallel 4
./build-cuda/glomap/hmcsfm --help
```

CMake fetches pinned revisions of COLMAP and PoseLib and applies [the HMCSfM COLMAP patch](patches/colmap.patch). To use locally installed dependencies, set `-DFETCH_COLMAP=OFF -DFETCH_POSELIB=OFF` and provide a COLMAP build from the pinned revision with that patch applied.

## Prepare the images and database

Put each physical camera's images in its own folder. Use matching frame numbers across cameras.

```text
images/
  cam1/
    frame0001.jpg
    frame0002.jpg
  cam2/
    frame0001.jpg
    frame0002.jpg
```

Skip feature extraction and matching if you already have a compatible database whose image names match this directory layout. Otherwise, use the COLMAP command line:

```bash
mkdir -p input
colmap feature_extractor \
  --database_path input/database.db \
  --image_path images \
  --ImageReader.single_camera_per_folder 1
colmap sequential_matcher --database_path input/database.db
```

Keep the database directory writable. The mapper can write intermediate files there. For long sequences, configure loop detection in the COLMAP matcher to obtain matches between revisited places.

## Reconstruct a scene

```bash
./build-cuda/glomap/hmcsfm multi_mapper \
  --database_path input/database.db \
  --image_path images \
  --output_path output \
  --distribute_mode 1
```

The [example script](example.sh) runs hierarchical reconstruction with the supplied preset and saves the console log to the output directory.

```bash
bash example.sh input/database.db images output
```

Open the resulting sparse model in COLMAP from `output/cluster_merge/0`. Run `./build-cuda/glomap/hmcsfm multi_mapper --help` to see the available options. The mapper appends evaluation summaries to `evaluations.txt` in the working directory. Supply a compatible reference pose file with `--man_gt_path` when evaluating against ground truth.

## Citation and acknowledgements

HMCSfM builds on [MGSfM](https://github.com/3dv-casia/MGSfM) and [GLOMAP](https://github.com/colmap/glomap). Please cite the methods that contributed to your work. See the [MGSfM paper](https://arxiv.org/abs/2507.03306) and the [GLOMAP paper](https://arxiv.org/abs/2407.20219) for their publication details.

## License

See [LICENSE](LICENSE) for the BSD 3-Clause terms and copyright notices.
