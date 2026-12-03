# ShuRoad-DEM segmentation: training and testing

Training and evaluation code for SAM2 Hiera-Large + FPN + HS8 + full adapter on ShuRoad-DEM. `test.py` contains the model, data reader and metrics; `train.py` imports that local file. Download the code, the model weights listed below and the published dataset, then follow the environment and execution instructions.

Code: [nyacinth/ShuRoad-DEM-segmentation](https://github.com/nyacinth/ShuRoad-DEM-segmentation). Model weights and matching source: [release v1.0.0](https://github.com/nyacinth/ShuRoad-DEM-segmentation/releases/tag/v1.0.0).

## Included files

```text
JAS_reproducibility_20261203/
  .gitattributes
  .gitignore
  train.py
  test.py
  README.md
  requirements.txt
  LICENSE
  LICENSE-SAM2
  SHA256SUMS.txt
  weights/
    manifest.json
```

The repository contains source code, documentation, licenses and the weight manifest. The four model weight files are distributed as separate ZIP assets in GitHub Releases. Download the source and assets from the same release. `SHA256SUMS.txt` covers the repository files and the four extracted weights, excluding the checksum list itself.

## Download and place the model weights

Open [release v1.0.0](https://github.com/nyacinth/ShuRoad-DEM-segmentation/releases/tag/v1.0.0) and expand **Assets**, or use the direct links below. Download the four ZIP files and extract each one into the repository root, the directory containing `train.py`. Merge the extracted `weights/` directory with the existing one and preserve the filenames. For the official SAM2 base checkpoint, the Meta link provides the original `.pt` file directly; place that file in `weights/`.

| Release ZIP | Weight size after extraction (bytes) | Download source | Use |
|---|---:|---|---|
| `sam2_hiera_large.pt.zip` | 897,952,466 | [GitHub v1.0.0 ZIP](https://github.com/nyacinth/ShuRoad-DEM-segmentation/releases/download/v1.0.0/sam2_hiera_large.pt.zip) / [Meta original `.pt`](https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_large.pt) | Initialize new training |
| `seed42_best.pth.zip` | 878,305,704 | [GitHub v1.0.0 ZIP](https://github.com/nyacinth/ShuRoad-DEM-segmentation/releases/download/v1.0.0/seed42_best.pth.zip) | Evaluate seed 42 |
| `seed43_best.pth.zip` | 878,305,704 | [GitHub v1.0.0 ZIP](https://github.com/nyacinth/ShuRoad-DEM-segmentation/releases/download/v1.0.0/seed43_best.pth.zip) | Evaluate seed 43 |
| `seed44_best.pth.zip` | 878,305,704 | [GitHub v1.0.0 ZIP](https://github.com/nyacinth/ShuRoad-DEM-segmentation/releases/download/v1.0.0/seed44_best.pth.zip) | Evaluate seed 44 |

Each ZIP contains `LICENSE`, `LICENSE-SAM2` and one `weights/<checkpoint filename>` file. The licenses belong in the repository root; the extracted checkpoint belongs beside `weights/manifest.json`. For example, with the downloaded ZIPs in the repository root, run:

```bash
python -m zipfile -e sam2_hiera_large.pt.zip .
python -m zipfile -e seed42_best.pth.zip .
python -m zipfile -e seed43_best.pth.zip .
python -m zipfile -e seed44_best.pth.zip .
```

After extracting all four archives, the directory should be:

```text
JAS_reproducibility_20261203/
  train.py
  test.py
  LICENSE
  LICENSE-SAM2
  weights/
    manifest.json
    sam2_hiera_large.pt
    seed42_best.pth
    seed43_best.pth
    seed44_best.pth
```

The three trained checkpoints contain the frozen backbone, input and block adapters, FPN, segmentation head and persistent buffers. Training reads `weights/sam2_hiera_large.pt`; the default test command reads the three `seed*_best.pth` files. The four extracted weights total approximately 3.53 GB. The source ZIP downloaded from GitHub contains the repository files; obtain the four weight ZIPs separately from **Assets**. Compressed archive sizes and SHA256 values are recorded in the `archive` fields of `weights/manifest.json`. The downloaded ZIPs can be removed after extraction and verification.

### SAM2 source and license

`sam2_hiera_large.pt` is the original SAM2 Hiera-Large checkpoint from Meta's July 2024 release, with the filename and parameters preserved. Its official source is [facebookresearch/sam2](https://github.com/facebookresearch/sam2), and its download URL is recorded in `weights/manifest.json`. Use this SAM2 checkpoint for the provided training configuration; the later SAM2.1 checkpoints have different filenames and parameters.

Meta releases SAM2 model checkpoints under [Apache License 2.0](https://github.com/facebookresearch/sam2#license). A copy is provided as [LICENSE-SAM2](LICENSE-SAM2), and the Meta copyright notices are retained in the source. The repository code and the three trained checkpoints are also released under Apache License 2.0; see [LICENSE](LICENSE).

### Verify the downloads

After extracting all four weights, run the checksum check from the repository root. This checks the extracted `.pt` and `.pth` files together with the repository files.

Linux:

```bash
sha256sum --check SHA256SUMS.txt
```

Windows PowerShell:

```powershell
$ErrorActionPreference = 'Stop'
Get-Content -LiteralPath 'SHA256SUMS.txt' | ForEach-Object {
    $expected, $relativePath = $_ -split '  ', 2
    $actual = (Get-FileHash -LiteralPath $relativePath -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actual -ne $expected) { throw "SHA256 mismatch: $relativePath" }
    Write-Output "OK: $relativePath"
}
```

The expected sizes and SHA256 values of the weights are also listed in `weights/manifest.json`.

## Environment

Use a dedicated Python 3.10 environment on 64-bit Windows or Linux (x86_64). Linux needs glibc 2.28 or newer for the pinned Rasterio binary wheel. The original full-test numerical checks used Python 3.10.20, PyTorch 2.5.1+cu118 and torchvision 0.20.1+cu118 on Linux with an NVIDIA A30.

Create and activate an isolated environment, for example with Conda:

```bash
conda create -n shuroad-dem python=3.10 -y
conda activate shuroad-dem
```

Then open a terminal in this package directory. Choose one PyTorch installation below.

For an NVIDIA GPU with a CUDA 11.8-compatible driver:

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu118
```

For a CPU-only machine:

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
```

Install the remaining dependencies and check the environment:

```bash
python -m pip install --only-binary=:all: -r requirements.txt
python -m pip check
python -c "import torch, torchvision, numpy, rasterio, cv2, skimage, tqdm, segmentation_models_pytorch; print('Imports OK; torch:', torch.__version__, 'CUDA:', torch.cuda.is_available(), 'BF16:', torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False)"
python train.py --help
python test.py --help
```

The package uses headless OpenCV because all image processing runs without GUI windows. Install only this OpenCV variant in the new environment. Official installation references: [PyTorch 2.5.1](https://pytorch.org/get-started/previous-versions/#v251), [OpenCV packages](https://pypi.org/project/opencv-python-headless/4.11.0.86/), [Rasterio wheels](https://pypi.org/project/rasterio/1.4.4/#files).

CUDA training uses BF16 and requires a BF16-capable GPU. The CUDA examples below use `--device cuda:0`. On a CPU-only machine, replace it with `--device cpu --batch-size 1 --num-workers 0`; CPU execution is substantially slower. If GPU memory is limited, reduce `--batch-size`. Test inference can also select its device automatically when `--device` is omitted.

The entry points use local code, weights and data after setup. They perform no dependency installation, model download or network upload. Paths with spaces or Chinese characters are supported; enclose paths in quotes. On Windows, launch from a terminal using `python train.py ...` or `python test.py ...` so multiprocessing workers can import the entry point.

## Prepare the published ShuRoad-DEM dataset

Use [nyacinth999/ShuRoad-DEM](https://huggingface.co/datasets/nyacinth999/ShuRoad-DEM), DOI [10.57967/hf/10867](https://doi.org/10.57967/hf/10867). This package uses its published train/validation/test split directly.

1. Download `ShuRoad-DEM-documentation-and-code.zip` for the dataset metadata. For testing, also download `ShuRoad-DEM-test.zip`. For training, download all seven `ShuRoad-DEM-train-part-01-of-07.zip` through `ShuRoad-DEM-train-part-07-of-07.zip`, plus `ShuRoad-DEM-val.zip`.
2. Check the downloaded archives against the dataset repository's `SHA256SUMS.txt`. The model package's checksum list covers code and model weights; the dataset repository has a separate checksum list for its ZIP archives.
3. Extract every required ZIP into the same parent folder, retaining archive paths. Each training ZIP opens independently. Merge their contents into the common `ShuRoad-DEM-release` directory.

For example, extracting into `D:/ShuRoad/` gives:

```text
D:/ShuRoad/
  ShuRoad-DEM-release/
    dataset/
      metadata.csv
      splits.csv
      split_manifest.csv
      file_manifest.csv
      overlap_audit.json
      train/
        HS8/<patch_id>.tif
        Mask/<patch_id>.tif
        DEM/<patch_id>.tif
      val/
        HS8/<patch_id>.tif
        Mask/<patch_id>.tif
        DEM/<patch_id>.tif
      test/
        HS8/<patch_id>.tif
        Mask/<patch_id>.tif
        DEM/<patch_id>.tif
```

The model reads `HS8` and `Mask`, paired by the identical `<patch_id>` filename stem. `DEM` and the preprocessing script are optional for running these entry points. Feed the released HS8 values directly; the normalized DEM patches serve a different data product and are not used to recreate the input rasters.

Pass `--data-root "D:/ShuRoad/ShuRoad-DEM-release"`. The scripts also accept `D:/ShuRoad/ShuRoad-DEM-release/dataset` or the extraction parent `D:/ShuRoad`. No directory renaming or manual split generation is needed.

The scripts check the complete requested split before running: 1,745 training pairs, 167 validation pairs, or 276 test pairs. When `metadata.csv` is present, they also verify the patch IDs, split assignments and HS8/Mask paths against that inventory. Missing training archives therefore produce an error before training starts. Smoke mode checks the split first, then selects one batch.

Images are eight-band Float32 GeoTIFFs at 512 x 512, with compass azimuth order 0, 45, 90, 135, 180, 225, 270 and 315 degrees. The published HS8 range is [0,1]; the loader applies no further normalization. It replaces nodata and non-finite image values with zero and binarizes masks using `> 0`. Predictions preserve the source georeferencing.

The legacy `{train,val,test}imgs` / `{train,val,test}masks` layout remains supported for historical experiments. The download steps and commands in this README use the public release layout.

## Test the supplied three checkpoints

Run commands from this folder. Replace `PATH_TO/ShuRoad-DEM-release` with the actual dataset directory. The following command uses the three checkpoints in `weights/` and writes all metrics and their sample standard deviations:

```bash
python test.py --data-root "PATH_TO/ShuRoad-DEM-release" --split test --device cuda:0 --output-dir results/test_three_seeds
```

To evaluate the validation split:

```bash
python test.py --data-root "PATH_TO/ShuRoad-DEM-release" --split val --device cuda:0 --output-dir results/validation_three_seeds
```

To test a single checkpoint and also save predicted binary GeoTIFF masks:

```bash
python test.py --data-root "PATH_TO/ShuRoad-DEM-release" --checkpoint weights/seed42_best.pth --split test --save-predictions --device cuda:0 --output-dir results/seed42_predictions
```

On Windows, a data argument can look like `--data-root "D:/ShuRoad/ShuRoad-DEM-release"`. If worker startup is inconvenient, append `--num-workers 0`. Batch size defaults to 8; a smaller `--batch-size` reduces memory use. Use a new output directory for each run.

Outputs are `results.json`, `per_seed.csv` and `summary.csv`. Most metric values in these files are fractions; multiply by 100 to express percentages. Optional predicted masks are uint8 GeoTIFFs with values 0 and 1, preserving the source georeferencing.

Evaluation uses FP32, `model.eval()`, no augmentation, no autocast, no TF32 and the threshold `sigmoid(logits) > 0.5`. Pixel IoU is calculated from accumulated counts over all test pixels. The three-seed summary uses the sample standard deviation (`ddof=1`). The code also reports Dice, precision, recall, centerline metrics and relaxed metrics.

## Checkpoint provenance and expected test results

The supplied checkpoints come from the historical **8-2 configuration with channel reordering disabled during training**. The model and non-augmented evaluation path are shared with the channel-reordering variant. Training provenance, best epochs and SHA256 values are recorded in `weights/manifest.json` and are used only when the checkpoint checksum matches.

| Seed | Best validation epoch | Validation IoU (%) | Test IoU (%) |
|---|---:|---:|---:|
| 42 | 60 | 63.241640 | 61.374610 |
| 43 | 72 | 63.736076 | 60.672329 |
| 44 | 58 | 64.697667 | 63.355618 |
| Mean +/- sample SD | | | **61.800852 +/- 1.391500** |

The rounded test result is **61.80 +/- 1.39%**. The weights were selected by maximum validation IoU, then evaluated on all 276 test patches.

## Train with channel reordering

Training initializes the frozen backbone from the official SAM2 Hiera-Large checkpoint and learns the input adapter, internal block adapters and FPN/head. Download the [original SAM2 Hiera-Large checkpoint](https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_large.pt) from Meta and place it at `weights/sam2_hiera_large.pt`, or extract the GitHub Release asset `sam2_hiera_large.pt.zip` into the repository root. Both routes provide the same checkpoint at the required path. The training script resolves this default path relative to its own location, including when launched from another working directory. Use `--pretrained` to select a different local path.

The base checkpoint has 897,952,466 bytes and SHA256:

```text
7442e4e9b732a508f80e141e7c2913437a3610ee0c77381a66658c3a445df87b
```

Enable the azimuth-channel permutations associated with training flips and rotations:

```bash
python train.py --data-root "PATH_TO/ShuRoad-DEM-release" --seeds 42 43 44 --channel-reorder on --device cuda:0 --output-dir runs/reorder
```

To train with the augmentation configuration of the supplied historical checkpoints, use `--channel-reorder off`:

```bash
python train.py --data-root "PATH_TO/ShuRoad-DEM-release" --seeds 42 43 44 --channel-reorder off --device cuda:0 --output-dir runs/no_reorder
```

Both variants use the same spatial augmentations; the switch controls the channel permutations after flips/90-degree rotations. Validation and testing always use unchanged channels and no augmentation. The default switch is `on`.

Default training settings: 100 epochs, batch size 8, AdamW with learning rate 1e-4 and weight decay 1e-4, cosine scheduling to 1e-6, BF16 training, and FP32 validation. Loss is 0.3 BCE + 0.7 Tversky (alpha=0.3, beta=0.7); masks are not dilated. Spatial augmentation probabilities/ranges are preserved from the source implementation: horizontal/vertical flips each 25%, quarter-turn rotation 50%, scale 0.8–1.2 and optional translation up to 32 pixels. `--seed 42` trains one seed; `--seeds 42 43 44` trains sequentially.

Each `runs/.../seedN/` contains `run_config.json`, `metrics_log.csv`, `best.pth`, `best_metadata.json` and `final_validation.json`. Existing seed output directories are protected from overwriting. Test a newly trained model using the single-checkpoint command, for example `--checkpoint runs/reorder/seed42/best.pth`.

A short execution check is available before a full training run:

```bash
python train.py --data-root "PATH_TO/ShuRoad-DEM-release" --seed 42 --channel-reorder on --smoke-test --batch-size 1 --num-workers 0 --device cuda:0 --output-dir runs/smoke_reorder
```

Smoke mode uses one training batch, one validation batch and one epoch. Its outputs are labelled `smoke_test` and are not experiment results.

The standalone model constructor omits unused SAM2 prompt, memory and mask-decoder components. Loaded-checkpoint inference preserves the model computation. For new training, this simplification changes random-number consumption during initialization relative to the historical full-SAM2 constructor; the same seed therefore does not guarantee the identical historical training trajectory. The supplied checkpoints retain their original trained parameters.

## License and attribution

The code and the three ShuRoad-DEM trained checkpoints (`seed42_best.pth`, `seed43_best.pth`, `seed44_best.pth`) are released under [Apache License 2.0](LICENSE).

Hiera and its utility implementations are adapted from [Meta SAM2](https://github.com/facebookresearch/sam2). Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved. The code has been consolidated and its model construction and command-line interfaces adapted for this package. The upstream copyright notices are retained in `test.py`; the upstream Apache 2.0 license is included in [LICENSE-SAM2](LICENSE-SAM2). The original SAM2 base checkpoint is redistributed under the same upstream license.

When redistributing the code or weights, include the applicable license and retained attribution notices, and identify modifications as required by Apache 2.0. The ShuRoad-DEM dataset is separately licensed under CC BY 4.0, as described on its [dataset page](https://huggingface.co/datasets/nyacinth999/ShuRoad-DEM).

## 中文快速说明

先创建独立的 Python 3.10 环境，按上面的 GPU 或 CPU 安装步骤准备依赖，并运行 `pip check` 和导入检查。数据从公开的 Hugging Face 仓库下载：测试需要测试集 ZIP；训练需要全部七个训练 ZIP 和验证集 ZIP；配套的 documentation-and-code ZIP 提供数据清单。将所需 ZIP 全部解压到同一个父目录，保留 `ShuRoad-DEM-release/dataset/train`、`val`、`test` 下的 `HS8` 和 `Mask` 目录与原文件名。

先下载本仓库代码，再从仓库的 **Releases → 对应版本 → Assets** 下载 `seed42_best.pth.zip`、`seed43_best.pth.zip`、`seed44_best.pth.zip` 和 `sam2_hiera_large.pt.zip`。将四个 ZIP 分别解压到代码根目录，即 `train.py` 所在目录，合并已有的 `weights/` 文件夹。每个 ZIP 内含两个许可证和一个 `weights/<原权重文件名>`；解压后的四个 `.pth` / `.pt` 文件应与 `weights/manifest.json` 同级，两个许可证位于代码根目录。SAM2 基础权重也可通过上面的 Meta 官方链接直接下载 `.pt` 文件，再放入 `weights/`。保持原权重文件名，然后按上面的 SHA256 命令核验；压缩包大小及校验值见 manifest 中的 `archive` 字段。代码与权重统一采用 Apache-2.0；SAM2 来源和上游许可证见 `LICENSE-SAM2`。把下面命令的数据路径替换为实际解压路径即可：

```bash
python test.py --data-root "D:/ShuRoad/ShuRoad-DEM-release"
python train.py --data-root "D:/ShuRoad/ShuRoad-DEM-release" --seeds 42 43 44 --channel-reorder on
```

`test.py` 默认读取 `weights/` 下的三个种子权重并评估测试集，自动选择 CUDA 或 CPU；用 `--split val` 评估验证集，用 `--save-predictions` 保存带地理参考的预测 GeoTIFF。`train.py` 默认使用 `cuda:0`；CPU 运行可显式加 `--device cpu`，速度较慢。Windows 多进程启动遇到问题时可加 `--num-workers 0`。

训练默认读取 `weights/sam2_hiera_large.pt`，可省略 `--pretrained`。`--channel-reorder on` 开启训练增强的方位通道重排，`off` 关闭；三个历史权重对应 `off`，来源与校验值见 `weights/manifest.json`。两个脚本保留在同一目录。

脚本读取发布的 HS8 与 Mask，并按公开 split 检查样本数量；存在 `metadata.csv` 时还会逐项核对样本与路径。直接使用已发布的 HS8 数值即可。训练和测试命令、数据集准备说明均见上文。

## Publishing a GitHub release

1. Upload the repository files shown in **Included files** to the repository root. Include `.gitignore`, `.gitattributes` and `weights/manifest.json`. With Git, the supplied `.gitignore` excludes checkpoints, ZIP archives, local data, caches and run outputs. With GitHub's web uploader, select only these repository files; upload the weight ZIPs in the next step.
2. Create a versioned GitHub Release from the uploaded code, for example `v1.0.0`. Attach `sam2_hiera_large.pt.zip`, `seed42_best.pth.zip`, `seed43_best.pth.zip` and `seed44_best.pth.zip` separately. Each ZIP contains `LICENSE`, `LICENSE-SAM2` and its single `weights/<checkpoint filename>` member. Also attach `LICENSE`, `LICENSE-SAM2` and `SHA256SUMS.txt` separately so the licenses and checksum list are available alongside the ZIPs. GitHub generates the source archives from the release tag.
3. Publish the Release after all assets have uploaded. Check that its source archive contains `weights/manifest.json`, that all four weight ZIP download links work, and that extracting them into the repository root places the original checkpoints in `weights/`. Cite the repository URL and release version in the manuscript's code availability statement.

GitHub supports individual Release assets smaller than 2 GiB; each of these four weight ZIPs fits that limit. Regular Git repository files have a 100 MiB limit. See [GitHub's large-file guidance](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github) and [Release limits](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases#storage-and-bandwidth-quotas).

上传时：代码和说明放在仓库根目录，四个权重 ZIP 逐个放入 **Releases 附件区**；每个 ZIP 内含 `LICENSE`、`LICENSE-SAM2` 和一个 `weights/<原权重文件名>`。附件区同时单独附上 `LICENSE`、`LICENSE-SAM2` 和 `SHA256SUMS.txt`。使用网页上传代码时，只选择上方文件树中的小文件。代码 ZIP 解压后的内容可直接用于这一步。所有附件上传完成后再发布该版本，读者将四个权重 ZIP 解压到代码根目录、合并 `weights/` 后即可按本 README 运行。
