# Neural Cellular Automata for Anomaly Detection in Textures

Guilherme da Hora Andrade Fontoura · Introduction to Deep Learning · 2026

A missing segment of yarn can often be predicted from the surrounding weave. An intact patch of irregular tile can be much harder to predict. This project asks when that difference is useful for inspection. A separate neural cellular automaton (NCA) learns from defect-free examples of each texture. At test time it hides regions of a photograph, reconstructs them from neighboring pixels and compares each prediction with the original. The differences form a map for locating defects and a score for ranking pieces for review.

[Open the full presentation (PDF)](nca_for_anomaly_detection_slides.pdf)

[![Slide 1: Neural Cellular Automata for Anomaly Detection in Textures](assets/slides/slide-01.png)](nca_for_anomaly_detection_slides.pdf)

<details>
<summary>View slides 2–18 on this page</summary>

![Slide 2: Pattern formation under a local cellular update rule](assets/slides/slide-02.png)

![Slide 3: Identity, Sobel and Laplacian perception filters](assets/slides/slide-03.png)

![Slide 4: Parameter count of the shared cell update rule](assets/slides/slide-04.png)

![Slide 5: Texture datasets and the training procedure](assets/slides/slide-05.png)

![Slide 6: Masked RGB and perceptual loss equations](assets/slides/slide-06.png)

![Slide 7: Training and validation error on woven grid](assets/slides/slide-07.png)

![Slide 8: Four masking rounds and the assembled reconstruction](assets/slides/slide-08.png)

![Slide 9: Four anomaly scores for one reconstruction](assets/slides/slide-09.png)

![Slide 10: Carpet reconstruction and a hole in the weave](assets/slides/slide-10.png)

![Slide 11: Grid reconstruction and a broken yarn](assets/slides/slide-11.png)

![Slide 12: Leather reconstruction and a cut](assets/slides/slide-12.png)

![Slide 13: Tile reconstruction and a crack](assets/slides/slide-13.png)

![Slide 14: Wood reconstruction and a scratch](assets/slides/slide-14.png)

![Slide 15: Image and pixel AUROC](assets/slides/slide-15.png)

![Slide 16: Parameter counts, detection scores and inference time](assets/slides/slide-16.png)

![Slide 17: Conclusions on capacity, rollout length and image borders](assets/slides/slide-17.png)

![Slide 18: Dataset, scientific references and demonstrations](assets/slides/slide-18.png)

</details>

![Intact woven grid and a broken yarn with their reconstructions and error maps](assets/grid.jpg)

*Woven grid from MVTec AD. The top row shows intact material and the bottom row a broken yarn. From left to right: input, reconstruction, defect annotation (white), color error, gradient error and VGG feature distance. Each map has its own display scale.*

[Experimental results](#experimental-results) · [Setup](#setup) · [Evaluation](#evaluation)

## Task and data

The five textures provide 1,146 normal training images and 120 normal validation images. Training targets come from the RGB pixels under synthetic masks. The test set contains 133 intact pieces and 382 defective pieces with annotations for evaluating localization.

| MVTec AD texture | Normal training | Normal validation | Normal test | Defective test |
|---|---:|---:|---:|---:|
| Carpet | 256 | 24 | 28 | 89 |
| Grid | 240 | 24 | 21 | 57 |
| Leather | 221 | 24 | 32 | 92 |
| Tile | 206 | 24 | 33 | 84 |
| Wood | 223 | 24 | 19 | 60 |

The last 24 sorted normal training images per category form the validation split. The test set contains 515 pieces. With only 19 normal test pieces for wood, a few unusually high normal scores can materially change its image AUROC.

## Architecture

Each spatial cell holds 16 values. Three encode visible RGB and thirteen carry information between iterations. At initialization the hidden channels are zero and observed RGB is copied from the input. Four fixed 3 × 3 filters read **each channel separately**. Identity reads its current value, Sobel X and Y measure directional change, and the Laplacian measures deviation from the local surroundings. The 64 readings and one binary mask value feed a shared update rule.

| Stage | Operation | Learned parameters |
|---|---|---:|
| Perception | Four fixed filters per channel | 0 |
| Hidden layer | 1 × 1 convolution, 65 inputs to 96 units, bias and ReLU | 6,336 |
| Update | 1 × 1 convolution, 96 units to 16 increments, no bias | 1,536 |
| **Total per texture** | Same rule at every pixel and time step | **7,872** |

Each cell applies the increment with probability 0.5. Known RGB is restored after every step. Hidden states can still evolve in observed regions and convey information inward. Recurrence extends the distance over which a cell can receive information while keeping the number of learned weights fixed.

## Training objective

The normal image is resized to 256 × 256. A batch contains eight 128 × 128 crops with flips and masked blocks of side 8 or 16. The model runs for 48–64 steps before backpropagation. A pool stores 256 states, refreshing two of the eight batch entries each iteration. The carried state is detached between iterations.

The objective is **masked RGB mean squared error + 0.1 × masked perceptual loss**. RGB supervises color at each missing pixel. The frozen VGG-16 compares channel-normalized features at three resolutions, helping preserve texture structure when color averaging would blur a thread. A Gram-matrix style loss is available for ablations and has zero weight in the final recipe. Adam runs for 2,000 updates at an initial learning rate of 0.002, multiplied by 0.3 after updates 1,000 and 1,600. The NCA normalizes the gradient of each parameter tensor before the optimizer step.

![Training RGB error, fixed validation RGB error and gray-fill reference on the grid texture](assets/training.png)

The green curve is an exponential moving average of **RGB error**. New runs additionally log the total objective and validation on grid masks. Historical logs contain the columns collected at the time.

## Inspection

Four complementary mask phases cover every pixel exactly once for a given block size. The main protocol uses block sides 8, 16 and 32 with 128 updates per phase: **3 × 4 × 128 = 1,536 rule applications** per inspected image.

| Score | What the map measures |
|---|---|
| Color | Mean absolute RGB difference divided by two for inputs in [−1, 1]. |
| Gradient | One minus local gradient magnitude similarity. The scoring filter uses Prewitt derivatives and a reduced-resolution grayscale image. |
| VGG features | Sum of local feature discrepancies over three frozen VGG-16 layers. |
| Combined | Equal mean of the three maps after standardization using normal validation pixels. |

A 9 × 9 local average suppresses isolated responses. The largest value of the multiscale map in the evaluation region becomes the piece score. Image AUROC compares defective pieces with normal pieces. Pixel AUROC compares annotated defect locations with background. Tied scores receive half credit in the current evaluator.

## Convergence and generalization

On woven grid at seed 0, validation MSE after 64 recurrent steps fell from 0.1504 at the first optimizer update to 0.0253 at update 2,000. Running the model for 256 steps initially increased the error to 0.9545. By the end of training, the longer rollout achieved 0.0158. Filling hidden pixels with gray gave 0.1114. These values use fixed validation masks. [Training log](runs/grid_grid/log.csv)

We also compared training, validation and normal test images under the same inspection task. The seed-0 model reconstructed each image with blocks of side 16. The table gives **center-crop RGB MSE × 1,000** on 24 sampled training images, 24 validation images and all normal test images per texture.

| Texture | Training | Validation | Normal test |
|---|---:|---:|---:|
| Carpet | 12.03 | 11.93 | 13.75 |
| Grid | 5.27 | 5.49 | 5.45 |
| Leather | 2.22 | 1.97 | 4.04 |
| Tile | 21.29 | 27.16 | 19.24 |
| Wood | 1.67 | 1.85 | 1.42 |

Grid stayed near 5.4 across all three splits. Leather showed the largest relative increase from training to normal test images. Tile had the largest reconstruction errors even on intact material, which makes a large RGB residual harder to interpret as evidence of a defect.

## Experimental results

### Detection and localization

The original study evaluated the central 224 × 224 crop. Each model was trained on one texture. The table gives **image AUROC, mean ± standard deviation across training seeds 0, 1 and 2**. The final row averages textures within each seed before calculating variation across seeds.

| Texture | Color | VGG features |
|---|---:|---:|
| Carpet | 0.913 ± 0.010 | 0.957 ± 0.005 |
| Grid | 0.903 ± 0.034 | 0.977 ± 0.003 |
| Leather | **0.997 ± 0.004** | 0.928 ± 0.017 |
| Tile | 0.856 ± 0.013 | **0.989 ± 0.003** |
| Wood | 0.973 ± 0.003 | 0.965 ± 0.007 |
| **Five-texture mean** | **0.928 ± 0.004** | **0.963 ± 0.002** |

Switching from color to VGG improved tile image AUROC by 0.133 and reduced leather image AUROC by 0.069. Across the five textures, historical mean **pixel AUROC** rose from 0.878 to 0.926. The gradient and combined scores reached mean **image AUROCs** of 0.871 and 0.962. All seeds used the same test photographs, so these standard deviations measure training variability.

The archived evaluator assigned distinct ranks to equal scores. A tie-aware check covered 197 series of saved image scores, giving half credit for ties. The largest difference was 0.000418, including the effects of rounding stored scores. The historical tables retain the archived metrics. The paired crop and full-frame measurements below use the revised evaluator.

### Comparison with U-Net and PatchCore

The U-Nets reconstruct the same masked images using an encoder and decoder with skip connections. The table compares seed-0 reconstruction models on the historical center crop, averaging AUROC across the five textures.

| Reconstruction model | Trainable weights | Image, color | Pixel, color | Image, VGG | Pixel, VGG |
|---|---:|---:|---:|---:|---:|
| NCA | 7,872 | 0.926 | 0.876 | 0.963 | 0.927 |
| Small U-Net | 7,427 | 0.885 | 0.791 | 0.809 | 0.782 |
| Medium U-Net | 471,907 | 0.931 | 0.870 | 0.926 | 0.892 |
| Medium U-Net, 10,000 updates | 471,907 | 0.943 | 0.894 | 0.965 | 0.944 |

Reduced PatchCore extracts local descriptors from a pretrained WideResNet-50-2 and retains 10% of the normal training descriptors in a memory bank. The distance to the nearest stored descriptor scores each test region. PatchCore reached **0.989 image AUROC** using the largest regional distance, 0.987 using the maximum of the smoothed map and **0.968 pixel AUROC**. It received the center crop directly. The reconstructors could use the surrounding margin before scoring that crop.

### Ablations, latency and limits

- **Inference steps.** Reducing the rollout from 128 to 64 steps changed seed-0 mean image AUROC from 0.926 to 0.929 for color and from 0.963 to 0.965 for VGG. On grid, including blocks of side 32 in training produced a multiscale color image AUROC of 0.981 in one run. The three standard runs scored 0.883, 0.942 and 0.885. The larger training blocks were tested on grid alone.
- **Storage and latency.** The NCA rule occupies about 31 kB in single precision. On a Radeon RX 9070 XT, historical batch-one timings on carpet were 733 ms per image for NCA with color, 27 ms for small U-Net, 43 ms for medium U-Net and 15 ms for PatchCore. The 43 ms measurement used the medium architecture. The historical 743 ms estimate for NCA with VGG adds two separately timed operations. The current benchmark measures complete tensor-to-score inspections and reports median and p95 latency.
- **Borders and sample size.** The center crop was chosen after exploratory inspection of grid and carpet. On grid image `glue/008`, it excludes all 156 annotated defect pixels, although the image still counts as defective for image AUROC. Wood has only 19 normal test images. An unusually high score on a few intact pieces can change its ranking substantially.

## Re-evaluation with tie-aware AUROC

The saved re-evaluation covers four of the 15 texture and seed combinations: carpet, grid, leather and tile at seed 0. Each includes the central 224 × 224 crop and the full 256 × 256 image. Results for wood at seed 0 and all five textures at seeds 1 and 2 are missing, so a revised five-texture, three-seed mean is unavailable.

The following paired results use the woven-grid checkpoint at seed 0. Both regions were scored from identical reconstructions of all 78 grid test images. Image AUROCs were independently checked by enumerating all defective/normal pairs.

| Score | Image, 224 | Image, 256 | Pixel, 224 | Pixel, 256 |
|---|---:|---:|---:|---:|
| Color | 0.8830 | 0.7444 | 0.8378 | 0.7903 |
| Gradient | 0.7460 | 0.4144 | 0.8329 | 0.7706 |
| VGG features | 0.9758 | 0.7870 | 0.9376 | 0.9030 |
| Combined | 0.9566 | 0.4946 | 0.9081 | 0.8576 |

A 256-pixel region includes the borders of the resized image. The 224-pixel region reproduces the historical crop. The combined score uses normal validation statistics specific to each region. [Per-image scores and metrics](results/scoring/)

## Setup

From a terminal with Git and Python 3.13 installed:

```sh
git clone https://github.com/gdhfontoura/NCAs-for-Anomaly-Detection.git
cd NCAs-for-Anomaly-Detection
```

Create and activate a virtual environment. On Windows PowerShell:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

On Linux or macOS:

```sh
python3.13 -m venv .venv
source .venv/bin/activate
```

Run the following from the project root on either platform:

```sh
python -m pip install -r requirements.txt
python test_project.py
python setup_data.py
```

The tests use the 39 trained checkpoints included in `runs/` and can run on CPU before downloading data. The setup command downloads about **2.97 GB** into `data/`, including all five MVTec AD textures, their annotations and licenses, and the VGG-16 and WideResNet-50-2 weights used by the experiments. It checks each file against the SHA-256 recorded for the experimental copy. Rerun the same command after an interruption to reuse verified files. The external files are excluded from Git.

For a smaller first run, use `python setup_data.py --categories grid` in place of the full download. This prepares grid and both feature networks. To verify an existing installation offline, run `python setup_data.py --check` (add `--categories grid` for a grid-only installation).

The texture download uses a pinned public mirror of MVTec AD. The images and masks retain their CC BY-NC-SA 4.0 license. The weights are downloaded from PyTorch. [Original dataset](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) · [Dataset mirror and revision](https://huggingface.co/datasets/foersben/mvtec-ad/tree/c75b39616f84db43677bcc8228caaafaf5096d7f) · [VGG-16 weights](https://download.pytorch.org/models/vgg16-397923af.pth) · [WideResNet-50-2 weights](https://download.pytorch.org/models/wide_resnet50_2-95faca4d.pth)

### First inspection

Use the trained grid model on real test photographs with a small image size and a short rollout:

```sh
python detect.py --category grid --runs grid_grid --size 64 --center 56 --steps 2 --block-sizes 8 --output results/first_inspection
```

Open `results/first_inspection/figs/detection_grid_grid_8.png` to see the inputs, annotations, reconstructions and anomaly maps. The published measurements use 256-pixel images and longer rollouts. The full experiments are computationally intensive on CPU. For GPU execution, install a compatible PyTorch and torchvision pair for your device and driver. The original Windows GPU environment used torch 2.13.0+rocm10.1.0, torchvision 0.28.0+rocm10.1.0, NumPy 2.5.3 and Pillow 12.3.0.

## Training

```powershell
python train.py --category grid --run grid_demo --mask-type grid --grid-sizes 8 16 --pool 256 --refresh 2 --weight-perceptual 0.1 --seed 0
python train_unet.py --category grid --run grid_demo_unet --widths 8 12 16 --convs 1
```

Each new run has its own directory under `runs/` with the configuration, CSV log and inference weights. Choose a fresh run name. To resume a new-format interrupted job, repeat its original command with `--resume`. Each training checkpoint stores optimizer and scheduler states, random generators, running statistics and the NCA pool. The 39 historical model files were migrated with their learned weights intact. Their available configurations document architecture; the complete original training state cannot be inferred from an inference checkpoint.

## Evaluation

```powershell
# Inspect the included grid checkpoint or the newly trained model.
python score.py --categories grid --suffix _grid --name grid_seed0_local
python score.py --categories grid --suffix _demo --name grid_demo

# All five categories, each of three trained seeds. Each file includes both regions.
python score.py --suffix _grid --name seed0 --no-figures
python score.py --suffix _grid_s1 --name seed1 --no-figures
python score.py --suffix _grid_s2 --name seed2 --no-figures
python summarize_results.py

# Reference methods, generalization and complete inspection latency.
python score.py --categories grid --suffix _unet_small --name small_unet
python patchcore.py --categories grid
python generalization.py --categories grid
python benchmark.py --category carpet --n 16
```

Scoring writes JSON and optional galleries under `results/scoring/`. Each category has a `regions` entry keyed by side length, with full-precision per-image scores and metrics per score and block size. Use `python <script>.py --help` for the configurable training, evaluation and benchmark commands.

## Code guide

| Files | Role |
|---|---|
| [nca.py](nca.py), [train.py](train.py), [losses.py](losses.py) | Update rule, normal-image training, pool and losses |
| [detect.py](detect.py), [score.py](score.py), [evaluate.py](evaluate.py) | Masked reconstruction, maps, ranking metrics and reconstruction controls |
| [models.py](models.py), [train_unet.py](train_unet.py), [patchcore.py](patchcore.py) | Checkpoint loading and comparison methods |
| [compare_runs.py](compare_runs.py), [roc_curves.py](roc_curves.py), [model_gallery.py](model_gallery.py) | Trajectories, operating curves and visual comparisons |
| [generalization.py](generalization.py), [benchmark.py](benchmark.py), [test_project.py](test_project.py) | Split comparison, inference timing and regression checks |

## Sources and acknowledgments

- Local learned update rules and texture synthesis: [Mordvintsev et al., Growing Neural Cellular Automata (2020)](https://distill.pub/2020/growing-ca/) and [Niklasson et al., Self-Organising Textures (2021)](https://distill.pub/selforg/2021/textures/).
- Data and annotations: [Bergmann et al., MVTec AD (2019)](https://www.mvtec.com/company/research/datasets/mvtec-ad). Example photographs and derived panels use the dataset's CC BY-NC-SA 4.0 terms.
- Feature representation and perceptual loss: [Simonyan and Zisserman, VGG (2014)](https://arxiv.org/abs/1409.1556) and [Johnson et al. (2016)](https://arxiv.org/abs/1603.08155).
- Gradient similarity and inspection by inpainting: [Xue et al.](https://arxiv.org/abs/1308.3052) and [Zavrtanik et al., RIAD (2021)](https://doi.org/10.1016/j.patcog.2020.107706).
- Comparison architectures: [Ronneberger et al., U-Net (2015)](https://arxiv.org/abs/1505.04597) and [Roth et al., PatchCore (2022)](https://arxiv.org/abs/2106.08265).
- Background demonstrations: [Emergent Garden, What are neural cellular automata?](https://youtu.be/3H79ZcBuw4M) and [Neural Patterns](https://neuralpatterns.io).
