# ReMIND MRI interpolation benchmark

Code and reproduction materials for *Does Anatomical Guidance Improve Through-Plane MRI Super-Resolution?* The benchmark evaluates two 3× through-plane degradation protocols on the frozen 85-patient ReMIND v1 cohort. Replay uses the bundled scores to rebuild all three numerical tables in the current IEEE and CARS drafts. An image rerun uses local TCIA data and the pinned external tools.

| ID | Inputs at inference | Objective or operation |
|---|---|---|
| E0 | Sparse MRI | Linear and cubic interpolation |
| E1 | Sparse MRI | Intensity MAE |
| E2 | MRI and signed ventricular distances | Intensity MAE |
| E3 | Same as E2 | MAE plus directional boundary loss |
| E4 | Same as E1 | MAE plus full-gradient boundary loss during training |
| SMORE | One sparse scan | Self-supervised reconstruction, thick protocol only |

Use uppercase IDs at the command line. Internal keys in src are historical implementation names. The mapping in reproduction/__init__.py is the single entry point. The old occupancy pilot is outside this comparison.

## Results

The study used 85 preoperative T1-weighted scans from ReMIND v1, with 55 patients for training, 10 for validation, and 20 held out for testing. The table shows thick-slice results across the full volume. For each U-Net, scores were averaged across seeds 42 and 43 within each patient and then across patients.

| Method | Ventricular band MAE ↓ (% of intensity range) | Whole-volume MAE ↓ (native units) | PSNR ↑ (dB) | Axial SSIM ↑ | Ventricular Dice ↑ | Ventricular HD95 ↓ (mm) |
|---|---:|---:|---:|---:|---:|---:|
| Linear | 1.895 | 14.84 | 34.62 | 0.9536 | 0.9472 | 1.14 |
| Cubic | 1.763 | 13.74 | 35.42 | 0.9584 | 0.9442 | 1.18 |
| SMORE | **1.485** | **12.01** | **36.88** | **0.9687** | 0.9469 | **1.05** |
| E1 | 1.565 | 12.30 | 36.66 | 0.9664 | 0.9463 | 1.16 |
| E2 | 1.740 | 13.59 | 35.95 | 0.9613 | 0.9316 | 1.56 |
| E3 | 1.678 | 13.30 | 36.07 | 0.9626 | 0.9337 | 1.51 |
| E4 | 1.535 | 12.36 | 36.62 | 0.9662 | **0.9493** | 1.12 |

- **Thick slices.** SMORE led on all four intensity metrics in the table. E4 reduced MAE within 2 mm of the ventricular planning boundary by 0.030 percentage points compared with E1, while whole-volume MAE rose by 0.059 native intensity units. [Image results](reproduction/expected/scores.tex)
- **Skipped slices.** E4 led on the four intensity metrics measured on missing planes, with a band MAE of 2.244%, a native MAE of 17.71, PSNR of 33.58 dB, and SSIM of 0.9355. [Skipped-slice results](reproduction/expected/scores.tex)
- **Segmentation agreement.** On thick slices, E4 had the highest ventricular Dice. E2 and E3 had lower Dice than E1 in both the ventricles and the thalamus. Dice and HD95 compare SynthSeg masks from reconstructed and original scans. They measure agreement between those masks. [Geometry results](reproduction/expected/reconstruction.tex)
- **Seed sensitivity.** Seed 44 reversed E4’s thick-slice boundary MAE advantage over E1. At that seed, E2 and E3 produced blank images on both protocols. [Seed results](reproduction/expected/seeds.tex)

## Replay the reported numbers

From the extracted project root with Python 3.9 on macOS or Linux

~~~sh
python3.9 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.0.2
python -m reproduction reproduce
python -m unittest tests.test_reproduction.PaperResults
~~~

Compare outputs/reproduction/replay with reproduction/expected. The tests check all three LaTeX tables and the 120 plotted differences. `scores.tex`, `seeds.tex`, and `reconstruction.tex` match the corresponding tables in both drafts. The 1,640 derived rows in reproduction/scores.csv have local case indices in place of ReMIND identifiers, native MAE, PSNR in dB, axial SSIM and regional MAE in percent of the patient reference range. The glioma field is blank when the planning mask was unavailable. No MRI volumes or trained weights are bundled. The roster uses SHA-256 hashes of series ZIP names to match a locally held copy of the original release. The bundled reconstruction geometry and input-mask agreement rows use the same case indices.

- scores.tex uses the post hoc matched seeds 42 and 43, plus linear, cubic and SMORE. Scores are averaged within patient before averaging patients.
- seeds.tex keeps seed 44, including blank E2 and E3 predictions. The revised decoder column uses all three fresh fits of E2 and E3. Never replace an original run with its repeat.
- means.csv and paired.csv include per-seed, matched, three-seed and revised comparisons. In the revised group, unchanged comparators use all original seeds. Negative MAE differences favor the first arm. The four Holm-adjusted sign-flip tests apply only to original three-seed thick-slice ventricular error. Patient percentile intervals use 20,000 resamples with seed 42. These exploratory comparisons reuse one held-out cohort.
- `reconstruction.tex` reports whole-volume and missing-plane image scores alongside bilateral ventricle and thalamus Dice and HD95. The 420 geometry rows use matched seeds 42 and 43. The analysis averages the two fits within each patient before averaging patients. Replay also writes paired differences, crop sensitivity, and input-mask agreement summaries.
- paired_points.csv contains the matched boundary differences for Fig. 1. With Matplotlib installed, run the following from the extracted root to redraw the single-column plot.

~~~sh
python -m pip install matplotlib==3.9.4
python -m reproduction.plot
~~~

## Windows

### Replay tables in PowerShell

Install 64-bit Python 3.11 with the Windows launcher. In PowerShell, open the repository folder and run these commands. Replay needs only NumPy and the bundled scores.

~~~powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy==2.0.2
.\.venv\Scripts\python.exe -m reproduction reproduce
.\.venv\Scripts\python.exe -m unittest tests.test_reproduction.PaperResults
~~~

The tables are written to `outputs\reproduction\replay`. To redraw Figure 1, install Matplotlib and run the plot module from the same folder. [Python virtual environments on Windows](https://docs.python.org/3/library/venv.html)

~~~powershell
.\.venv\Scripts\python.exe -m pip install matplotlib==3.9.4
.\.venv\Scripts\python.exe -m reproduction.plot
~~~

### Rerun the image experiments in WSL 2

Use Ubuntu in WSL 2 for DICOM preparation, SynthSeg, training, and SMORE. From an administrator PowerShell, install WSL if needed, restart Windows, and use `wsl -l -v` to confirm Ubuntu uses version 2. [Microsoft WSL setup](https://learn.microsoft.com/windows/wsl/install)

~~~powershell
wsl --install -d Ubuntu
~~~

In the Ubuntu terminal, install the Linux build of Miniforge and open a new terminal. Clone or copy the repo into Ubuntu’s home directory. From the repo root, create the Python 3.9 environment used by the image workflow. [Miniforge installation](https://github.com/conda-forge/miniforge#install)

~~~bash
conda create -n mri-benchmark python=3.9 pip
conda activate mri-benchmark
python -m pip install -r requirements.txt
~~~

Download [ReMIND v1](https://www.cancerimagingarchive.net/collection/remind/) with the Windows [TCIA Data Retriever](https://www.cancerimagingarchive.net/tcia-data-retriever/). Keep the MRI and DICOM SEG folders. The Windows path `C:\Users\YOUR_NAME\Downloads\ReMIND-v1` appears in Ubuntu under `/mnt/c/Users/YOUR_NAME/Downloads/ReMIND-v1`. Set `DATA` to your actual download folder in the Ubuntu terminal.

Follow [Rerun from the images](#rerun-from-the-images) in Ubuntu, using `"$DATA"` in place of the example data path. Set up the separate SynthSeg environment as shown there. Start with the small CPU check before training the full cohort.

~~~bash
DATA='/mnt/c/Users/YOUR_NAME/Downloads/ReMIND-v1'
python -m reproduction smoke "$DATA"
~~~

For CUDA on WSL 2, check that `torch.cuda.is_available()` returns `True` in the benchmark environment before passing `--gpu-id 0` to SMORE. For CPU, omit that argument. The macOS validation below covers replay and the small image check. The Windows and WSL 2 instructions have not been run on a Windows machine for this release.

## Rerun from the images

1. From the [ReMIND v1 collection](https://www.cancerimagingarchive.net/collection/remind/), download the **Images and Segmentations (DICOM)** manifest and open it with the TCIA Data Retriever. Keep the MRI and DICOM SEG series and retain the series folder structure. The full download is about 44 GB. The clinical spreadsheet, ultrasound series, and separate NRRD masks are optional for this benchmark.
2. Pass the download directory to `prepare`. It accepts the standard Retriever layout of one DICOM series per folder with `.dcm` files, or existing per-series archives named `<SeriesInstanceUID>.zip`. For loose DICOMs, it reads the series UID and stages ZIPs for the required series under the run output directory. It verifies the converted NIfTI checksums against the frozen roster. Keep the download outside the repo.
3. Use a fresh checkout for a complete rerun and allow room for the converted scans, segmentations, and checkpoints. The reported full study used Apple Metal and an NVIDIA A30. CPU is suitable for the smaller check.

[TCIA Data Retriever download and instructions](https://www.cancerimagingarchive.net/tcia-data-retriever/)

~~~sh
python -m pip install -r requirements.txt
python -m unittest tests.test_reproduction
python -m reproduction prepare /path/to/TCIA_v1
python -m reproduction score E0
~~~

Preparation reconstructs 85 HR scans and the 30 eligible test masks using the fixed roster in the original sampling order. It creates both 3× protocols and the 55/10/20 split. Planning labels are held out of optimization. The following step needs the original SynthSeg v1 weights and a separate TensorFlow environment. Ensure the model file is downloaded, including Git LFS content where applicable.

~~~sh
git clone https://github.com/BBillot/SynthSeg.git .synthseg
git -C .synthseg checkout 2a2aa3bbfccb83f8253a51ca8b329b9938a2646d
python3.9 -m venv .seg-env
.seg-env/bin/python -m pip install -r requirements-synthseg.txt
python -m reproduction segment
~~~

Run each training command once. Each model trains for 6,000 updates per protocol per seed. For a single fit use, for example, python -m reproduction train E2 --protocol thick --seed 42 instead of the batch command. Existing checkpoint folders are protected. Use a fresh workspace to restart. The full scoring command expects all three seeds of each requested network.

~~~sh
python -m reproduction train E1 E4
python -m reproduction train E2 E3
python -m reproduction score E1 E2 E3 E4
python -m reproduction train E2 E3 --revised
python -m reproduction score E2 E3 --revised
~~~

The revised experiment changes the decoder activations to LeakyReLU with slope 0.01. Original models use ReLU. The study used Apple Metal for E1/E4 and an NVIDIA A30 for E2/E3. Torch selects CUDA, then Metal, then CPU. The original seed 44 failures are empirical findings. Numerical identity after retraining can depend on the backend, package versions and nondeterministic kernels.

SMORE requires the pinned upstream code and separate legacy dependencies. Use an NVIDIA GPU with a compatible PyTorch build or omit --gpu-id for slow CPU execution. The publication budget is 832,000 patches per held-out scan with NumPy seed 42. Only use the thick protocol.

~~~sh
git clone https://gitlab.com/iacl/smore.git .smore
git -C .smore checkout 875e54d0e05161b55aba8791ce5137bf73ba0dbe
python -m pip install --target .deps --no-deps -r requirements-smore.txt
python -m reproduction score SMORE --protocol thick --gpu-id 0
python -m reproduction analyze
~~~

New scores live under outputs/reproduction/scores. Analyze requires complete coverage and writes outputs/reproduction/analysis. It never fills missing runs from the bundled scores. The replay command always uses the archived scores. No cluster setup is required for replay.

To recompute the shape analyses and draw the two image figures, run after scoring the original fits and SMORE.

~~~sh
python -m reproduction geometry --gpu-id 0
python -m reproduction.figures
~~~

Use no GPU argument for CPU SMORE. Geometry regenerates and segments the matched fits independently, computes agreement on the native HR grid, and writes derived scores and summaries under `outputs/reproduction/geometry/`. The image figures go to `outputs/reproduction/figures/`. Fresh training can change the numbers and image panels. Replay always reads the frozen scores.

## Small image check

After installing the benchmark requirements and setting up SynthSeg, run the following from the repo root.

~~~sh
python -m reproduction smoke /path/to/ReMIND-v1-download
~~~

The check prepares one case per split, verifies the NIfTI checksums, simulates both protocols, reconstructs the test case using cubic interpolation, and runs SynthSeg and scoring. It writes image metrics, Dice, and HD95 under `outputs/smoke/geometry/`. No GPU is required. Use a fresh checkout to rerun from scratch.

## Release verification

The private review release covers the December 23, 2026 drafts. The source draft SHA-256 values are listed here to identify the exact snapshots.

| Draft | SHA-256 of the draft's `main.tex` |
| --- | --- |
| IEEE | `ece5ce7dd2647326427ec921db5e938ce3bb06ef3bb8c8d6904d8411ab877199` |
| CARS | `719be7c1952e65556dc5fe63db79c0756d3fdec2b62594b81f604a20dbe1a0ca` |

On macOS arm64 with Python 3.9.6, the clean-checkout replay matched all three draft tables and all five tests passed. The CPU image check ran both degradation protocols through cubic reconstruction, SynthSeg v1, and image and shape scoring. NIfTI checksums matched when preparing the same subset from series ZIPs and an NBIA-style loose DICOM layout. Full-cohort retraining, the full geometry rerun, and figures produced from fresh fits were outside this validation run.

## Attribution

- Juvekar, P., Dorent, R., Kögl, F., Torio, E., Barr, C., Rigolo, L., Galvin, C., Jowkar, N., Kazi, A., Haouchine, N., Cheema, H., Navab, N., Pieper, S., Wells, W. M., Bi, W. L., Golby, A., Frisken, S., & Kapur, T. (2023). *The Brain Resection Multimodal Imaging Database (ReMIND)* (Version 1) [dataset]. The Cancer Imaging Archive. This repository distributes derived scores from experiments on the data. [Dataset DOI](https://doi.org/10.7937/3RAG-D070) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [Data paper](https://doi.org/10.1038/s41597-024-03295-z) · [TCIA usage policy](https://www.cancerimagingarchive.net/data-usage-policies-and-restrictions/)
- Zhao et al. (2021). *SMORE: A Self-Supervised Anti-Aliasing and Super-Resolution Algorithm for MRI Using Deep Learning*. [Paper](https://doi.org/10.1109/TMI.2020.3037187) · [Pinned source](https://gitlab.com/iacl/smore/-/tree/875e54d0e05161b55aba8791ce5137bf73ba0dbe)
- Remedios et al. (2023). *Self-Supervised Super-Resolution for Anisotropic MR Images with and Without Slice Gap*. [Paper](https://doi.org/10.1007/978-3-031-44689-4_12)
- Billot et al. (2023). *SynthSeg: Segmentation of brain MRI scans of any contrast and resolution without retraining*. [Paper](https://doi.org/10.1016/j.media.2023.102789) · [Pinned source and v1 weights](https://github.com/BBillot/SynthSeg/tree/2a2aa3bbfccb83f8253a51ca8b329b9938a2646d)

See [study references](REFERENCES.tex) for the complete bibliography. Third-party repositories retain their own licenses.
