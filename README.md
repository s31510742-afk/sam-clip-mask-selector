# SAM + CLIP Interactive Mask Selector

A local interactive image-mask selection workflow that combines the
[Segment Anything Model (SAM)](https://github.com/facebookresearch/segment-anything)
with [OpenCLIP](https://github.com/mlfoundations/open_clip).

The project first generates candidate masks with SAM, builds a CLIP feature
index for those masks, and then provides an OpenCV-based Viewer for text-guided
search and manual refinement.

## Features

- Automatic mask generation with SAM
- Optional mask-tree post-processing and candidate refinement
- Text-guided mask retrieval with OpenCLIP
- Manual single-mask selection with `Ctrl + Left click`
- Multi-mask rectangular selection with `Right-drag`
- ADD and SUB refinement modes
- Final Hard Mask and feathered Soft Mask export
- Local and offline inference after model checkpoints are prepared
- CPU-friendly workflow with optional CUDA support

## Demo

| Viewer overlay | Exported mask |
|---|---|
| ![Viewer overlay](assets/demo_viewer_overlay.png) | ![Final mask](assets/demo_final_mask.png) |

## Workflow

```text
Input image
    ↓
SAM automatic mask generation
    ↓
Optional tree-based refinement
    ↓
OpenCLIP feature-index construction
    ↓
Text query or manual mask selection
    ↓
ADD / SUB refinement
    ↓
Hard Mask and Soft Mask export
```

## Repository Structure

```text
sam-clip-mask-selector/
├─ assets/                      Demo images used by this README
├─ images/                      Input images
├─ results/                     Generated outputs; ignored by Git
├─ scripts/
│  ├─ config.bat                Shared Windows batch settings
│  ├─ 01_run_sam.bat
│  ├─ 02_run_clip_index.bat
│  └─ 03_run_viewer.bat
├─ src/
│  ├─ auto_segment.py
│  ├─ clip_build_index.py
│  └─ sam_viewer.py
├─ weights/                     Local model checkpoints; ignored by Git
│  └─ README.md
├─ .gitignore
├─ environment.yml
├─ requirements.txt
└─ README.md
```

## Requirements

- Windows 10 or 11 is recommended for the provided `.bat` scripts
- Python 3.10
- CPU execution is supported
- CUDA is optional
- Approximately several gigabytes of free disk space for environments,
  checkpoints, and generated masks

The Viewer uses Tkinter to detect screen size. The Conda environment file
installs Tk automatically.

## Installation

### Option A: Conda environment

From Anaconda Prompt:

```bat
cd /d path\to\sam-clip-mask-selector
conda env create -f environment.yml
conda activate sam-clip-selector
```

### Option B: Existing Python environment

Create and activate a Python 3.10 environment, then run:

```bat
pip install -r requirements.txt
```

On Windows, Tkinter is normally included with the official Python installer.
When using Conda, prefer `environment.yml`.

## Model Checkpoints

Model files are intentionally excluded from Git because they are large.

Place these two files in `weights/`:

```text
weights/
├─ sam_vit_b_01ec64.pth
└─ open_clip_pytorch_model.bin
```

The OpenCLIP checkpoint must be compatible with the `ViT-B-32` architecture
used by the source code. See [weights/README.md](weights/README.md) for details.

## Quick Start on Windows

The batch scripts use settings from `scripts/config.bat`.

1. Activate the environment.
2. Open the repository root.
3. Run the three stages in order.

```bat
conda activate sam-clip-selector
cd /d path\to\sam-clip-mask-selector

scripts\01_run_sam.bat
scripts\02_run_clip_index.bat
scripts\03_run_viewer.bat
```

The default configuration uses:

```bat
set "IMAGE=images\demo_fruits.JPG"
set "SAM_MODE=raw"
set "USE_POST_PROCESS=--post-process"
set "RESULT_MODE=raw_tree_refine"
```

Edit `scripts/config.bat` to use another image or result mode.

## Direct Python Commands

Batch scripts provide the recommended default workflow, while direct Python
commands allow full parameter customization.

### 1. Generate SAM masks

```bat
python src\auto_segment.py images\demo_fruits.JPG --mode raw --post-process
```

### 2. Build the CLIP feature index

```bat
python src\clip_build_index.py images\demo_fruits.JPG --mode raw_tree_refine
```

### 3. Launch the Viewer

```bat
python src\sam_viewer.py images\demo_fruits.JPG --mode raw_tree_refine --use-clip-index
```

Use `--help` to inspect the options for any script:

```bat
python src\auto_segment.py --help
python src\clip_build_index.py --help
python src\sam_viewer.py --help
```

## Viewer Controls

### Initial selection

| Control | Action |
|---|---|
| Left click | Inspect the mask at the clicked position |
| Ctrl + Left click | Select or deselect one mask |
| Right-drag | Select multiple masks inside a rectangular region |
| `a` / `d` | View the previous or next mask |
| `t` | Enter a text query |
| `[` / `]` | Decrease or increase Top-K |
| `Enter` | Add current text-query candidates to the base selection |

### Refinement and output

| Control | Action |
|---|---|
| `1` | Switch to ADD mode |
| `2` | Switch to SUB mode |
| `f` | Preview the final `base selection + ADD - SUB` result |
| `e` | Export the final Hard Mask and Soft Mask |
| `s` | Save the current overlay, selected mask, and Viewer state |
| `z` | Clear all selections |
| `q` | Quit the Viewer |

The initial manual selection and CLIP query results form the base selection.
ADD and SUB are only needed when further correction is required.

## Outputs

Generated files are written under:

```text
results/<image_name>_<mode>/
```

Typical contents include:

```text
highres_masks/
output_masks/
clip_index/
mask_tree.txt
resized_input.jpg
viewer_output/
```

The Viewer exports:

- Final Hard Mask: binary mask with hard boundaries
- Final Soft Mask: Gaussian-feathered mask for downstream blending
- Optional overlay image and Viewer state file

The `results/` directory is ignored by Git except for `results/.gitkeep`.

## Notes

- SAM automatic mask generation can take several minutes on CPU.
- Building the CLIP index is normally required only once for each mask set.
- Text search uses the prebuilt CLIP index and is much faster than regenerating
  SAM masks.
- Rectangular selection chooses from masks that already exist; it does not
  rerun SAM or generate a new prompt-based mask.
- Different images may require different SAM parameters or Top-K values.

## License and Model Terms

This repository contains project source code only. SAM and OpenCLIP have their
own licenses and model terms. Review the upstream projects before redistribution
or commercial use.
