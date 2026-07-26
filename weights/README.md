# Model Checkpoints

Model checkpoints are not included in this repository because they are large
binary files and have separate upstream distribution terms.

Place the following files in this directory:

```text
weights/
├─ sam_vit_b_01ec64.pth
└─ open_clip_pytorch_model.bin
```

## 1. SAM checkpoint

Required filename:

```text
sam_vit_b_01ec64.pth
```

The source code uses the Segment Anything `ViT-B` model by default. Obtain the
checkpoint from the official Meta Segment Anything project.

## 2. OpenCLIP checkpoint

Required filename:

```text
open_clip_pytorch_model.bin
```

The checkpoint must be compatible with the OpenCLIP `ViT-B-32` architecture
used by:

```python
open_clip.create_model_and_transforms(
    "ViT-B-32",
    pretrained=None
)
```

The code loads the local checkpoint directly with `torch.load`, so the file must
contain a compatible PyTorch state dictionary.

## Important

Do not commit model checkpoints to GitHub.

The repository `.gitignore` excludes every file in `weights/` except this
README and an optional `.gitkeep` file.

Before committing, verify the protection with:

```bat
git check-ignore -v weights\sam_vit_b_01ec64.pth
git check-ignore -v weights\open_clip_pytorch_model.bin
```
