# Third-party code

This repository includes code from the projects below. Their files keep their original
copyright headers; the license texts are in [`licenses/`](licenses/).

| Files | Source | License |
|---|---|---|
| `hni_sam/semantic_sam/`, `hni_sam/tasks/`, `hni_sam/utils/` | [Semantic-SAM](https://github.com/UX-Decoder/Semantic-SAM) | Apache-2.0 (as declared in its `pyproject.toml`); individual files also carry MIT (Microsoft) or Apache-2.0 headers from the projects below |
| `hni_sam/semantic_sam/body/`, `hni_sam/semantic_sam/modules/` (parts) | [Mask DINO](https://github.com/IDEA-Research/MaskDINO), [Detectron2](https://github.com/facebookresearch/detectron2) | Apache-2.0 |
| `hni_sam/semantic_sam/body/encoder/ops/` | [Deformable DETR](https://github.com/fundamentalvision/Deformable-DETR) | Apache-2.0 |
| `hni_sam/semantic_sam/backbone/` (Swin, FocalNet) | [Swin Transformer](https://github.com/microsoft/Swin-Transformer), [FocalNet](https://github.com/microsoft/FocalNet) | MIT |
| `hni_sam/utils/sam_utils/` | [Segment Anything](https://github.com/facebookresearch/segment-anything) | Apache-2.0 |
| `configs/semantic_sam_only_sa-1b_swinT.yaml` | [Semantic-SAM](https://github.com/UX-Decoder/Semantic-SAM) | Apache-2.0 |
| `hni_sam/tcav/` | [TCAV](https://github.com/tensorflow/tcav) | Apache-2.0 |
| `hni_sam/ace/ace.py`, `hni_sam/ace/ace_helpers.py` (adapted) | [ACE](https://github.com/amiratag/ACE) | MIT, see [`licenses/ACE-MIT.txt`](licenses/ACE-MIT.txt) |

Some of these files were modified for this project (PyTorch models, Semantic-SAM
segmentation, concept matching).
