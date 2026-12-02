# Human–Network Interface (HNI)

Official implementation of **A Graphical Framework for Knowledge Exchange Between Humans and Neural Networks** (Journal of Imaging, 2026).

![Overview](assets/overview.png)

This repository contains the concept-graph pipeline on the ImageNet vehicle classes, in three steps:

1. **Concept discovery** (`hni_sam/discover_concept.py`) — segments the images of each class with [Semantic-SAM](https://github.com/UX-Decoder/Semantic-SAM), clusters the GoogLeNet activations of the segments into concepts (following [ACE](https://github.com/amiratag/ACE)), and computes CAVs and TCAV scores.
2. **Concept matching** (`hni_sam/match.py`) — for every image, matches its segments to the selected concepts of each class and saves the matched concept features and their positions.
3. **Graph reasoning** (`hni_sam/gnn/train_grn.py`) — builds one concept graph per class from the four matched concepts (the concept features as nodes, their positions as edge features) and trains the graph reasoning network to classify the image.

## Installation

The code needs a CUDA GPU.

```bash
conda create -n hni python=3.8 -y
conda activate hni

# 1. PyTorch and torchvision for your CUDA version, see https://pytorch.org
# 2. PyTorch Geometric, see https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html
# 3. Detectron2
pip install 'git+https://github.com/facebookresearch/detectron2.git'
# 4. The other dependencies
pip install -r requirements.txt
# 5. The multi-scale deformable attention op used by Semantic-SAM
cd hni_sam/semantic_sam/body/encoder/ops && sh make.sh && cd -
```

## Data and checkpoints

| Asset | Default location | Source |
|---|---|---|
| ImageNet (ILSVRC2012) `train/` and `val/` | `--source_dir` of `match.py` (`/path/to/ILSVRC/Data/CLS-LOC`) | [ImageNet](https://image-net.org/) |
| Images used for concept discovery, one folder per class | `--source_dir` of `discover_concept.py` (`/path/to/data/200`) | a subset of the ImageNet training images of each class |
| Index of the validation images, one folder per WordNet ID | `--val_index_dir` of `match.py` | file names (minus `.npy`) are the validation images used for each class |
| Semantic-SAM Swin-T checkpoint `swint_only_sam_many2many.pth` | `models/` (`--sam_ckpt`) | [Semantic-SAM release](https://github.com/UX-Decoder/Semantic-SAM/releases/download/checkpoint/swint_only_sam_many2many.pth) |
| Semantic-SAM config | `configs/semantic_sam_only_sa-1b_swinT.yaml` | included |
| GoogLeNet ImageNet weights | — | downloaded by torchvision |

The Semantic-SAM masks of each image are cached as `.npz` files under `--mask_dir` and reused on later runs.

Run all scripts from the repository root, since the config and checkpoint paths are relative to it.

## Class and concept files

- `configs/vehicle.json` — the classes, as `{"<class name>": "<WordNet ID>", ...}`. The order of the keys sets the class indices.
- `configs/vehicle_concepts_corrected.json` — the four concepts kept for each class, as `{"<class name>": [<cluster index>, ...], ...}`, where the indices refer to the clusters found in step 1. Create it after step 1: look at the examples of each concept in `<WORK_DIR>/concept_visualization/` (and the TCAV scores in `output_cam/<class>/cavs/ace_results.txt`) and list the four concepts to keep for each class.

## Usage

`run.sh` runs the whole pipeline. It stops after step 1 if `configs/vehicle_concepts_corrected.json` does not exist yet, so that you can choose the concepts first (see above), then run it again:

```bash
bash run.sh
```

which wraps:

```bash
WORK_DIR=result/GoogleNet_segment2_cluster25_img200/feature.16
SAVE_FLAG=match_cos_diff_4con

# Step 1: concept discovery
python hni_sam/discover_concept.py --max_imgs 200

# Step 2: concept matching, on the training and the validation images
python hni_sam/match.py --save_flag $SAVE_FLAG --working_dir $WORK_DIR
python hni_sam/match.py --dataset val --save_flag $SAVE_FLAG --working_dir $WORK_DIR

# Step 3: train the graph reasoning network
python hni_sam/gnn/train_grn.py --match_dir $WORK_DIR/$SAVE_FLAG
```

Each script lists its options with `--help`.

### Outputs

- Step 1 writes to `result/GoogleNet_segment2_cluster25_img200/feature.16/`: `output_cam/<class>/` holds the image patches, the concept clusters (`concepts/all_concept_dict.pkl`), the CAVs and the TCAV report (`cavs/ace_results.txt`); `concept_visualization/` holds examples of each concept.
- Step 2 writes `<WORK_DIR>/<SAVE_FLAG>/<train|val>/match_dict/<class>/googlenet_diff_acts_with_center.pth`, a dictionary `{image id: {class: {"diff": {concept: feature}, "center_point": {concept: (x, y)}}}}`, plus visualizations of the matched concepts under `img2vec/`.
- Step 3 caches the graph datasets under `<WORK_DIR>/<SAVE_FLAG>/<split>/` and writes the checkpoints (`model_GNN_<epoch>_epoch.pt`) and `accuracy.txt` to `<WORK_DIR>/<SAVE_FLAG>/train/model_test_*/`.

## Repository structure

```
run.sh                     # full pipeline
configs/                   # class, concept and Semantic-SAM config files
models/                    # Semantic-SAM checkpoint
hni_sam/
  discover_concept.py      # step 1: concept discovery
  match.py                 # step 2: concept matching
  gnn/train_grn.py         # step 3: graph reasoning network
  ace/                     # concept discovery, models and Grad-CAM
  semantic_sam/ tasks/ utils/   # Semantic-SAM
  tcav/                    # TCAV
```

## Citation

If you find this work useful, please cite:

```bibtex
@article{zheng2026graphical,
  title     = {A Graphical Framework for Knowledge Exchange Between Humans and Neural Networks},
  author    = {Zheng, Wanrong and Ge, Yunhao and Wang, Xingrui and Wu, Di and Xu, Zhi and Wu, Ziyan and Itti, Laurent},
  journal   = {Journal of Imaging},
  year      = {2026},
  publisher = {MDPI}
}
```

## Acknowledgments

This code builds on [Semantic-SAM](https://github.com/UX-Decoder/Semantic-SAM), [Segment Anything](https://github.com/facebookresearch/segment-anything), [ACE](https://github.com/amiratag/ACE) and [TCAV](https://github.com/tensorflow/tcav). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for their licenses.

## License

The code written for this project is released under the [MIT License](LICENSE). Third-party code keeps its own license, see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
