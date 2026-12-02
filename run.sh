#!/bin/bash
# Full pipeline on the ImageNet vehicle classes. Run from the repository root.
set -e

WORK_DIR=result/GoogleNet_segment2_cluster25_img200/feature.16
SAVE_FLAG=match_cos_diff_4con

# Step 1: Discover concepts
CUDA_VISIBLE_DEVICES=0 python hni_sam/discover_concept.py --max_imgs 200

CONCEPTS=configs/vehicle_concepts_corrected.json
if [ ! -f "$CONCEPTS" ]; then
  echo "Step 1 done. Choose four concepts per class (see $WORK_DIR/concept_visualization/),"
  echo "save them in $CONCEPTS, then run this script again."
  exit 0
fi

# Step 2: Match concepts
# For the training set
CUDA_VISIBLE_DEVICES=0 python hni_sam/match.py --save_flag $SAVE_FLAG --working_dir $WORK_DIR
# For the validation set
CUDA_VISIBLE_DEVICES=0 python hni_sam/match.py --dataset val --save_flag $SAVE_FLAG --working_dir $WORK_DIR

# Step 3: Train the graph reasoning network
CUDA_VISIBLE_DEVICES=0 python hni_sam/gnn/train_grn.py --match_dir $WORK_DIR/$SAVE_FLAG
