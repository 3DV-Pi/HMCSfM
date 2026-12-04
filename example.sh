#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 || $# -gt 4 ]]; then
  echo "Usage: $0 DATABASE_PATH IMAGE_PATH OUTPUT_PATH [GT_PATH]" >&2
  exit 2
fi

database_path=$1
image_path=$2
output_path=$3
repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
hmcsfm_bin=${HMCSFM_BIN:-"$repo_dir/build-cuda/glomap/hmcsfm"}

gt_args=()
if [[ $# -eq 4 ]]; then
  if [[ ! -f $4 || ! -r $4 ]]; then
    echo "Ground truth file is not readable: $4" >&2
    exit 2
  fi
  gt_args=(--man_gt_path "$4")
fi

mkdir -p -- "$output_path"
"$hmcsfm_bin" multi_mapper \
  --database_path "$database_path" \
  --image_path "$image_path" \
  --output_path "$output_path" \
  --ba_iteration_num 2 \
  --skip_rotation_averaging 0 \
  --distribute_mode 1 \
  --leaf_max_num_images 512 \
  --min_overlap_ratio 0.5 \
  --cluster_overlap 50 \
  --BundleAdjustment.optimize_rotations 0 \
  --skip_rotation_refinement 0 \
  --skip_track_selection_final 0 \
  --retri_min_angle 2.0 \
  --num_final_ba 1 \
  --Thresholds.min_inlier_num 25 \
  "${gt_args[@]}" \
  2>&1 | tee "$output_path/hmcsfm.log"
