#!/bin/bash
# NICMS reference, step 2 (one subject): TotalSegmentator 2.0.5 (installed; GPU) on CT_WB, same tasks and output form as the
# HFrEF segmentations: total --ml (labels 1-117) and tissue_types --ml (1 subcutaneous fat, 2 torso fat, 3 muscle).
# All: ls nifti | xargs -P 4 -n 1 code/02_totalseg_one.sh
set -e
N=/mnt/HDD_1/HDD2_users/hanfei/age/figure5_bmi_hf/nicms; id=$1; d=$N/nifti/$id
mkdir -p $N/seg/$id/organ $N/seg/$id/tissue
o=$N/seg/$id/organ/CT_WB_seg_seg.nii.gz; t=$N/seg/$id/tissue/CT_WB_tissue_tissue.nii.gz
[ -f $o ] || { TotalSegmentator -i $d/CT_WB.nii.gz -o $N/seg/$id/organ/tmp_seg.nii.gz --ml -d gpu -nr 6 -ns 3 > $N/logs/ts_${id}_organ.log 2>&1 && mv $N/seg/$id/organ/tmp_seg.nii.gz $o; }
[ -f $t ] || { TotalSegmentator -i $d/CT_WB.nii.gz -o $N/seg/$id/tissue/tmp_seg.nii.gz --ml -ta tissue_types -d gpu -nr 6 -ns 3 > $N/logs/ts_${id}_tissue.log 2>&1 && mv $N/seg/$id/tissue/tmp_seg.nii.gz $t; }
echo "$(date +%T) $id done"
