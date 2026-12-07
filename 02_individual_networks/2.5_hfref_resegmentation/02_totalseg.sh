#!/bin/bash
# Amendment 2, step 2: TotalSegmentator 2.0.5 (already installed; GPU) on the corrected CTs, same tasks/output form as the
# existing Anzhen segmentations: total (--ml, labels 1-117) and tissue_types (--ml, 1 subcutaneous fat, 2 torso fat, 3 muscle).
set -e
A=/mnt/HDD_1/HDD2_users/hanfei/age/figure5_bmi_hf/amendment2_reseg
for d in $A/ct/AZ*; do az=$(basename $d); mkdir -p $A/seg/$az/organ $A/seg/$az/tissue
  [ -f $A/seg/$az/organ/CT_WB_seg_seg.nii.gz ] || TotalSegmentator -i $d/CT_WB_fixed.nii.gz -o $A/seg/$az/organ/CT_WB_seg_seg.nii.gz --ml -d gpu --nr_thr_resamp 8 --nr_thr_saving 4
  [ -f $A/seg/$az/tissue/CT_WB_tissue_tissue.nii.gz ] || TotalSegmentator -i $d/CT_WB_fixed.nii.gz -o $A/seg/$az/tissue/CT_WB_tissue_tissue.nii.gz --ml -ta tissue_types -d gpu --nr_thr_resamp 8 --nr_thr_saving 4
  echo "$(date +%T) $az done"
done
