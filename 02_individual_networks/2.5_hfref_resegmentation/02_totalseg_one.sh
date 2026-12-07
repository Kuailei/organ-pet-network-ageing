#!/bin/bash
# Amendment 2, step 2 (one subject): TotalSegmentator 2.0.5 (installed; GPU) on the corrected CT, same task/output form as the
# existing Anzhen segmentations: total --ml (labels 1-117) and tissue_types --ml (1 subcutaneous fat, 2 torso fat, 3 muscle).
# All 11: ls ct | xargs -P 3 -n 1 code/02_totalseg_one.sh   (AZ025 was run with the identical command line by 02_totalseg.sh)
set -e
A=/mnt/HDD_1/HDD2_users/hanfei/age/figure5_bmi_hf/amendment2_reseg; az=$1; d=$A/ct/$az
mkdir -p $A/seg/$az/organ $A/seg/$az/tissue
o=$A/seg/$az/organ/CT_WB_seg_seg.nii.gz; t=$A/seg/$az/tissue/CT_WB_tissue_tissue.nii.gz
[ -f $o ] || { TotalSegmentator -i $d/CT_WB_fixed.nii.gz -o $A/seg/$az/organ/tmp_seg.nii.gz --ml -d gpu -nr 8 -ns 4 > $A/logs/ts_${az}_organ.log 2>&1 && mv $A/seg/$az/organ/tmp_seg.nii.gz $o; }
[ -f $t ] || { TotalSegmentator -i $d/CT_WB_fixed.nii.gz -o $A/seg/$az/tissue/tmp_seg.nii.gz --ml -ta tissue_types -d gpu -nr 8 -ns 4 > $A/logs/ts_${az}_tissue.log 2>&1 && mv $A/seg/$az/tissue/tmp_seg.nii.gz $t; }
echo "$(date +%T) $az done"
