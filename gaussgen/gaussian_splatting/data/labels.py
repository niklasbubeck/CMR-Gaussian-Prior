"""
Segmentation label convention of `superresolution_segmentation.nii`.

Verified against volumes and intensities: cavities are bright, myocardium is
dark and forms a shell around the LV cavity.
"""

BG, LV, MYO, RV = 0, 1, 2, 3
LABEL_NAMES = {BG: 'background', LV: 'lv_cavity', MYO: 'myocardium', RV: 'rv_cavity'}
