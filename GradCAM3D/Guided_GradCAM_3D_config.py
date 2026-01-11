MODEL_WEIGHT="/nfs/wzy/CODE/pse/result/good/fuyi/result/crop/resnet34--772/20230623_124634_fold4_resnet34_batch16_lr1e-05_epochs200/best_model.pth"
CLASS_INDEX=1 # Index of the class for which you want to see the Guided-gradcam
INPUT_PATCH_SIZE_SLICE_NUMBER=3 # Input patch slice you want to feed at a time
LAYER_NAME='conv3d_18' # Name of the layer from where you want to get the Guided-GradCAM
NIFTI_PATH="/nfs/wzy/CODE/pse/data/process/Fuyi/image_crop/1-an_gen_liang_.nii"
SAVE_PATH="/nfs/wzy/CODE/pse/result/50/test/ML_Guided_GradCaN.nii"
