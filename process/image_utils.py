"""functions to correctly pad or crop non uniform sized image (before batching in the dataloader).
"""
import numpy as np
from scipy.ndimage import zoom
import SimpleITK as sitk

def pad_or_crop_image(image, seg=None, target_size=(128, 144, 144)):
    c, z, y, x = image.shape
    z_slice, y_slice, x_slice = [get_crop_slice(target, dim) for target, dim in zip(target_size, (z, y, x))]
    image = image[:, z_slice, y_slice, x_slice]
    if seg is not None:
        seg = seg[:, z_slice, y_slice, x_slice]
    todos = [get_left_right_idx_should_pad(size, dim) for size, dim in zip(target_size, [z, y, x])]
    padlist = [(0, 0)]  # channel dim
    for to_pad in todos:
        if to_pad[0]:
            padlist.append((to_pad[1], to_pad[2]))
        else:
            padlist.append((0, 0))
    image = np.pad(image, padlist)
    if seg is not None:
        seg = np.pad(seg, padlist)
        return image, seg
    return image


def get_left_right_idx_should_pad(target_size, dim):
    if dim >= target_size:
        return [False]
    elif dim < target_size:
        pad_extent = target_size - dim
        # left = random.randint(0, pad_extent)
        left = int(pad_extent / 2)
        right = pad_extent - left
        return True, left, right


def get_crop_slice(target_size, dim):
    if dim > target_size:
        crop_extent = dim - target_size
        # left = random.randint(0, crop_extent)
        left = int(crop_extent / 2)
        right = crop_extent - left
        return slice(left, dim - right)
    elif dim <= target_size:
        return slice(0, dim)


def normalize(image):
    """Basic min max scaler.
    """
    min_ = np.min(image)
    max_ = np.max(image)
    scale = max_ - min_
    image = (image - min_) / scale
    return image


def irm_min_max_preprocess(image, low_perc=1, high_perc=99):
    """Main pre-processing function used for the challenge (seems to work the best).

    Remove outliers voxels first, then min-max scale.

    Warnings
    --------
    This will not do it channel wise!!
    """

    non_zeros = image > 0
    low, high = np.percentile(image[non_zeros], [low_perc, high_perc])
    image = np.clip(image, low, high)
    image = normalize(image)
    return image


def zscore_normalise(img: np.ndarray) -> np.ndarray:
    slices = (img != 0)
    img[slices] = (img[slices] - np.mean(img[slices])) / np.std(img[slices])
    return img


def remove_unwanted_background(image, label, rate=1., threshold=1e-5):
    """Use to crop zero_value pixel from image.
    """
    non_zero_idx = np.nonzero(label > threshold)
    min_idx = [np.min(idx) for idx in non_zero_idx]
    # +1 because slicing is like range: not inclusive!!
    max_idx = [np.max(idx) + 1 for idx in non_zero_idx]
    
    y = max_idx[1] - min_idx[1]
    x = max_idx[2] - min_idx[2]
    length = int(max(y, x) * rate / 2)
    oy = int((max_idx[1] + min_idx[1]) / 2)
    ox = int((max_idx[2] + min_idx[2]) / 2)
    
    min_idx = [min_idx[0], oy - length, ox - length]
    max_idx = [max_idx[0], oy + length, ox + length]
    # min_idx = [0, oy - length, ox - length]
    # max_idx = [32, oy + length, ox + length]

    bbox = tuple(slice(_min, _max) for _min, _max in zip(min_idx, max_idx))
    return image[bbox]

def pad_to_square(image):
    width, height = image.shape[1], image.shape[2]
    max_size = max(width, height)
    pad_width = max_size - width
    pad_height = max_size - height

    pad_left = pad_width // 2
    pad_right = pad_width - pad_left
    pad_top = pad_height // 2
    pad_bottom = pad_height - pad_top

    padded_image = np.pad(image, pad_width=((0, 0), (pad_left, pad_right), (pad_top, pad_bottom)),
                          mode="constant", constant_values=0)
    return padded_image

def resize_image(sitkImage, resample_size):
    
    sitkImage = sitk.GetImageFromArray(sitkImage)
    euler3d = sitk.Euler3DTransform()
    xsize, ysize, zsize = sitkImage.GetSize()
    # print(ysize)
    xspacing, yspacing, zspacing = sitkImage.GetSpacing()
    length, width, depth = resample_size[0], resample_size[1], resample_size[2]
    
    new_spacing_x = xspacing/(length/float(xsize))
    new_spacing_y = yspacing/(width/float(ysize))
    new_spacing_z = zspacing/(depth/float(zsize))
    
    origin = sitkImage.GetOrigin()
    direction = sitkImage.GetDirection()

    newsize = (length, width, depth)
    
    newspace = (new_spacing_x, new_spacing_y, new_spacing_z)
    sitkImage = sitk.Resample(sitkImage,newsize,euler3d,sitk.sitkNearestNeighbor,origin,newspace,direction)
    image = sitk.GetArrayFromImage(sitkImage)
    
    return image

def remove_no_label_slice(image, label):
    """Use to remove slices with no label.
    """
    non_zero_idx = np.nonzero(label)
    min_idx = np.min(non_zero_idx[0])
    max_idx = np.max(non_zero_idx[0])
    
    return image[min_idx:max_idx+1],label[min_idx:max_idx+1]