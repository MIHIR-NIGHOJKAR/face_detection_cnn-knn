import cv2
import numpy as np
from skimage.feature import hog
from skimage.color import rgb2gray

# Adjusted parameters for quicker processing
img_height, img_width = 128, 128  # Reduced image size

def extract_hog_features(img_path):
    """
    Extracts optimized Histogram of Oriented Gradients (HOG) features from an image and adds Gaussian noise.
    """
    img = cv2.imread(img_path)
    if img is not None:
        img = cv2.resize(img, (img_width, img_height))
        img_gray = rgb2gray(img)
        hog_features, _ = hog(
            img_gray,
            pixels_per_cell=(8, 8),      # Smaller cell size
            cells_per_block=(2, 2),      # Smaller block size
            orientations=8,              # Fewer orientations
            visualize=True
        )
        noise = np.random.normal(0, 0.05, hog_features.shape)  # Lower noise level
        return hog_features + noise
    return None
