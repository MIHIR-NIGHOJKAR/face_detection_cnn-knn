import os
import re
import cv2
import numpy as np
from glob import glob

def create_video_from_images(image_folder, output_video_path, name_pattern=None, fps=30):
    """
    Create a video from a sequence of images with names like "Name-Surname_number".
    
    Parameters:
    -----------
    image_folder : str
        Path to the folder containing image files
    output_video_path : str
        Path where the output video will be saved
    name_pattern : str or None
        Base name pattern to search for (e.g., "Deepti-Sharma"). If None, matches any pattern.
    fps : int
        Frames per second for the output video
    """
    # Get all image files
    image_extensions = ['jpg', 'jpeg', 'png', 'bmp', 'tiff']
    image_files = []
    
    for ext in image_extensions:
        if name_pattern:
            # Search for specific name pattern
            image_files.extend(glob(os.path.join(image_folder, f"{name_pattern}_*.{ext}")))
            image_files.extend(glob(os.path.join(image_folder, f"{name_pattern}_*.{ext.upper()}")))
        else:
            # Search for any files with underscore + number pattern
            image_files.extend(glob(os.path.join(image_folder, f"*_*.{ext}")))
            image_files.extend(glob(os.path.join(image_folder, f"*_*.{ext.upper()}")))
    
    if not image_files:
        print(f"No images found in {image_folder}")
        if name_pattern:
            print(f"with the pattern '{name_pattern}_number'")
        return
    
    # Extract number from filenames like "Deepti-Sharma_0", "Deepti-Sharma_1", etc.
    def extract_number(filename):
        match = re.search(r'_(\d+)', os.path.basename(filename))
        if match:
            return int(match.group(1))
        return 0
    
    # Sort the image files by the extracted number
    image_files.sort(key=extract_number)
    
    print(f"Found {len(image_files)} images. Creating video at {fps} fps.")
    
    # Read the first image to get dimensions
    first_image = cv2.imread(image_files[0])
    if first_image is None:
        print(f"Failed to read image: {image_files[0]}")
        return
    
    height, width, layers = first_image.shape
    size = (width, height)
    
    # Create VideoWriter object
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # or 'XVID' for .avi format
    out = cv2.VideoWriter(output_video_path, fourcc, fps, size)
    
    # Add each image to the video
    total_images = len(image_files)
    for i, image_path in enumerate(image_files):
        if i % 10 == 0 or i == total_images - 1:
            print(f"Processing image {i+1}/{total_images}: {os.path.basename(image_path)}")
        
        img = cv2.imread(image_path)
        if img is None:
            print(f"Failed to read image: {image_path}")
            continue
            
        if img.shape[:2] != (height, width):
            print(f"Resizing image {image_path} to match dimensions")
            img = cv2.resize(img, size)
            
        out.write(img)
    
    # Release the video writer
    out.release()
    print(f"Video created successfully at: {output_video_path}")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Create a video from a sequence of images with names like "Name-Surname_number"')
    parser.add_argument('--image_folder', type=str, required=True, help='Path to folder containing images')
    parser.add_argument('--output_video', type=str, required=True, help='Path for the output video file')
    parser.add_argument('--name_pattern', type=str, help='Base name pattern to search for (e.g., "Deepti-Sharma")')
    parser.add_argument('--fps', type=int, default=30, help='Frames per second (default: 30)')
    
    args = parser.parse_args()
    
    create_video_from_images(args.image_folder, args.output_video, args.name_pattern, args.fps)
