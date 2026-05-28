# Imports
import numpy as np
from pathlib import Path
from typing import List
from PIL import Image
from czifile import CziFile


# ===============================
# CZI EXTRACTION FUNCTIONS
# ===============================

def load_czi_file(czi_path: str) -> np.ndarray:
    """
    Load CZI file and extract image data.
    Returns the image as numpy array.
    """
    try:
        with CziFile(czi_path) as czi:
            # Get the image data
            # CZI files can have multiple channels/scenes
            image_array = czi.asarray()
            
            # Handle different dimensionalities
            # Typical CZI: (C, Z, Y, X) or (Y, X) or (C, Y, X)
            if len(image_array.shape) == 4:
                # (C, Z, Y, X) -> take first channel, first Z
                image = image_array[0, 0, :, :]
            elif len(image_array.shape) == 3:
                # (C, Y, X) -> take first channel or (Y, X, C)
                if image_array.shape[0] == 3:
                    image = np.transpose(image_array, (1, 2, 0))  # RGB
                else:
                    image = image_array[0, :, :]  # Single channel
            else:
                image = image_array
            
            # Convert to uint8 if needed
            if image.dtype != np.uint8:
                # Normalize to 0-255
                image = ((image - image.min()) / (image.max() - image.min() + 1e-8) * 255).astype(np.uint8)
            
            print(f"Loaded CZI: shape={image.shape}, dtype={image.dtype}")
            return image
    except Exception as e:
        print(f"Error loading CZI: {e}")
        return None

def extract_patches_from_image(image: np.ndarray, 
                               patch_size: int = 224,
                               stride: int = None,
                               max_patches: int = 500) -> List[np.ndarray]:
    """
    Extract patches from a large image using sliding window.
    
    Args:
        image: Input image (H, W) or (H, W, 3)
        patch_size: Size of patches to extract
        stride: Stride of sliding window (default: patch_size/2 for 50% overlap)
        max_patches: Maximum number of patches to return
    
    Returns:
        List of patch arrays
    """
    if stride is None:
        stride = patch_size // 2  # 50% overlap
    
    patches = []
    height, width = image.shape[:2]
    
    # Handle grayscale vs color
    if len(image.shape) == 2:
        # Grayscale - convert to RGB
        image = np.stack([image] * 3, axis=-1)
    
    # Extract patches
    y = 0
    while y + patch_size <= height:
        x = 0
        while x + patch_size <= width:
            patch = image[y:y+patch_size, x:x+patch_size]
            
            # Resize if needed
            if patch.shape[:2] != (patch_size, patch_size):
                patch = Image.fromarray(patch)
                patch = np.array(patch.resize((patch_size, patch_size)))
            
            patches.append(patch)
            
            if len(patches) >= max_patches:
                return patches
            
            x += stride
        y += stride
    
    print(f"Extracted {len(patches)} patches")
    return patches

def save_patches(patches: List[np.ndarray], output_dir: str) -> str:
    """
    Save patches to directory as JPG files.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    for i, patch in enumerate(patches):
        # Convert to uint8 if needed
        if patch.dtype != np.uint8:
            patch = ((patch - patch.min()) / (patch.max() - patch.min() + 1e-8) * 255).astype(np.uint8)
        
        img = Image.fromarray(patch)
        img.save(output_path / f"patch_{i}.jpg")
    
    print(f"Saved {len(patches)} patches to {output_dir}")
    return str(output_path)

print("✓ CZI extraction functions defined")