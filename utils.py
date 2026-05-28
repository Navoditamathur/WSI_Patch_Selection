# Imports
import numpy as np
from pathlib import Path
from typing import List
from PIL import Image
import json
import random
import tensorflow as tf
from huggingface_hub import snapshot_download
from ez_wsi_dicomweb import credential_factory
from ez_wsi_dicomweb import dicom_web_interface
from ez_wsi_dicomweb import dicom_slide
from ez_wsi_dicomweb import patch_generator
from ez_wsi_dicomweb.ml_toolkit import dicom_path
from ez_wsi_dicomweb import pixel_spacing

from config import BASE_DICOMWEB, PATCH_SIZE, MAX_PATCHES, PATCH_ROOT
# ===============================
# HELPER FUNCTIONS
# ===============================

def get_slide(study_uid: str, series_uid: str):
    series_url = f"{BASE_DICOMWEB}/studies/{study_uid}/series/{series_uid}"
    dwi = dicom_web_interface.DicomWebInterface(
        credential_factory.DefaultCredentialFactory()
    )
    slide = dicom_slide.DicomSlide(dwi, dicom_path.FromString(series_url))
    slide.init_slide_frame_cache()
    return slide

def generate_patches(slide, magnification: str):
    level = slide.get_level_by_pixel_spacing(
        pixel_spacing.PixelSpacing.FromMagnificationString(magnification)
    )

    if level is None:
        raise ValueError(f"No level found for magnification {magnification}")

    generator = patch_generator.DicomPatchGenerator(
        slide,
        level,
        patch_size=PATCH_SIZE,
        stride_size=PATCH_SIZE,
    )

    patches = [p for p in generator]
    patches = random.sample(patches, k=min(MAX_PATCHES, len(patches)))

    return patches

def patch_creator(study_uid: str, series_uid: str, magnification: str) -> dict:

    slide = get_slide(study_uid, series_uid)
    patches = generate_patches(slide, magnification)

    output_dir = Path(PATCH_ROOT) / magnification /f"{study_uid}_{series_uid}"
    output_dir.mkdir(parents=True, exist_ok=True)

    for i, p in enumerate(patches):
        img = Image.fromarray(p.image_bytes())
        img.save(output_dir / f"patch_{i}.jpg")

    return {
        "patch_dir": str(output_dir),
        "patch_count": len(patches)
    }

# ===============================
# CZI EXTRACTION FUNCTIONS
# ===============================

def load_czi_file(czi_path: str) -> np.ndarray:
    """
    Load CZI file and extract image data.
    Returns the image as numpy array.
    """
    try:
        from czifile import CziFile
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

def get_embedings_path(patch_dir: str, model_name="google/path-foundation"):
    """Get path for storing embeddings"""
    model_safe_name = model_name.replace("/", "_")
    model_dir = Path(patch_dir) / model_safe_name
    model_dir.mkdir(parents=True, exist_ok=True)
    return model_dir

def create_embeddings(patch_dir: str, model_name="google/path-foundation"):
    """Create embeddings for all patches using PathFoundation"""
    patch_dir = Path(patch_dir)
    embeddings_path = get_embedings_path(patch_dir, model_name)
    
    # Check if already computed
    if (embeddings_path / "embeddings.npy").exists():
        print("Embeddings already cached. Loading...")
        return {
            "embedding_file": str(embeddings_path / "embeddings.npy"),
            "filenames_file": str(embeddings_path / "filenames.json")
        }
    
    print(f"Creating embeddings for patches in {patch_dir}...")
    image_files = sorted(patch_dir.glob("*.jpg")) + sorted(patch_dir.glob("*.png"))
    
    if len(image_files) == 0:
        print(f"ERROR: No image files found in {patch_dir}")
        return None
    
    print(f"Found {len(image_files)} patches")
    
    # Download PathFoundation model
    print("Loading PathFoundation model...")
    model_path = snapshot_download(model_name)
    
    # Create TensorFlow model
    infer = tf.keras.layers.TFSMLayer(model_path, call_endpoint="serving_default")
    
    embeddings = []
    filenames = []
    
    print("Computing embeddings...")
    for i, img_path in enumerate(image_files):
        if i % 10 == 0:
            print(f"  Processing patch {i+1}/{len(image_files)}")
        
        try:
            img = Image.open(img_path).convert("RGB")
            img = img.resize((224, 224))
            tensor = tf.cast(tf.expand_dims(np.array(img), 0), tf.float32) / 255.0
            output = infer(tensor)
            embeddings.append(output["output_0"].numpy().flatten())
            filenames.append(img_path.name)
        except Exception as e:
            print(f"  Warning: Could not process {img_path.name}: {e}")
            continue
    
    if len(embeddings) == 0:
        print("ERROR: No embeddings created")
        return None
    
    embeddings = np.array(embeddings)
    
    # Save
    np.save(embeddings_path / "embeddings.npy", embeddings)
    with open(embeddings_path / "filenames.json", "w") as f:
        json.dump(filenames, f)
    
    print(f"✓ Saved {len(embeddings)} embeddings")
    
    return {
        "embedding_file": str(embeddings_path / "embeddings.npy"),
        "filenames_file": str(embeddings_path / "filenames.json")
    }
