# Imports
from config import STUDY_UID, SERIES_UID, MAGNIFICATION, PATCH_ROOT, USE_DICOMWEB, DATA_ROOT, MODEL_NAME
from utils import patch_creator
from server import iterative_active_learning
import os
from pathlib import Path
from data import load_czi_file, extract_patches_from_image, save_patches    
if __name__ == "__main__":
    if os.path.exists(PATCH_ROOT) and len(os.listdir(PATCH_ROOT)) > 0:
        print(f"✓ Patches already exist in {PATCH_ROOT}")
    else:
        print(f"Creating patches in {PATCH_ROOT}")
        if USE_DICOMWEB:
            patch_result = patch_creator(STUDY_UID, SERIES_UID, MAGNIFICATION)
            print(f"✓ Patches created in {patch_result['patch_dir']}")
            print(f"✓ Total patches: {patch_result['patch_count']}")
            print(f"✓ Patches saved to {patch_result['patch_dir']}")
            print(f"✓ Patches saved to {patch_result['patch_dir']}")
        else:
            czi_files = [f for f in os.listdir(DATA_ROOT) if f.endswith(".czi")]
            for czi_file in czi_files:
                czi_file_path = os.path.join(DATA_ROOT, czi_file)

                print(f"Loading CZI file: {czi_file_path}")
                print(f"File exists: {Path(czi_file_path).exists()}")

                if not Path(czi_file_path).exists():
                    print("\n⚠️  CZI file not found!")
                    print("Please update czi_file_path to point to your Surgen CZI file.")
                    print("\nExample paths:")
                    print("  /content/drive/My Drive/surgen_colon/specimen.czi")
                    print("  /content/uploads/my_slide.czi")
                # Load and extract patches from CZI
                if Path(czi_file_path).exists():
                    print("\nLoading CZI image...")
                    czi_image = load_czi_file(czi_file_path)
                    
                    if czi_image is not None:
                        print(f"✓ CZI loaded: {czi_image.shape}")
                        
                        print("\nExtracting patches...")
                        patches = extract_patches_from_image(
                            czi_image,
                            patch_size=224,
                            stride=112,  # 50% overlap
                            max_patches=500
                        )
                        
                        print(f"✓ Extracted {len(patches)} patches")
                        
                        # Save patches
                        patch_dir = os.path.join(PATCH_ROOT, czi_file.replace(".czi", ""))
                        patch_dir = save_patches(patches, patch_dir)
                        print(f"✓ Patches saved to {patch_dir}")
                    else:
                        print("Failed to load CZI file") 

    results = iterative_active_learning(
    patch_dir=patch_dir,
    num_rounds=3,
    patches_per_round=6,
    embedding_model=MODEL_NAME
)
    print(f"✓ Active learning results: {results}") 