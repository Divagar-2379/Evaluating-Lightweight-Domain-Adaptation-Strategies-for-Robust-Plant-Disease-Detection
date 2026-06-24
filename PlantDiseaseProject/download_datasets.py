#!/usr/bin/env python3
"""
download_datasets.py - Automatically downloads PlantVillage and PlantDoc datasets,
filters the target 8 classes, splits them, and sets up the dataset workspace.
"""

import os
import shutil
import zipfile
import random
from pathlib import Path

# Setup logging/info output
def print_header(title):
    print("=" * 65)
    print(f" {title}")
    print("=" * 65)

# target classes we are aligning
CLASS_MAPPING = {
    "Tomato_Healthy": {
        "pv": ["tomato___healthy"],
        "pd": ["tomato_leaf"]
    },
    "Tomato_Early_Blight": {
        "pv": ["tomato___early_blight"],
        "pd": ["tomato_early_blight_leaf"]
    },
    "Tomato_Late_Blight": {
        "pv": ["tomato___late_blight"],
        "pd": ["tomato_leaf_late_blight"]
    },
    "Tomato_Septoria_Spot": {
        "pv": ["tomato___septoria_leaf_spot"],
        "pd": ["tomato_septoria_leaf_spot"]
    },
    "Potato_Early_Blight": {
        "pv": ["potato___early_blight"],
        "pd": ["potato_leaf_early_blight"]
    },
    "Potato_Late_Blight": {
        "pv": ["potato___late_blight"],
        "pd": ["potato_leaf_late_blight"]
    },
    "Corn_Common_Rust": {
        "pv": ["corn___common_rust", "corn_(maize)___common_rust_"],
        "pd": ["corn_rust_leaf"]
    },
    "Corn_Leaf_Blight": {
        "pv": ["corn___northern_leaf_blight", "corn_(maize)___northern_leaf_blight"],
        "pd": ["corn_leaf_blight"]
    }
}

def authenticate_kaggle():
    print_header("Kaggle Authentication")
    if "KAGGLE_USERNAME" not in os.environ or "KAGGLE_KEY" not in os.environ:
        print("Error: Kaggle environment variables not set.")
        print("Please run:")
        print("  export KAGGLE_USERNAME='your_username'")
        print("  export KAGGLE_KEY='your_api_key'")
        sys.exit(1)
    
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    print("Kaggle API successfully authenticated!")
    return api

def download_and_extract(api, dataset_id, temp_dir):
    print(f"\nDownloading dataset: {dataset_id}...")
    zip_path = temp_dir / f"{dataset_id.split('/')[-1]}.zip"
    
    # Download dataset zip
    api.dataset_download_files(dataset_id, path=str(temp_dir), unzip=False, quiet=False)
    
    # Locate downloaded zip file
    zip_files = list(temp_dir.glob("*.zip"))
    if not zip_files:
        raise FileNotFoundError(f"Could not find downloaded zip for {dataset_id}")
        
    actual_zip = zip_files[0]
    extract_path = temp_dir / dataset_id.split('/')[-1]
    extract_path.mkdir(parents=True, exist_ok=True)
    
    print(f"Extracting {actual_zip.name} to {extract_path.name}...")
    with zipfile.ZipFile(actual_zip, 'r') as zip_ref:
        zip_ref.extractall(extract_path)
        
    # Remove the downloaded zip file to save space
    actual_zip.unlink()
    return extract_path

def find_all_source_folders(parent_path, candidate_names):
    """
    Finds all child folders of parent_path that match one of the candidate names case-insensitively.
    """
    matched = []
    for item in parent_path.rglob("*"):
        if item.is_dir():
            # Check matches
            if item.name.lower() in [c.lower() for c in candidate_names]:
                matched.append(item)
    return matched

def copy_images(src_folder, dest_folder, limit=None):
    dest_folder.mkdir(parents=True, exist_ok=True)
    # Filter for image files
    image_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.JPG', '.JPEG', '.PNG'}
    images = [f for f in src_folder.iterdir() if f.is_file() and f.suffix in image_exts]
    
    # Randomize
    random.shuffle(images)
    
    if limit:
        images = images[:limit]
        
    for img in images:
        shutil.copy(img, dest_folder / img.name)
    return len(images)

def process_plant_village(source_path, target_root_dir):
    print_header("Processing PlantVillage (Source Domain)")
    
    train_dir = target_root_dir / "PlantVillage" / "train"
    val_dir = target_root_dir / "PlantVillage" / "val"
    test_dir = target_root_dir / "PlantVillage" / "test"
    
    summary = {}
    
    for target_class, maps in CLASS_MAPPING.items():
        candidates = maps["pv"]
        src_dirs = find_all_source_folders(source_path, candidates)
        
        if not src_dirs:
            print(f"⚠️ Warning: Could not find Source directory for {target_class} (searched {candidates})")
            continue
            
        # Get list of images from all matched directories
        image_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.JPG', '.JPEG', '.PNG'}
        all_images = []
        for src_dir in src_dirs:
            imgs = [f for f in src_dir.iterdir() if f.is_file() and f.suffix in image_exts]
            all_images.extend(imgs)
        random.shuffle(all_images)
        
        total_images = len(all_images)
        if total_images == 0:
            print(f"⚠️ No images in {src_dir}")
            continue
            
        # Calculate splits (70% Train, 15% Val, 15% Test)
        train_idx = int(0.70 * total_images)
        val_idx = train_idx + int(0.15 * total_images)
        
        train_imgs = all_images[:train_idx]
        val_imgs = all_images[train_idx:val_idx]
        test_imgs = all_images[val_idx:]
        
        # Make target folders
        c_train_dir = train_dir / target_class
        c_val_dir = val_dir / target_class
        c_test_dir = test_dir / target_class
        
        c_train_dir.mkdir(parents=True, exist_ok=True)
        c_val_dir.mkdir(parents=True, exist_ok=True)
        c_test_dir.mkdir(parents=True, exist_ok=True)
        
        # Copy
        for img in train_imgs:
            shutil.copy(img, c_train_dir / img.name)
        for img in val_imgs:
            shutil.copy(img, c_val_dir / img.name)
        for img in test_imgs:
            shutil.copy(img, c_test_dir / img.name)
            
        print(f"Mapped {target_class}: {len(train_imgs)} Train | {len(val_imgs)} Val | {len(test_imgs)} Test (Total: {total_images})")
        summary[target_class] = {"train": len(train_imgs), "val": len(val_imgs), "test": len(test_imgs)}
        
    return summary

def process_plant_doc(source_path, target_root_dir):
    print_header("Processing PlantDoc (Target Domain)")
    
    train_dir = target_root_dir / "PlantDoc" / "train" # adaptation split (20%)
    test_dir = target_root_dir / "PlantDoc" / "test"   # test split (80%)
    
    summary = {}
    
    for target_class, maps in CLASS_MAPPING.items():
        candidates = maps["pd"]
        
        # PlantDoc on Kaggle typically has test/ and train/ folders. 
        # We want to collect images from all available directories inside nirmalsankalana/plantdoc-dataset 
        # matching candidate class names and merge them, then split 20% Train / 80% Test.
        all_imgs = []
        image_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.JPG', '.JPEG', '.PNG'}
        
        # Recursively search all folders in extracted PlantDoc matching candidates
        for item in source_path.rglob("*"):
            if item.is_dir() and item.name.lower() in [c.lower() for c in candidates]:
                images = [f for f in item.iterdir() if f.is_file() and f.suffix in image_exts]
                all_imgs.extend(images)
                
        random.shuffle(all_imgs)
        total_images = len(all_imgs)
        
        if total_images == 0:
            print(f"⚠️ Warning: Could not find Target images for {target_class} (searched {candidates})")
            continue
            
        # 20% Adaptation split (train), 80% Field Evaluation split (test)
        split_idx = int(0.20 * total_images)
        if split_idx == 0 and total_images > 0:
            split_idx = 1 # ensure at least 1 image is in adaptation
            
        train_imgs = all_imgs[:split_idx]
        test_imgs = all_imgs[split_idx:]
        
        # Make directories
        c_train_dir = train_dir / target_class
        c_test_dir = test_dir / target_class
        
        c_train_dir.mkdir(parents=True, exist_ok=True)
        c_test_dir.mkdir(parents=True, exist_ok=True)
        
        # Copy files
        for img in train_imgs:
            shutil.copy(img, c_train_dir / img.name)
        for img in test_imgs:
            shutil.copy(img, c_test_dir / img.name)
            
        print(f"Mapped {target_class}: {len(train_imgs)} Adaptation (Train) | {len(test_imgs)} Test (Total: {total_images})")
        summary[target_class] = {"train": len(train_imgs), "test": len(test_imgs)}
        
    return summary

def main():
    random.seed(42) # For reproducible splits
    
    script_dir = Path(__file__).resolve().parent
    target_datasets_dir = script_dir / "datasets"
    temp_dir = script_dir / "temp_downloads"
    
    # Recreate clean target and temp dirs
    if target_datasets_dir.exists():
        print(f"Clearing existing datasets directory: {target_datasets_dir}")
        shutil.rmtree(target_datasets_dir)
    target_datasets_dir.mkdir(parents=True, exist_ok=True)
    
    if temp_dir.exists():
        shutil.rmtree(temp_dir)
    temp_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        # Authenticate
        api = authenticate_kaggle()
        
        # Download and extract datasets
        pv_extracted = download_and_extract(api, "mohitsingh1804/plantvillage", temp_dir)
        pd_extracted = download_and_extract(api, "nirmalsankalana/plantdoc-dataset", temp_dir)
        
        # Process datasets
        pv_summary = process_plant_village(pv_extracted, target_datasets_dir)
        pd_summary = process_plant_doc(pd_extracted, target_datasets_dir)
        
        # Print final report table
        print_header("FINAL DATASET SUMMARY")
        print(f"{'Class Name':<25} | {'Source (PlantVillage) Train/Val/Test':<40} | {'Target (PlantDoc) Adapt/Test':<30}")
        print("-" * 105)
        for cls in CLASS_MAPPING.keys():
            pv_stats = pv_summary.get(cls, {"train": 0, "val": 0, "test": 0})
            pd_stats = pd_summary.get(cls, {"train": 0, "test": 0})
            pv_str = f"{pv_stats['train']}/{pv_stats['val']}/{pv_stats['test']}"
            pd_str = f"{pd_stats['train']}/{pd_stats['test']}"
            print(f"{cls:<25} | {pv_str:<40} | {pd_str:<30}")
            
    except Exception as e:
        print(f"\n❌ An error occurred during setup: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # Clean up temporary downloads
        if temp_dir.exists():
            print(f"\nCleaning up temporary files in {temp_dir}...")
            shutil.rmtree(temp_dir)
            
    print("\nDataset preparation completed successfully!")

if __name__ == "__main__":
    import sys
    main()
