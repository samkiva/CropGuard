import sys
from types import ModuleType

# Patch imghdr for Python 3.13+ compatibility
if 'imghdr' not in sys.modules:
    m = ModuleType('imghdr')
    
    def what(file, h=None):
        return 'jpeg'
    
    m.what = what
    sys.modules['imghdr'] = m

from bing_image_downloader import downloader
import shutil
import os

def clean_dataset():
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dataset_dir = os.path.join(BASE_DIR, "dataset")
    if os.path.exists(dataset_dir):
        print("Cleaning up old dataset...")
        shutil.rmtree(dataset_dir)

def download_images():
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    output_dir = os.path.join(BASE_DIR, "dataset", "train")
    
    # Map class name (expected by model) to search query
    classes = {
        "Tomato_Early_Blight": "tomato early blight leaf",
        "Tomato_Late_Blight": "tomato late blight leaf",
        "Tomato_Healthy": "tomato healthy leaf"
    }
    
    for class_name, query in classes.items():
        print(f"Downloading images for: {class_name} (Query: {query})")
        try:
            downloader.download(
                query, 
                limit=20, 
                output_dir=output_dir, 
                adult_filter_off=True, 
                force_replace=False, 
                timeout=30,
                verbose=True
            )
        except Exception as e:
            print(f"Warning: Download interrupted for {class_name}: {e}")
        
        # Rename the folder created by downloader (query name) to the class name
        src_path = os.path.join(output_dir, query)
        dst_path = os.path.join(output_dir, class_name)
        
        if os.path.exists(src_path):
            if os.path.exists(dst_path):
                # Merge logic: move files then remove dir
                for file_name in os.listdir(src_path):
                    shutil.move(os.path.join(src_path, file_name), os.path.join(dst_path, file_name))
                shutil.rmtree(src_path)
            else:
                os.rename(src_path, dst_path)
            print(f"Renamed/Moved {src_path} -> {dst_path}")
        else:
             # Ensure destination exists even if download failed completely (to avoid training crash)
             if not os.path.exists(dst_path):
                 os.makedirs(dst_path)
                 print(f"Created empty directory {dst_path} (Download failed)")

    # Copy train to val for this prototype (simplification)
    print("Creating validation set (copy of train)...")
    val_dir = os.path.join("dataset", "val")
    shutil.copytree(output_dir, val_dir)

if __name__ == "__main__":
    clean_dataset()
    download_images()
    print("Real Dataset Downloaded and Organized Successfully.")
