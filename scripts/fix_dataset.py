import os
import shutil

def fix_dataset():
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    train_dir = os.path.join(BASE_DIR, 'dataset', 'train')
    val_dir = os.path.join(BASE_DIR, 'dataset', 'val')
    
    print(f"Checking {train_dir}...")
    
    expected_classes = {
        "Tomato_Early_Blight": "Tomato_Early_Blight",
        "Tomato_Late_Blight": "Tomato_Late_Blight",
        "Tomato_Healthy": "Tomato_Healthy",
        # Map potential bad names to good names
        "tomato early blight leaf": "Tomato_Early_Blight",
        "tomato late blight leaf": "Tomato_Late_Blight",
        "tomato healthy leaf": "Tomato_Healthy"
    }
    
    if os.path.exists(train_dir):
        for item in os.listdir(train_dir):
            src_path = os.path.join(train_dir, item)
            if os.path.isdir(src_path):
                if item in expected_classes:
                    target_name = expected_classes[item]
                    if item != target_name:
                        dst_path = os.path.join(train_dir, target_name)
                        print(f"Renaming {item} -> {target_name}")
                        if os.path.exists(dst_path):
                             # Merge
                             for f in os.listdir(src_path):
                                 shutil.move(os.path.join(src_path, f), os.path.join(dst_path, f))
                             os.rmdir(src_path)
                        else:
                            os.rename(src_path, dst_path)
                else:
                    print(f"Unknown folder: {item}")
    
    # Re-create val
    if os.path.exists(val_dir):
        print("Removing old val dir...")
        shutil.rmtree(val_dir)
    print("Copying train to val...")
    shutil.copytree(train_dir, val_dir)
    print("Fix complete.")

if __name__ == "__main__":
    fix_dataset()
