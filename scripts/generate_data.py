import os
import random
from PIL import Image

def create_directory_structure():
    base_dir = "dataset"
    subsets = ["train", "val"]
    classes = ["Tomato_Healthy", "Tomato_Early_Blight", "Tomato_Late_Blight"]
    
    for subset in subsets:
        for class_name in classes:
            dir_path = os.path.join(base_dir, subset, class_name)
            os.makedirs(dir_path, exist_ok=True)
            
    return base_dir, subsets, classes

def generate_noise_image(path):
    # Generate random pixels (224x224x3)
    # Using os.urandom is an efficient way to get random bytes
    width, height = 224, 224
    random_bytes = os.urandom(width * height * 3)
    img = Image.frombytes('RGB', (width, height), random_bytes)
    img.save(path)

def main():
    base_dir, subsets, classes = create_directory_structure()
    
    counts = {
        "train": 50,
        "val": 10
    }
    
    print("Generating synthetic dataset...")
    
    for subset in subsets:
        count = counts[subset]
        for class_name in classes:
            dir_path = os.path.join(base_dir, subset, class_name)
            print(f"Generating {count} images for {subset}/{class_name}...")
            for i in range(count):
                img_path = os.path.join(dir_path, f"img_{i}.jpg")
                generate_noise_image(img_path)
                
    print("Synthetic Dataset Created Successfully.")

if __name__ == "__main__":
    main()
