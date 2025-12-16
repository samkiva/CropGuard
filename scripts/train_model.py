import os
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV3Small
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

def main():
    # Configuration
    IMG_shape = (224, 224, 3)
    batch_size = 32
    
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    train_dir = os.path.join(BASE_DIR, 'dataset', 'train')
    model_save_path_h5 = os.path.join(BASE_DIR, 'model_artifacts', 'cropguard_model.h5')
    model_save_path_tflite = os.path.join(BASE_DIR, 'model_artifacts', 'cropguard_model.tflite')
    labels_save_path = os.path.join(BASE_DIR, 'model_artifacts', 'labels.txt')
    
    # Check if data exists
    if not os.path.exists(train_dir):
        print(f"Error: Directory {train_dir} not found. Please run fetch_real_data.py first.")
        return

    print("Loading data...")
    # Data Generator
    train_datagen = ImageDataGenerator(rescale=1./255)
    
    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=IMG_shape[:2],
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=True
    )
    
    num_classes = len(train_generator.class_indices)
    print(f"Found {num_classes} classes: {list(train_generator.class_indices.keys())}")

    # Model Definition
    print("Defining MobileNetV3Small model...")
    try:
        base_model = MobileNetV3Small(
            input_shape=IMG_shape,
            include_top=False,
            weights='imagenet'
        )
    except Exception as e:
        print(f"Warning: Failed to download ImageNet weights ({e}). Using random initialization.")
        base_model = MobileNetV3Small(
            input_shape=IMG_shape,
            include_top=False,
            weights=None
        )
    
    # Classification Head
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    predictions = Dense(num_classes, activation='softmax')(x)
    
    model = Model(inputs=base_model.input, outputs=predictions)
    
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    
    # Train
    print("Starting training for 2 epochs...")
    model.fit(train_generator, epochs=2)
    
    # Save Model
    print("Saving Keras model...")
    model.save(model_save_path_h5)
    
    # Convert to TFLite
    print("Converting to TFLite...")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_model = converter.convert()
    
    with open(model_save_path_tflite, 'wb') as f:
        f.write(tflite_model)
    print(f"Saved {model_save_path_tflite}")
    
    # Save Labels
    print("Saving labels.txt...")
    labels = list(train_generator.class_indices.keys())
    with open(labels_save_path, 'w') as f:
        for label in labels:
            f.write(label + '\n')
            
    print("Pipeline completed successfully.")

if __name__ == "__main__":
    main()
