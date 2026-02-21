"""
Training script for AI vs Real Face Detection CNN Model
"""
import os
import json
import warnings
warnings.filterwarnings("ignore", category=FutureWarning, message=".*np\\.object.*")
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, Callback
import matplotlib.pyplot as plt
from models.cnn_model import create_improved_cnn_model

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# Configuration
DATASET_DIR = 'dataset'
REAL_FACES_DIR = os.path.join(DATASET_DIR, 'real_faces')
AI_FACES_DIR = os.path.join(DATASET_DIR, 'ai_faces')
MODEL_SAVE_PATH = 'models/ai_face_detector.keras'
CHECKPOINT_PATH = 'models/checkpoint.keras'  # For resuming training
CHECKPOINT_META_PATH = 'models/checkpoint_meta.json'  # Epoch number for resume
IMG_SIZE = (128, 128)  # Reduced from 224 to save memory
BATCH_SIZE = 16  # Reduced from 32 to prevent OOM
EPOCHS = 5  # Reduced from 10 to shorten training
VALIDATION_SPLIT = 0.2


def prepare_data():
    """Prepare and validate dataset directories"""
    if not os.path.exists(REAL_FACES_DIR):
        raise FileNotFoundError(f"Real faces directory not found: {REAL_FACES_DIR}")
    if not os.path.exists(AI_FACES_DIR):
        raise FileNotFoundError(f"AI faces directory not found: {AI_FACES_DIR}")
    
    # Count images
    real_count = len([f for f in os.listdir(REAL_FACES_DIR) 
                      if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    ai_count = len([f for f in os.listdir(AI_FACES_DIR) 
                    if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    
    print(f"Found {real_count} real face images")
    print(f"Found {ai_count} AI face images")
    
    if real_count == 0 or ai_count == 0:
        raise ValueError("Dataset directories are empty. Please add images to both directories.")
    
    return real_count, ai_count


def create_data_generators():
    """Create data generators with augmentation for training and validation"""
    
    # Data augmentation for training
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=VALIDATION_SPLIT,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest'
    )
    
    # Only rescaling for validation (no augmentation)
    val_datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=VALIDATION_SPLIT
    )
    
    # Training generator with error handling
    train_generator = train_datagen.flow_from_directory(
        DATASET_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='training',
        shuffle=True,
        interpolation='bilinear'  # Better handling of image resizing
    )
    
    # Validation generator with error handling
    val_generator = val_datagen.flow_from_directory(
        DATASET_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='validation',
        shuffle=False,
        interpolation='bilinear'
    )
    
    print(f"\nClass indices: {train_generator.class_indices}")
    print(f"Training samples: {train_generator.samples}")
    print(f"Validation samples: {val_generator.samples}")
    
    return train_generator, val_generator


class SaveEpochMeta(Callback):
    """Save last completed epoch to JSON so training can resume from correct epoch."""
    def on_epoch_end(self, epoch, logs=None):
        os.makedirs(os.path.dirname(CHECKPOINT_META_PATH), exist_ok=True)
        with open(CHECKPOINT_META_PATH, 'w') as f:
            json.dump({'last_epoch': epoch}, f)


def train_model():
    """Main training function"""
    print("=" * 60)
    print("AI vs Real Face Detection - CNN Training")
    print("=" * 60)
    
    # Prepare data
    real_count, ai_count = prepare_data()
    
    # Create data generators
    train_generator, val_generator = create_data_generators()
    
    # Check if we should resume from checkpoint
    initial_epoch = 0
    if os.path.exists(CHECKPOINT_PATH):
        print(f"\n[OK] Found checkpoint at {CHECKPOINT_PATH}")
        print("Resuming training from checkpoint...")
        model = keras.models.load_model(CHECKPOINT_PATH)
        if os.path.exists(CHECKPOINT_META_PATH):
            with open(CHECKPOINT_META_PATH, 'r') as f:
                meta = json.load(f)
            initial_epoch = meta.get('last_epoch', 0) + 1  # Next epoch
            print(f"Resuming from epoch {initial_epoch}")
        else:
            print("No epoch metadata found; starting from epoch 0 (history will be partial).")
    else:
        # Create new model
        print("\nCreating CNN model...")
        model = create_improved_cnn_model(input_shape=(*IMG_SIZE, 3), num_classes=2)
    
    model.summary()
    
    # Callbacks
    callbacks = [
        SaveEpochMeta(),
        # Save checkpoint after each epoch (for resuming)
        ModelCheckpoint(
            CHECKPOINT_PATH,
            monitor='val_accuracy',
            save_best_only=False,  # Save every epoch for resuming
            save_freq='epoch',
            verbose=0  # Less verbose for checkpoint saves
        ),
        # Save best model separately
        ModelCheckpoint(
            MODEL_SAVE_PATH,
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        ),
        EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        )
    ]
    
    # Train the model
    print("\nStarting training...")
    # Limit memory growth to prevent OOM
    import tensorflow as tf
    gpus = tf.config.experimental.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as e:
            print(e)
    
    # Wrap fit in try-except to handle corrupted images gracefully
    try:
        history = model.fit(
            train_generator,
            epochs=EPOCHS,
            initial_epoch=initial_epoch,
            validation_data=val_generator,
            callbacks=callbacks,
            verbose=1
        )
    except Exception as e:
        print(f"\n[!] Training error encountered: {e}")
        print("\nThis is likely due to corrupted image files in the dataset.")
        print("Please run 'python clean_dataset.py' to identify and remove corrupted images.")
        print("Then restart training.")
        raise
    
    # Save final model
    model.save(MODEL_SAVE_PATH)
    print(f"\nModel saved to {MODEL_SAVE_PATH}")
    
    # Plot training history
    plot_training_history(history)
    
    # Evaluate model
    print("\nEvaluating model on validation set...")
    results = model.evaluate(val_generator, verbose=1, return_dict=True)
    print(f"\nValidation Results:")
    for name, value in results.items():
        print(f"  {name}: {value:.4f}")
    
    return model, history


def plot_training_history(history):
    """Plot training history. Handles both 'accuracy' and 'acc' key names (Keras 2 vs 3)."""
    try:
        h = history.history
        acc_key = 'accuracy' if 'accuracy' in h else 'acc'
        val_acc_key = 'val_accuracy' if 'val_accuracy' in h else 'val_acc'
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # Accuracy
        axes[0, 0].plot(h[acc_key], label='Training Accuracy')
        axes[0, 0].plot(h[val_acc_key], label='Validation Accuracy')
        axes[0, 0].set_title('Model Accuracy')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Loss
        axes[0, 1].plot(h['loss'], label='Training Loss')
        axes[0, 1].plot(h['val_loss'], label='Validation Loss')
        axes[0, 1].set_title('Model Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Precision
        if 'precision' in h and 'val_precision' in h:
            axes[1, 0].plot(h['precision'], label='Training Precision')
            axes[1, 0].plot(h['val_precision'], label='Validation Precision')
            axes[1, 0].set_title('Model Precision')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Precision')
            axes[1, 0].legend()
            axes[1, 0].grid(True)
        
        # Recall
        if 'recall' in h and 'val_recall' in h:
            axes[1, 1].plot(h['recall'], label='Training Recall')
            axes[1, 1].plot(h['val_recall'], label='Validation Recall')
            axes[1, 1].set_title('Model Recall')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Recall')
            axes[1, 1].legend()
            axes[1, 1].grid(True)
        
        plt.tight_layout()
        plt.savefig('models/training_history.png')
        print("\nTraining history plot saved to models/training_history.png")
        plt.close()
    except Exception as e:
        print(f"Could not plot training history: {e}")


if __name__ == "__main__":
    try:
        model, history = train_model()
        print("\n" + "=" * 60)
        print("Training completed successfully!")
        print("=" * 60)
    except Exception as e:
        print(f"\nError during training: {e}")
        import traceback
        traceback.print_exc()

