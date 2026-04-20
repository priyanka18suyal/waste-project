import os
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from PIL import ImageFile

# --- STEP 1: CRITICAL FIX ---
# This stops the OSError: image file is truncated crash
ImageFile.LOAD_TRUNCATED_IMAGES = True

# --- STEP 2: CONFIGURATION ---
TRAIN_DIR = r'C:\Users\PRIYANKA\waste-project\dataset\Dataset\train'
VAL_DIR = r'C:\Users\PRIYANKA\waste-project\dataset\Dataset\val'
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 35

# --- STEP 3: DATA PREPARATION ---
# Training generator with Augmentation (helps model learn better)
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

# Validation generator (only rescaling)
val_datagen = ImageDataGenerator(rescale=1./255)

print("Loading dataset...")
train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

val_generator = val_datagen.flow_from_directory(
    VAL_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

# --- STEP 4: MODEL ARCHITECTURE ---
model = models.Sequential([
    # First Convolutional Block
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 3)),
    layers.MaxPooling2D((2, 2)),

    # Second Convolutional Block
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),

    # Third Convolutional Block
    layers.Conv2D(128, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),

    # Classification Head
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5), # Helps prevent overfitting
    layers.Dense(train_generator.num_classes, activation='softmax')
])

# --- STEP 5: COMPILATION ---
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# --- STEP 6: TRAINING ---
# We use a Callback to save the best version of the model automatically
checkpoint = tf.keras.callbacks.ModelCheckpoint(
    'ecocycle_pure_cnn_final.keras',
    save_best_only=True,
    monitor='val_loss',
    mode='min',
    verbose=1
)

print(f"\nStarting training for {EPOCHS} epochs...")
try:
    history = model.fit(
        train_generator,
        validation_data=val_generator,
        epochs=EPOCHS,
        callbacks=[checkpoint],
        verbose=1
    )
    print("\nTraining Complete!")
    model.save('ecocycle_final_backup.h5') # Save a backup in .h5 format
except Exception as e:
    print(f"\nAn error occurred during training: {e}")