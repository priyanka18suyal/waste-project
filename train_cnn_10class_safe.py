# train_cnn_10class.py - Final Clean Version for 10 Classes

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping
import os

# ================== CONFIG ==================
TRAIN_DIR = r'C:\Users\PRIYANKA\waste-project\dataset\train'
VAL_DIR   = r'C:\Users\PRIYANKA\waste-project\dataset\val'

IMG_SIZE = (150, 150)
BATCH_SIZE = 4
EPOCHS = 20

print("Starting Pure CNN training for 10 waste classes...")

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=30,
    width_shift_range=0.2,
    height_shift_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

val_datagen = ImageDataGenerator(rescale=1./255)

print("Loading training data...")
train_gen = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=True
)

print("Loading validation data...")
val_gen = val_datagen.flow_from_directory(
    VAL_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

NUM_CLASSES = len(train_gen.class_indices)
print(f"Found {NUM_CLASSES} classes: {list(train_gen.class_indices.keys())}")

model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(150, 150, 3)),
    layers.MaxPooling2D((2,2)),
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D((2,2)),
    layers.Conv2D(128, (3,3), activation='relu'),
    layers.MaxPooling2D((2,2)),
    layers.Flatten(),
    layers.Dense(512, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.4),
    layers.Dense(NUM_CLASSES, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])


early_stop = EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True, verbose=1)

print("\nTraining started...")
history = model.fit(
    train_gen,
    epochs=EPOCHS,
    validation_data=val_gen,
    callbacks=[early_stop],
    verbose=1
)

# Save with full path to avoid Windows issues
save_path = os.path.join(os.path.dirname(__file__), 'waste_model_10class_cnn.keras')
model.save(save_path)

print("\n✅ Training Completed Successfully!")
print(f"Model saved at: {save_path}")
print(f"Final Validation Accuracy: {history.history['val_accuracy'][-1]*100:.2f}%")
print("Class mapping:", train_gen.class_indices)