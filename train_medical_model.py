# train_medical_model.py
import tensorflow as tf
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, Rescaling
from tensorflow.keras.models import Sequential
import os

DATASET_DIR = "dataset"
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32

print("Loading Dataset using modern Keras V3 Pipeline...")

# Explicitly load training data
train_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='categorical'
)

# Explicitly load validation data using the exact same seed
val_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='categorical'
)

# Force print class names to be 100% sure of the index mapping
class_names = train_ds.class_names
print(f" Confirmed Class Mapping Order: {class_names}")
# Indexes will be: 0 = class_names[0] (no), 1 = class_names[1] (yes)

# Build Model with an internal Rescaling Layer to prevent preprocessing bugs
base_model = tf.keras.applications.MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
base_model.trainable = False 

model = Sequential([
    Rescaling(1./255), # Automatically scales pixels to [0,1] inside the model layer itself!
    base_model,
    GlobalAveragePooling2D(),
    Dense(128, activation='relu'),
    Dropout(0.3),
    Dense(2, activation='softmax')
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print(" Training true medical architecture...")
model.fit(train_ds, validation_data=val_ds, epochs=10)

model.save("medical_brain_tumor_model.h5")
print("New robust model compiled and saved successfully!")