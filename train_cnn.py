import os
import cv2
import numpy as np
from tqdm import tqdm
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split
import glob

image_files = glob.glob(os.path.join(DATA_DIR, "**", "*.jpg"), recursive=True)
IMG_SIZE = 128

images = []
ages = []
genders = []

print("Loading images...")

for file in tqdm(image_files):
    if not file.endswith(".jpg"):
        continue

    try:
        parts = file.split("_")
        age = int(parts[0])
        gender = int(parts[1])   # 0 male, 1 female
    except:
        continue

    img_path = os.path.join(DATA_DIR, file)
    img = cv2.imread(img_path)
    if img is None:
        continue

    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0

    images.append(img)
    ages.append(age)
    genders.append(gender)

X = np.array(images)
y_age = np.array(ages)
y_gender = np.array(genders)

print("Dataset loaded:", X.shape)

X_train, X_test, y_age_train, y_age_test, y_gender_train, y_gender_test = train_test_split(
    X, y_age, y_gender, test_size=0.2, random_state=42
)

def build_cnn():
    model_in = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))

    x = layers.Conv2D(32, 3, activation='relu', padding='same')(model_in)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(64, 3, activation='relu', padding='same')(x)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(128, 3, activation='relu', padding='same')(x)
    x = layers.MaxPooling2D()(x)

    x = layers.Flatten()(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.3)(x)

    gender_out = layers.Dense(1, activation="sigmoid", name="gender_output")(x)
    age_out = layers.Dense(1, activation="linear", name="age_output")(x)

    model = models.Model(inputs=model_in, outputs=[gender_out, age_out])
    return model

model = build_cnn()

model.compile(
    optimizer="adam",
    loss={
        "gender_output": "binary_crossentropy",
        "age_output": "mean_squared_error"
    },
    metrics={
        "gender_output": ["accuracy"],
        "age_output": ["mae"]
    }
)

print(model.summary())

history = model.fit(
    X_train,
    {"gender_output": y_gender_train, "age_output": y_age_train},
    validation_split=0.2,
    epochs=20,
    batch_size=32
)

model.save("model/cnn_age_gender_utkface.h5")
print("Model saved successfully!")