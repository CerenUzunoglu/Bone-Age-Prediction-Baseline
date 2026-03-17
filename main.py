"""
problem tanımı: kemik yaşı tahmini, regresyon problemi

veri seti: https://www.kaggle.com/datasets/kmader/rsna-bone-age
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cv2
import tensorflow as tf

from tensorflow.keras.layers import Input, Concatenate, GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.metrics import MeanAbsoluteError
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.models import Model

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error


df = pd.read_csv("boneage-training-dataset.csv")

image_folder = r"boneage-training-dataset\boneage-training-dataset"
available_files = set(os.listdir(image_folder))
available_ids = set(f.replace(".png", "") for f in available_files if f.endswith(".png"))

df = df[df["id"].astype(str).isin(available_ids)].reset_index(drop=True)


df["boneage"] = df["boneage"] / 240.0
df["path"] = df["id"].apply(lambda x: os.path.join(image_folder, f"{x}.png"))


df = df.sample(3000, random_state=42).reset_index(drop=True)

print(df.head())


plt.hist(df["boneage"] * 240, bins=50)
plt.xlabel("Kemik Yasi (Ay)")
plt.ylabel("Frekans")
plt.title("Kemik Yasi Dagilimi")
plt.tight_layout()
plt.show()


def load_images(df, img_size=128):
    images = []
    display_images = []
    valid_indices = []

    for i, path in enumerate(df["path"]):
        if i % 200 == 0:
            print(f"{i} goruntu yuklendi...")

        img = cv2.imread(path)
        if img is None:
            print("Uyari:", path)
            continue

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (img_size, img_size))

        display_images.append(img.copy())

        img = img.astype(np.float32)
        img = preprocess_input(img)

        images.append(img)
        valid_indices.append(i)

    new_df = df.iloc[valid_indices].reset_index(drop=True)

    return (
        np.array(images, dtype=np.float32),
        np.array(display_images, dtype=np.uint8),
        new_df["boneage"].values.astype(np.float32),
        new_df["male"].values.astype(np.float32)
    )


X, X_display, y, gender = load_images(df)

print("X shape:", X.shape)
print("X_display shape:", X_display.shape)
print("y shape:", y.shape)
print("gender shape:", gender.shape)

X_train, X_val, Xd_train, Xd_val, y_train, y_val, g_train, g_val = train_test_split(
    X, X_display, y, gender, test_size=0.15, random_state=42
)

base_model = MobileNetV2(
    input_shape=(128, 128, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False
base_model.trainable = True
for layer in base_model.layers[:-30]:
    layer.trainable = False


image_input = Input(shape=(128, 128, 3))
x = base_model(image_input)
x = GlobalAveragePooling2D()(x)


gender_input = Input(shape=(1,))


combined = Concatenate()([x, gender_input])


z = Dense(128, activation="relu")(combined)
z = Dropout(0.3)(z)
output = Dense(1, activation="linear")(z)

model = Model(inputs=[image_input, gender_input], outputs=output)


model.compile(
    optimizer=Adam(learning_rate=3e-4),
    loss="mae",
    metrics=[MeanAbsoluteError()]
)

model.summary()


callbacks = [
    EarlyStopping(patience=8, restore_best_weights=True, monitor="val_loss"),
    ModelCheckpoint("bone_age_model.keras", save_best_only=True, monitor="val_loss"),
    ReduceLROnPlateau(patience=4, factor=0.5, monitor="val_loss")
]


history = model.fit(
    [X_train, g_train],
    y_train,
    validation_data=([X_val, g_val], y_val),
    epochs=10,
    callbacks=callbacks,
    batch_size=32,
    verbose=1
)


plt.plot(history.history["loss"], label="training mae")
plt.plot(history.history["val_loss"], label="validation mae")
plt.xlabel("epochs")
plt.ylabel("MAE")
plt.title("training performance")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


preds = model.predict([X_val, g_val]) * 240
actuals = y_val * 240


plt.figure(figsize=(14, 6))
for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(Xd_val[i])
    plt.title(f"Tahmin: {preds[i][0]:.0f}\nGercek: {actuals[i]:.0f}")
    plt.axis("off")

plt.suptitle("Kemik Yasi Tahminleri")
plt.tight_layout()
plt.show()


mae_months = mean_absolute_error(actuals, preds.flatten())
print("MAE (months):", mae_months)