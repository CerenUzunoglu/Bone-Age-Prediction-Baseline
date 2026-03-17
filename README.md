# Bone Age Prediction Baseline (RSNA Dataset)

This project explores bone age prediction from hand X-ray images as a regression problem using the RSNA Bone Age dataset.

## Objective
To estimate bone age (in months) from hand radiographs using deep learning.

---

## What Was Done

- Loaded and cleaned RSNA Bone Age dataset
- Matched image files with metadata (CSV)
- Normalized bone age values (0–240 months → 0–1)
- Built preprocessing pipeline using OpenCV
- Used MobileNetV2 (pretrained on ImageNet) as backbone
- Added gender input as an additional feature
- Trained model using MAE loss
- Visualized predictions and performance

---

## Model Architecture

- MobileNetV2 (feature extractor)
- GlobalAveragePooling
- Gender input concatenation
- Fully connected layers
- Regression output (bone age)

---

## Results

The model shows partial learning. Some predictions are close to ground truth, but large deviations still exist.

---

## Limitations

- No hand segmentation (background noise present)
- Imbalanced age distribution
- Limited dataset subset used for faster training
- No extensive hyperparameter tuning

---

## Dataset

Due to size limitations, dataset is not included.

https://www.kaggle.com/datasets/kmader/rsna-bone-age

---

## Tech Stack

- Python
- TensorFlow / Keras
- OpenCV
- NumPy / Pandas
- Matplotlib

---

## Author

Ceren Uzunoğlu