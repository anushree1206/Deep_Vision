# DeepVision: Age & Gender Prediction

DeepVision is a deep learning project that predicts **age** and **gender** from facial images using a Convolutional Neural Network (CNN). The project includes scripts for training the model, predicting from an image, and running real-time webcam inference.

---

## 📂 Project Structure

```
DeepVision/
│
├── train_cnn.py          # Train the CNN model
├── predict_image.py      # Predict age & gender for a single image
├── realtime_webcam.py    # Real-time webcam prediction
├── dataset/              # Folder containing images organized in subfolders
├── saved_models/         # Stores trained model files
└── README.md             # Project documentation
```

---

## 📌 Requirements

Install all required dependencies:

```bash
pip install tensorflow opencv-python numpy scikit-learn tqdm
```

---

## 🗂 Dataset Format

Your dataset folder must be structured like this:

```
dataset/
    ├── 25_male_01.jpg
    ├── 30_female_22.jpg
    ├── 18_male_15.jpg
    └── ...
```

**File name format:**

```
<age>_<gender>_<anything>.jpg
```

* `age` → number (e.g., 25)
* `gender` → `male` or `female`

---

## 🧠 Training the Model

Run:

```bash
python train_cnn.py
```

This script:

* Loads dataset
* Extracts labels from filenames
* Normalizes images
* Splits into train/test
* Trains a CNN
* Saves the model to `saved_models/`

If you see:

```
Dataset loaded: (0,)
```

It means images were not found → Fix dataset path.

---

## 🔍 Predict on a Single Image

Run:

```bash
python predict_image.py
```

You must update this inside the script:

```python
image_path = "path/to/your/image.jpg"
```

This outputs:

* Predicted Gender
* Predicted Age

---

## 🎥 Real-Time Webcam Prediction

Run:

```bash
python realtime_webcam.py
```

This opens your webcam and displays live predictions.
Press **Q** to exit.

---

## ⚠️ Common Issues

### 1. Dataset loaded: (0,)

Means: **No images found**
Fix: Set correct folder path in `train_cnn.py`:

```python
DATA_DIR = r"C:/Users/anu74/OneDrive/Desktop/AgenGend/DeepVision/dataset"
```

### 2. cudart64_110.dll not found

This is normal if you don’t have a GPU. Ignore it.

### 3. Model not found

Make sure `train_cnn.py` completed successfully and created the model inside `saved_models/`.

---

## ✔️ Final Notes

* Ensure your dataset contains enough images.
* Larger dataset → Better accuracy.
* You can modify model layers to improve performance.

---

## ⭐ Author

Project created and managed by **Anu**.

Feel free to extend the project or add improvements!