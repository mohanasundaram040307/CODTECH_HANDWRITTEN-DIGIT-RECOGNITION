## Intern & Project Details
- Full Name: Mohanasundaram A
- Intern ID: CIS710
- No. of Weeks: 4 Weeks
- Project Name: Handwritten Digit Recognition
- Project Scope: A Convolutional Neural Network (CNN) pipeline built with TensorFlow/Keras, OpenCV, and Tkinter to classify handwritten digits (`0`–`9`) trained on the MNIST dataset.

## Project Structure
handwritten-digit-recognition/
├── train.py          # Trains the CNN, evaluates on MNIST test set, saves model & confusion matrix
├── predict.py        # Loads the saved model and runs inference on an input digit image
├── app.py            # Interactive Tkinter drawing canvas for live digit predictions
├── README.md         # Project documentation
└── model/
    ├── digit_cnn.keras       # Saved Keras CNN model
    └── confusion_matrix.png  # Evaluation confusion matrix plot


## Model Architecture & Pipeline

1. Dataset: MNIST (`60,000` training images and `10,000` test images, `28x28` grayscale).
2. Preprocessing (`train.py`):
* Reshapes images to `(28, 28, 1)` and normalizes pixel values from `0–255` to `0.0–1.0` (`float32`).


3. CNN Architecture:
* `Conv2D(32, (3, 3), activation="relu")` -> `MaxPooling2D((2, 2))`
* `Conv2D(64, (3, 3), activation="relu")` -> `MaxPooling2D((2, 2))`
* `Flatten()` -> `Dropout(0.3)` -> `Dense(64, activation="relu")` -> `Dense(10, activation="softmax")`


4. Training & Inference Preprocessing (`predict.py` & `app.py`):
* Trained for `5` epochs with `Adam` optimizer, `sparse_categorical_crossentropy` loss, `batch_size=64`, and `validation_split=0.1`.
* For custom images and canvas drawings, converts to grayscale, inverts light backgrounds if needed, thresholds and crops the digit bounding box, scales to fit `20x20` while preserving aspect ratio, centers on a `28x28` canvas, and normalizes before prediction.



## Setup & Installation

cd "E:\CODTECH internship\handwritten-digit-recognition"
python -m pip install tensorflow matplotlib scikit-learn opencv-python pillow

## Usage

### 1. Train & Evaluate

python train.py

### 2. Predict on an Image

python predict.py sample_0.png

### 3. Interactive Drawing Pad (`app.py`)

python app.py

* Draw a digit (`0`–`9`) on the canvas using the left mouse button.
* Click **Predict** to display the predicted digit and confidence score.
* Click **Clear** to reset the canvas.

## Evaluation Results

* Test Accuracy: `98.94%` (`0.0331` test loss on 10,000 MNIST test samples)
* Sample Inference (`sample_0.png`, label `7`): Predicted `7` (`99.99%` confidence)

| Digit | Precision | Recall | F1-Score | Support |
| --- | --- | --- | --- | --- |
| 0 | 0.9919 | 0.9959 | 0.9939 | 980 |
| 1 | 0.9947 | 0.9982 | 0.9965 | 1135 |
| 2 | 0.9970 | 0.9787 | 0.9878 | 1032 |
| 3 | 0.9795 | 0.9941 | 0.9867 | 1010 |
| 4 | 0.9879 | 0.9980 | 0.9929 | 982 |
| 5 | 0.9965 | 0.9675 | 0.9818 | 892 |
| 6 | 0.9968 | 0.9885 | 0.9927 | 958 |
| 7 | 0.9762 | 0.9961 | 0.9860 | 1028 |
| 8 | 0.9788 | 0.9949 | 0.9868 | 974 |
| 9 | 0.9960 | 0.9792 | 0.9875 | 1009 |

* Macro Avg: Precision `0.9895`, Recall `0.9891`, F1-Score `0.9893`
* Weighted Avg: Precision `0.9895`, Recall `0.9894`, F1-Score `0.9894`
"# CODTECH_HANDWRITTEN-DIGIT-RECOGNITION" 
