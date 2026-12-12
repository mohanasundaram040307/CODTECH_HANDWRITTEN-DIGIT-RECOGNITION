import sys
from pathlib import Path
import cv2
import numpy as np
import tensorflow as tf

if len(sys.argv) < 2:
    print("Usage: python predict.py <image_path>")
    sys.exit(1)

img_path = Path(sys.argv[1])
model = tf.keras.models.load_model("model/digit_cnn.keras")

gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
if gray is None:
    raise FileNotFoundError(f"Could not read image: {img_path}")

if np.mean(gray) > 127:
    gray = 255 - gray

_, thresh = cv2.threshold(gray, 30, 255, cv2.THRESH_BINARY)
coords = cv2.findNonZero(thresh)
if coords is not None:
    x, y, w, h = cv2.boundingRect(coords)
    crop = thresh[y : y + h, x : x + w]
else:
    crop = thresh

scale = 20.0 / max(crop.shape)
new_w = max(1, int(round(crop.shape[1] * scale)))
new_h = max(1, int(round(crop.shape[0] * scale)))
resized = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_AREA)

canvas = np.zeros((28, 28), dtype=np.uint8)
top = (28 - new_h) // 2
left = (28 - new_w) // 2
canvas[top : top + new_h, left : left + new_w] = resized

inp = canvas.reshape(1, 28, 28, 1).astype("float32") / 255.0
probs = model.predict(inp, verbose=0)[0]
pred = int(np.argmax(probs))
print(f"Predicted Digit: {pred} (Confidence: {probs[pred]:.2%})")