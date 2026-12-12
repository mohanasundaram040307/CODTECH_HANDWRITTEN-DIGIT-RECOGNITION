import tkinter as tk
from PIL import Image, ImageDraw, ImageOps
import numpy as np
import tensorflow as tf

model = tf.keras.models.load_model("model/digit_cnn.keras")

class DigitApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Handwritten Digit Recognition")
        self.size = 280
        self.canvas = tk.Canvas(root, width=self.size, height=self.size, bg="white", cursor="cross")
        self.canvas.pack(padx=10, pady=10)

        self.image = Image.new("L", (self.size, self.size), color=255)
        self.draw = ImageDraw.Draw(self.image)
        self.canvas.bind("<B1-Motion>", self.paint)

        btn_frame = tk.Frame(root)
        btn_frame.pack(pady=(0, 10))
        tk.Button(btn_frame, text="Predict", command=self.predict).pack(side=tk.LEFT, padx=5)
        tk.Button(btn_frame, text="Clear", command=self.clear).pack(side=tk.LEFT, padx=5)

        self.result_var = tk.StringVar(value="Draw a digit (0-9) and click Predict")
        tk.Label(root, textvariable=self.result_var, font=("Segoe UI", 12, "bold")).pack(pady=(0, 10))

    def paint(self, event):
        r = 12
        x1, y1 = event.x - r, event.y - r
        x2, y2 = event.x + r, event.y + r
        self.canvas.create_oval(x1, y1, x2, y2, fill="black", outline="black")
        self.draw.ellipse([x1, y1, x2, y2], fill=0, outline=0)

    def clear(self):
        self.canvas.delete("all")
        self.draw.rectangle([0, 0, self.size, self.size], fill=255)
        self.result_var.set("Draw a digit (0-9) and click Predict")

    def predict(self):
        arr = np.array(ImageOps.invert(self.image), dtype=np.uint8)
        coords = np.argwhere(arr > 30)
        if coords.size > 0:
            y0, x0 = coords.min(axis=0)
            y1, x1 = coords.max(axis=0) + 1
            crop = arr[y0:y1, x0:x1]
        else:
            crop = arr

        h, w = crop.shape
        scale = 20.0 / max(h, w, 1)
        nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        resized = np.array(Image.fromarray(crop).resize((nw, nh), Image.Resampling.BILINEAR))

        canvas_28 = np.zeros((28, 28), dtype=np.uint8)
        top = (28 - nh) // 2
        left = (28 - nw) // 2
        canvas_28[top:top + nh, left:left + nw] = resized

        inp = canvas_28.reshape(1, 28, 28, 1).astype("float32") / 255.0
        probs = model.predict(inp, verbose=0)[0]
        pred = int(np.argmax(probs))
        self.result_var.set(f"Predicted: {pred}  ({probs[pred]:.2%})")

if __name__ == "__main__":
    root = tk.Tk()
    DigitApp(root)
    root.mainloop()