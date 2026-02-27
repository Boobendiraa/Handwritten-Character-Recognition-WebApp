import os
import numpy as np
import tensorflow as tf
from flask import Flask, render_template, request
from PIL import Image

app = Flask(__name__)

# Load model once at startup
model = tf.keras.models.load_model("letters_model_fixed.keras")

letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

def predict_image(image_path):
    img = Image.open(image_path).convert("L")
    img = img.resize((28,28))

    img = np.array(img)
    img = img / 255.0
    img = img.reshape(1,28,28,1)

    prediction = model.predict(img)
    predicted_class = np.argmax(prediction)

    return letters[predicted_class]

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    image_path = None

    if request.method == "POST":
        file = request.files["image"]

        if file:
            image_path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
            file.save(image_path)

            prediction = predict_image(image_path)

    return render_template("index.html",
                           prediction=prediction,
                           image_path=image_path)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)