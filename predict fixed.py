import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

model = tf.keras.models.load_model("letters_model_fixed.keras")

letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

def predict_image(image_path):
    img = Image.open(image_path).convert("L")
    img = img.resize((28,28))

    img = np.array(img)

    # Normalize
    img = img / 255.0

    plt.imshow(img, cmap='gray')
    plt.title("Model Input")
    plt.axis("off")
    plt.show()

    img = img.reshape(1,28,28,1)

    prediction = model.predict(img)
    predicted_class = np.argmax(prediction)

    return letters[predicted_class]

if __name__ == "__main__":
    result = predict_image("test.png")
    print("Predicted Letter:", result)