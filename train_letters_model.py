import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import seaborn as sns


train_data = pd.read_csv("emnist-letters-train.csv", header=None)
test_data = pd.read_csv("emnist-letters-test.csv", header=None)

# Separate labels and images
y_train = train_data.iloc[:, 0].values - 1
x_train = train_data.iloc[:, 1:].values

y_test = test_data.iloc[:, 0].values - 1
x_test = test_data.iloc[:, 1:].values


x_train = x_train.reshape(-1, 28, 28)
x_test = x_test.reshape(-1, 28, 28)

# Transpose to correct EMNIST storage format
x_train = np.transpose(x_train, (0, 2, 1))
x_test = np.transpose(x_test, (0, 2, 1))

# Normalize
x_train = x_train / 255.0
x_test = x_test / 255.0

# Add channel dimension
x_train = x_train.reshape(-1, 28, 28, 1)
x_test = x_test.reshape(-1, 28, 28, 1)


model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)),
    layers.MaxPooling2D((2,2)),
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D((2,2)),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(26, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()


history = model.fit(
    x_train, y_train,
    epochs=8,
    validation_data=(x_test, y_test)
)

# Save model
model.save("letters_model_fixed.keras")


plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.title("Letters Model Accuracy")
plt.legend(["Train", "Validation"])
plt.savefig("letters_accuracy_graph_fixed.png")
plt.show()


loss, acc = model.evaluate(x_test, y_test)
print("Test Accuracy:", acc)


y_pred = model.predict(x_test)
y_pred_classes = np.argmax(y_pred, axis=1)

cm = confusion_matrix(y_test, y_pred_classes)

plt.figure(figsize=(10,8))
sns.heatmap(cm, cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig("confusion_matrix_fixed.png")
plt.show()