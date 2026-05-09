import ssl
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten
from tensorflow.keras.utils import to_categorical

ssl._create_default_https_context = ssl._create_unverified_context

# Step 1 - Dataset Loading & Preprocessing
(X_train, y_train), (X_test, y_test) = mnist.load_data()

# Pixels normalization by dividing by 255
X_train = X_train.astype('float32') / 255
X_test = X_test.astype('float32') / 255

# One-hot encoding
y_train_cat = to_categorical(y_train, 10)
y_test_cat = to_categorical(y_test, 10)

# Step 2 - My Model: Simplified MLP
model = Sequential([
    Flatten(input_shape=(28, 28)),
    Dense(128, activation='relu'),
    Dense(10, activation='softmax')
])

model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# Step 3 - Model Training
# Split dataset: 20% as validation set, 80% for training set
history = model.fit(X_train, y_train_cat, epochs=5, batch_size=32, validation_split=0.2)

# Step 4 - Model Evaluation & Visualization
# Draw the learning curve (Show that the model does not overfit)
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train Acc')
plt.plot(history.history['val_accuracy'], label='Val Acc')
plt.title('Accuracy Curve')
plt.legend()

# Make prediction with a random data image in a new dataset
plt.subplot(1, 2, 2)
test_index = np.random.randint(0, len(X_test))
plt.imshow(X_test[test_index], cmap='gray')
pred = model.predict(X_test[test_index:test_index+1])
plt.title(f"Actual: {y_test[test_index]}, Pred: {np.argmax(pred)}")
plt.axis('off')

plt.tight_layout()
plt.show()

test_loss, test_acc = model.evaluate(X_test, y_test_cat, verbose=0)
print(f"\nFinal Test Accuracy: {test_acc:.4f}")

