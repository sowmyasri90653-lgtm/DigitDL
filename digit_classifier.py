import tensorflow as tf
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten
from tensorflow.keras.utils import to_categorical

# 1. Load Dataset
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# Normalize values (0–255 → 0–1)
x_train = x_train / 255.0
x_test = x_test / 255.0

# One-Hot encode labels
y_train = to_categorical(y_train)
y_test = to_categorical(y_test)

# 2. Build Model
model = Sequential([
    Flatten(input_shape=(28, 28)),
    Dense(128, activation='relu'),
    Dense(64, activation='relu'),
    Dense(10, activation='softmax')
])

# 3. Compile Model
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# 4. Train Model
print("Training model... Please wait 20–30 seconds.")
model.fit(x_train, y_train, epochs=5, batch_size=32)

# 5. Evaluate Model
loss, acc = model.evaluate(x_test, y_test)
print(f"\nTest Accuracy: {acc*100:.2f}%")

# 6. Save Model
model.save("digit_model.h5")
print("\nModel saved as digit_model.h5")
