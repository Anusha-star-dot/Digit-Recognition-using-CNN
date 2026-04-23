__GL_APP_COPY__:import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import classification_report, confusion_matrix

# Step 1: Load and preprocess the dataset
def load_data():
    (X_train, y_train), (X_test, y_test) = tf.keras.datasets.mnist.load_data()

    # Normalize pixel values(0-255 --> 0-1)
    X_train = X_train / 255.0
    X_test = X_test / 255.0

    # Reshape for CNN --> (28, 28, 1)
    X_train = X_train.reshape(-1, 28, 28, 1)
    X_test = X_test.reshape(-1, 28, 28, 1)

    return X_train, y_train, X_test, y_test


# Step 2: Build the CNN model
def build_cnn(input_shape):
    model = keras.Sequential([

        # Convolution Layer 1
        layers.Conv2D(32, (3,3), activation='relu'),
        layers.MaxPooling2D((2, 2)),

        # Flatten
        layers.Flatten(),

        # Fully connected Layer
        layers.Dense(128, activation='relu'),

        # Output Layer (10 classes)
        layers.Dense(10, activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    return model

# Step 3: Train the model
def train_model(model, X_train, y_train):
    history = model.fit(
        X_train, y_train,
        epochs=5,
        batch_size=64,
        validation_split=0.1
    )

    return history

# Step 4: Evaluate the model
def evaluate_model(model, X_test, y_test):
    
    # Accuracy
    test_loss, test_acc = model.evaluate(X_test, y_test)
    print("\nTest Accuracy:", test_acc)

    # Predictions
    y_pred_probs = model.predict(X_test)
    y_pred = np.argmax(y_pred_probs, axis=1)

    # Classification Report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # Confusion Matrix
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))


# Main function
def main():
    X_train, y_train, X_test, y_test = load_data()

    model = build_cnn(X_train.shape[1:])

    train_model(model, X_train, y_train)

    evaluate_model(model, X_test, y_test)

if __name__ == "__main__":
    main()