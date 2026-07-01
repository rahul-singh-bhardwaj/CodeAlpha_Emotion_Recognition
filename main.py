import os
import numpy as np
import pandas as pd
import librosa
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping

DATASET_PATH = "dataset"

def extract_emotion(filename):
    parts = os.path.basename(filename).split("-")
    emotion_map = {
        "01":"neutral",
        "02":"calm",
        "03":"happy",
        "04":"sad",
        "05":"angry",
        "06":"fearful",
        "07":"disgust",
        "08":"surprised"
    }
    return emotion_map.get(parts[2], "unknown")

def extract_features(file_path, max_pad_len=174):
    audio, sr = librosa.load(
    file_path,
    sr=None
)
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)

    if mfcc.shape[1] < max_pad_len:
        pad_width = max_pad_len - mfcc.shape[1]
        mfcc = np.pad(mfcc, pad_width=((0,0),(0,pad_width)), mode="constant")
    else:
        mfcc = mfcc[:, :max_pad_len]

    return mfcc.T

def load_data(dataset_path):
    X, y = [], []

    for root, _, files in os.walk(dataset_path):
        for file in files:
            if file.endswith(".wav"):
                path = os.path.join(root, file)
                emotion = extract_emotion(file)
                features = extract_features(path)

                X.append(features)
                y.append(emotion)

    return np.array(X), np.array(y)

print("Loading dataset...")
X, y = load_data(DATASET_PATH)

encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)
y_cat = to_categorical(y_encoded)

X_train, X_test, y_train, y_test = train_test_split(
    X, y_cat, test_size=0.2, random_state=42, stratify=y_encoded
)

model = Sequential([
    Conv1D(64, 3, activation="relu", input_shape=(X.shape[1], X.shape[2])),
    BatchNormalization(),
    MaxPooling1D(2),

    Conv1D(128, 3, activation="relu"),
    BatchNormalization(),
    MaxPooling1D(2),

    LSTM(128),
    Dropout(0.3),

    Dense(64, activation="relu"),
    Dropout(0.3),
    Dense(y_cat.shape[1], activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

history = model.fit(
    X_train,
    y_train,
    validation_split=0.2,
    epochs=30,
    batch_size=32,
    callbacks=[early_stop]
)

loss, accuracy = model.evaluate(X_test, y_test)
print(f"Test Accuracy: {accuracy:.4f}")

model.save("emotion_recognition_model.h5")
print("Model saved successfully")

def predict_emotion(audio_file):
    feat = extract_features(audio_file)
    feat = np.expand_dims(feat, axis=0)

    prediction = model.predict(feat, verbose=0)
    label = encoder.inverse_transform([np.argmax(prediction)])
    return label[0]

emotion = predict_emotion("sample.wav")
print("Detected Emotion:", emotion)