import tensorflow as tf
import numpy as np
import pandas as pd
import os
import shutil
from transformers import BertTokenizerFast
from sklearn.model_selection import train_test_split

os.makedirs("assets", exist_ok=True)

# 5 real classes — no collapsing PHONE/EMAIL into OTHER
label2id = {
    "OTHER": 0,
    "NAME": 1,
    "COMPANY": 2,
    "PHONE": 3,
    "EMAIL": 4,
    "ADDRESS": 0,   # still treat address as OTHER (not enough data)
}
id2label = {0: "OTHER", 1: "NAME", 2: "COMPANY", 3: "PHONE", 4: "EMAIL"}
NUM_LABELS = 5
MAX_LEN = 32

print("Step 1: Loading tokenizer...")
tokenizer = BertTokenizerFast.from_pretrained("./trained_model")

print("Step 2: Loading dataset...")
df = pd.read_csv("business_card.csv").dropna()
df["token"] = df["token"].astype(str)
df["label"] = df["label"].astype(str)

print(f"Total rows: {len(df)}")
print(df["label"].value_counts())

print("Step 3: Encoding tokens...")
X = []
Y = []

for _, row in df.iterrows():
    token = str(row["token"]).strip()
    label = label2id.get(row["label"], 0)
    encoded = tokenizer(
        token,
        padding="max_length",
        truncation=True,
        max_length=MAX_LEN,
        return_tensors="np"
    )
    X.append(encoded["input_ids"][0].astype(np.float32))
    Y.append(label)

X = np.array(X, dtype=np.float32)
Y = np.array(Y, dtype=np.int32)

print(f"X shape: {X.shape}")
print(f"Label distribution: {np.bincount(Y)}")

Y_cat = tf.keras.utils.to_categorical(Y, num_classes=NUM_LABELS)

X_train, X_val, Y_train, Y_val = train_test_split(
    X, Y_cat, test_size=0.1, random_state=42, stratify=Y
)
print(f"Train: {len(X_train)} | Val: {len(X_val)}")

print("Step 4: Building model (Conv1D - standard TFLite ops only)...")
model = tf.keras.Sequential([
    tf.keras.layers.Embedding(
        input_dim=30522,
        output_dim=64,
        input_length=MAX_LEN,
        name="embedding"
    ),
    tf.keras.layers.Conv1D(128, kernel_size=3, activation="relu", padding="same"),
    tf.keras.layers.Conv1D(64, kernel_size=3, activation="relu", padding="same"),
    tf.keras.layers.GlobalMaxPooling1D(),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dense(NUM_LABELS, activation="softmax", name="output")
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

print("Step 5: Training...")
history = model.fit(
    X_train, Y_train,
    validation_data=(X_val, Y_val),
    epochs=20,
    batch_size=256,
    callbacks=[
        tf.keras.callbacks.EarlyStopping(
            patience=4,
            restore_best_weights=True,
            monitor="val_accuracy",
            verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            verbose=1
        )
    ]
)

best_val_acc = max(history.history["val_accuracy"])
print(f"\nBest validation accuracy: {best_val_acc:.4f}")

print("Step 6: Exporting as SavedModel (Keras 3) then converting to TFLite...")
import tempfile
saved_model_dir = tempfile.mkdtemp()
model.export(saved_model_dir)
converter = tf.lite.TFLiteConverter.from_saved_model(saved_model_dir)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
tflite_model = converter.convert()

with open("assets/ner_model.tflite", "wb") as f:
    f.write(tflite_model)

shutil.copy("trained_model/vocab.txt", "assets/vocab.txt")

size_mb = os.path.getsize("assets/ner_model.tflite") / 1024 / 1024
print("\nDONE!")
print(f"   assets/ner_model.tflite  ({size_mb:.2f} MB)")
print("   assets/vocab.txt")
print(f"   Best accuracy: {best_val_acc:.2%}")
print(f"   Labels: {id2label}")
