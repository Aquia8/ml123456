# -*- coding: utf-8 -*-
"""Обучение сверточной сети на MNIST (вариант 8)."""
import json
import os

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

OUT = os.path.dirname(os.path.abspath(__file__))
IMG = 28
NUM_CLASSES = 10


def build_model():
    model = keras.Sequential([
        keras.Input(shape=(IMG, IMG, 1)),
        layers.Conv2D(32, 3, padding="same", activation="relu"),
        layers.Conv2D(32, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(2),
        layers.Dropout(0.25),
        layers.Conv2D(64, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(2),
        layers.Dropout(0.25),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(NUM_CLASSES, activation="softmax"),
    ])
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss="categorical_crossentropy", metrics=["accuracy"])
    return model


def main():
    keras.utils.set_random_seed(42)
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    x_train = (x_train.astype("float32") / 255.0)[..., None]
    x_test = (x_test.astype("float32") / 255.0)[..., None]
    y_train_c = keras.utils.to_categorical(y_train, NUM_CLASSES)
    y_test_c = keras.utils.to_categorical(y_test, NUM_CLASSES)
    print("train", x_train.shape, "test", x_test.shape)

    rng = np.random.default_rng(42)
    idx = rng.permutation(len(x_train))
    n_val = int(len(idx) * 0.1)
    val_idx, tr_idx = idx[:n_val], idx[n_val:]
    x_val, y_val = x_train[val_idx], y_train_c[val_idx]
    x_tr, y_tr = x_train[tr_idx], y_train_c[tr_idx]

    model = build_model()
    model.summary()
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=4,
                                      restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                          patience=2, min_lr=1e-5),
    ]
    hist = model.fit(x_tr, y_tr, validation_data=(x_val, y_val),
                     epochs=12, batch_size=128, callbacks=callbacks, verbose=2)

    test_loss, test_acc = model.evaluate(x_test, y_test_c, verbose=0)
    print("test", test_loss, test_acc)
    model.save(os.path.join(OUT, "mnist_cnn.keras"))

    probs = model.predict(x_test, verbose=0)
    pred = probs.argmax(1)
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)
    np.add.at(cm, (y_test, pred), 1)
    per_class = {str(c): round(float(cm[c, c] / cm[c].sum() * 100), 2)
                 for c in range(NUM_CLASSES)}
    metrics = {
        "train_size": int(len(x_tr)), "val_size": int(len(x_val)),
        "test_size": int(len(x_test)), "epochs_run": len(hist.history["loss"]),
        "test_loss": round(float(test_loss), 4),
        "test_acc": round(float(test_acc) * 100, 2),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "history": {k: [round(float(v), 4) for v in vals]
                    for k, vals in hist.history.items()},
        "wrong_total": int((pred != y_test).sum()),
    }
    # частые пары ошибок
    errors = {}
    for true, p in zip(y_test, pred):
        if true != p:
            errors[f"{true}->{p}"] = errors.get(f"{true}->{p}", 0) + 1
    metrics["errors"] = dict(sorted(errors.items(), key=lambda kv: -kv[1]))
    with open(os.path.join(OUT, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(json.dumps(metrics["per_class"], ensure_ascii=False))
    print(metrics["errors"])

    # --- графики ---
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    h = hist.history
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(h["loss"], label="обучение")
    ax[0].plot(h["val_loss"], label="валидация")
    ax[0].set_title("Функция потерь")
    ax[0].set_xlabel("эпоха")
    ax[0].grid(alpha=.3)
    ax[0].legend()
    ax[1].plot(h["accuracy"], label="обучение")
    ax[1].plot(h["val_accuracy"], label="валидация")
    ax[1].set_title("Точность")
    ax[1].set_xlabel("эпоха")
    ax[1].grid(alpha=.3)
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "training_curves.png"), dpi=150)
    plt.close(fig)

    # примеры изображений
    fig, axes = plt.subplots(2, 8, figsize=(12, 3.6))
    for i, ax in enumerate(axes.ravel()):
        ax.imshow(x_test[i].squeeze(), cmap="gray")
        ax.set_title(f"метка {y_test[i]}", fontsize=9)
        ax.axis("off")
    fig.suptitle("Примеры изображений из тестовой выборки MNIST", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "mnist_samples.png"), dpi=150)
    plt.close(fig)

    # матрица ошибок
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(NUM_CLASSES))
    ax.set_yticks(range(NUM_CLASSES))
    ax.set_xlabel("предсказанная цифра")
    ax.set_ylabel("истинная цифра")
    ax.set_title("Матрица ошибок на тестовой выборке")
    fig.colorbar(im, ax=ax, shrink=.8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "confusion_matrix.png"), dpi=150)
    plt.close(fig)

    # примеры ошибок
    wrong = np.where(pred != y_test)[0][:16]
    fig, axes = plt.subplots(2, 8, figsize=(12, 3.8))
    for ax, i in zip(axes.ravel(), wrong):
        ax.imshow(x_test[i].squeeze(), cmap="gray")
        ax.set_title(f"{y_test[i]} → {pred[i]}\n{probs[i, pred[i]]*100:.0f}%", fontsize=9)
        ax.axis("off")
    fig.suptitle("Примеры неверных ответов (истина → предсказание)", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "misclassified.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
