# -*- coding: utf-8 -*-
"""Проверка обученной CNN на MNIST: загрузка модели из файла и распознавание
изображения или оценка точности на тестовой выборке.

Примеры запуска:
    python check_model.py                     # оценка на тестовой выборке MNIST
    python check_model.py digit.png           # распознать одну картинку
    python check_model.py images/             # распознать все картинки в папке
"""
import argparse
import os

import numpy as np
from PIL import Image
from tensorflow import keras

IMG_SIZE = 28
NUM_CLASSES = 10
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tif", ".tiff"}


def image_to_array(path):
    """Картинка -> массив 28x28x1. MNIST: светлая цифра на тёмном фоне."""
    img = Image.open(path).convert("L").resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)
    a = np.asarray(img, dtype=np.float32)
    if a.mean() > 127:          # если фон светлый, инвертируем
        a = 255.0 - a
    return (a / 255.0).reshape(1, IMG_SIZE, IMG_SIZE, 1)


def predict_image(model, path):
    probs = model.predict(image_to_array(path), verbose=0)[0]
    order = probs.argsort()[::-1][:3]
    print(f"\nФайл: {path}")
    print(f"Распознанная цифра: {order[0]} (уверенность {probs[order[0]] * 100:.1f} %)")
    print("Три наиболее вероятных варианта: " +
          ", ".join(f"{c} ({probs[c] * 100:.1f} %)" for c in order))


def evaluate_test(model):
    (x_test, y_test), _ = keras.datasets.mnist.load_data()
    x_test = (x_test.astype("float32") / 255.0)[..., None]
    probs = model.predict(x_test, verbose=0)
    pred = probs.argmax(axis=1)
    acc = (pred == y_test).mean() * 100
    print(f"Тестовая выборка MNIST: {len(y_test)} изображений")
    print(f"Точность: {acc:.2f} %  (ошибок: {(pred != y_test).sum()})")
    print("\nТочность по цифрам:")
    for c in range(NUM_CLASSES):
        mask = y_test == c
        print(f"  цифра {c}: {(pred[mask] == c).mean() * 100:5.2f} %")


def main():
    parser = argparse.ArgumentParser(description="Проверка CNN на MNIST")
    parser.add_argument("path", nargs="?", help="картинка или папка с картинками")
    parser.add_argument("--model", default="mnist_cnn.keras", help="файл модели")
    args = parser.parse_args()

    if not os.path.isfile(args.model):
        raise SystemExit(f"Файл модели {args.model} не найден.")
    model = keras.models.load_model(args.model)
    print(f"Модель {args.model} загружена.")

    if not args.path:
        evaluate_test(model)
        return

    path = args.path.strip('"').strip("'")
    if os.path.isdir(path):
        files = [os.path.join(path, f) for f in sorted(os.listdir(path))
                 if os.path.splitext(f)[1].lower() in IMAGE_EXT]
        for f in files:
            predict_image(model, f)
    elif os.path.isfile(path) and os.path.splitext(path)[1].lower() in IMAGE_EXT:
        predict_image(model, path)
    else:
        print(f"Файл или папка не найдены: {path}")


if __name__ == "__main__":
    main()
