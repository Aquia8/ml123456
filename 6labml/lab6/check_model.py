"""
Лабораторная работа №6. Сверточные сети.
Часть 2. Загрузка обученной модели из файла и проверка точности классификатора.

Программа умеет работать с данными двумя способами:
  1) CSV-файл в формате набора optdigits (64 пикселя + метка класса) -
     считается точность, матрица ошибок, точность по каждой цифре;
     если в файле только 64 столбца (без метки) - выводятся предсказания;
  2) изображение с одной цифрой (png, jpg, bmp ...) - выводится распознанная цифра.

Запуск:
    python check_model.py                          # диалоговый режим (спросит путь к файлу)
    python check_model.py optdigits.tes            # проверка на CSV
    python check_model.py my_digit.png             # распознавание картинки
    python check_model.py optdigits.tes --model digits_cnn.keras
"""
import argparse
import os

import numpy as np
from tensorflow import keras

# Эти константы должны совпадать с теми, что использовались при обучении
IMG_SIZE = 8
NUM_CLASSES = 10
MAX_PIXEL = 16.0
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tif", ".tiff"}


# ---------------------------------------------------------------- данные
def preprocess(x):
    """0..16 -> 0..1 и форма (N, 8, 8, 1) - ровно так же, как при обучении."""
    return (x / MAX_PIXEL).reshape(-1, IMG_SIZE, IMG_SIZE, 1)


def load_csv(path):
    """Возвращает (признаки, метки). Если меток в файле нет, метки = None."""
    data = np.loadtxt(path, delimiter=",", dtype=np.float32, ndmin=2)
    n_cols = data.shape[1]
    if n_cols == IMG_SIZE * IMG_SIZE + 1:
        return data[:, :-1], data[:, -1].astype(np.int64)
    if n_cols == IMG_SIZE * IMG_SIZE:
        return data, None
    raise ValueError(
        f"Ожидалось 64 или 65 столбцов, а в файле {n_cols}. "
        "Это точно файл в формате optdigits?"
    )


def image_to_vector(path):
    """
    Превращает картинку с цифрой в вектор из 64 чисел (0..16), похожий на данные optdigits.

    Шаги повторяют идею исходной подготовки данных:
      1. перевод в оттенки серого;
      2. если фон светлый (тёмная цифра на белом) - инверсия, чтобы цифра была яркой на тёмном;
      3. обрезка по границам цифры и добавление небольших полей до квадрата;
      4. усреднение блоков до размера 8x8 (как подсчёт пикселей в блоках 4x4 в исходных данных);
      5. масштабирование яркости в диапазон 0..16.
    """
    from PIL import Image

    img = Image.open(path).convert("L")
    a = np.asarray(img, dtype=np.float32)
    if a.mean() > 127:
        a = 255.0 - a
    a = a - a.min()
    peak = a.max()
    if peak == 0:
        raise ValueError("На изображении не найдено цифры (оно однородное).")

    mask = a > 0.2 * peak
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    a = a[rows[0]: rows[-1] + 1, cols[0]: cols[-1] + 1]

    h, w = a.shape
    side = max(h, w)
    pad = max(1, int(round(side * 0.1)))
    canvas = np.zeros((side + 2 * pad, side + 2 * pad), dtype=np.float32)
    top = pad + (side - h) // 2
    left = pad + (side - w) // 2
    canvas[top: top + h, left: left + w] = a

    small = Image.fromarray(canvas, mode="F").resize((IMG_SIZE, IMG_SIZE), Image.BOX)
    vec = np.asarray(small, dtype=np.float32)
    vec = np.rint(vec / vec.max() * MAX_PIXEL)
    return vec.reshape(1, IMG_SIZE * IMG_SIZE)


# ---------------------------------------------------------------- проверка
def confusion_matrix(y_true, y_pred, n=NUM_CLASSES):
    cm = np.zeros((n, n), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)   # строки - истинный класс, столбцы - предсказанный
    return cm


def check_csv(model, path):
    x, y = load_csv(path)
    probs = model.predict(preprocess(x), verbose=0)
    pred = probs.argmax(axis=1)

    if y is None:
        print(f"Файл без меток классов, образцов: {len(pred)}.")
        print("Предсказания (первые 20):", pred[:20].tolist())
        return

    correct = int((pred == y).sum())
    print(f"\nОбразцов: {len(y)}, распознано верно: {correct}, ошибок: {len(y) - correct}")
    print(f"ТОЧНОСТЬ (accuracy): {correct / len(y) * 100:.2f}%")

    cm = confusion_matrix(y, pred)
    print("\nТочность по классам:")
    for c in range(NUM_CLASSES):
        total = cm[c].sum()
        if total:
            print(f"  цифра {c}: {cm[c, c] / total * 100:6.2f}%  ({cm[c, c]} из {total})")

    print("\nМатрица ошибок (строки - истинная цифра, столбцы - предсказанная):")
    print("      " + " ".join(f"{c:4d}" for c in range(NUM_CLASSES)))
    for c in range(NUM_CLASSES):
        print(f"  {c:2d}: " + " ".join(f"{v:4d}" for v in cm[c]))

    wrong = np.where(pred != y)[0]
    if len(wrong):
        print("\nПримеры ошибок (номер строки, истина -> предсказание, уверенность):")
        for i in wrong[:10]:
            print(f"  строка {i + 1}: {y[i]} -> {pred[i]}  ({probs[i, pred[i]] * 100:.1f}%)")


def check_image(model, path):
    vec = image_to_vector(path)
    probs = model.predict(preprocess(vec), verbose=0)[0]
    order = probs.argsort()[::-1][:3]
    print(f"\nРаспознанная цифра: {order[0]}  (уверенность {probs[order[0]] * 100:.1f}%)")
    print("Три самых вероятных варианта: " +
          ", ".join(f"{c} ({probs[c] * 100:.1f}%)" for c in order))
    print("Так модель \"видит\" картинку (8x8, значения 0..16):")
    for row in vec.reshape(IMG_SIZE, IMG_SIZE).astype(int):
        print("  " + " ".join(f"{v:2d}" for v in row))


def process(model, path):
    path = path.strip().strip('"').strip("'")
    if not os.path.isfile(path):
        print(f"Файл не найден: {path}")
        return
    try:
        if os.path.splitext(path)[1].lower() in IMAGE_EXT:
            check_image(model, path)
        else:
            check_csv(model, path)
    except Exception as exc:   # понятное сообщение вместо длинного traceback
        print(f"Не удалось обработать файл: {exc}")


# ---------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description="Проверка обученной CNN")
    parser.add_argument("path", nargs="?", help="CSV-файл или изображение с цифрой")
    parser.add_argument("--model", default="digits_cnn.keras", help="файл модели")
    args = parser.parse_args()

    if not os.path.isfile(args.model):
        raise SystemExit(f"Файл модели {args.model} не найден. Сначала запустите train_model.py.")
    model = keras.models.load_model(args.model)
    print(f"Модель {args.model} загружена.")

    if args.path:
        process(model, args.path)
        return

    # Диалоговый режим: можно проверять файлы один за другим
    while True:
        path = input("\nПуть к CSV или изображению (Enter - optdigits.tes, q - выход): ").strip()
        if path.lower() == "q":
            break
        process(model, path or "optdigits.tes")


if __name__ == "__main__":
    main()
