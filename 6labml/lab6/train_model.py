"""
Лабораторная работа №6. Сверточные сети.
Часть 1. Обучение сверточной нейронной сети (Keras) на наборе данных
"Optical Recognition of Handwritten Digits" (UCI) и сохранение модели в файл.

Файлы данных (лежат рядом со скриптом):
    optdigits.tra - обучающая выборка (3823 образца)
    optdigits.tes - тестовая выборка  (1797 образцов)
Формат строки: 64 числа (пиксели изображения 8x8, значения 0..16) и метка класса 0..9.

Запуск:
    python train_model.py
    python train_model.py --epochs 80 --out my_model.keras
"""
import argparse

import numpy as np
from tensorflow import keras
from tensorflow.keras import layers

IMG_SIZE = 8         # размер изображения: 8 x 8 пикселей
NUM_CLASSES = 10     # цифры 0..9
MAX_PIXEL = 16.0     # максимальное значение пикселя в наборе данных
SEED = 42            # для воспроизводимости результатов


# ---------------------------------------------------------------- данные
def load_csv(path):
    """Читает CSV без заголовка: 64 признака + метка класса в последнем столбце."""
    data = np.loadtxt(path, delimiter=",", dtype=np.float32)
    x = data[:, :-1]
    y = data[:, -1].astype(np.int64)
    return x, y


def preprocess(x):
    """Нормализация 0..16 -> 0..1 и превращение вектора из 64 чисел в картинку 8x8x1."""
    x = x / MAX_PIXEL
    return x.reshape(-1, IMG_SIZE, IMG_SIZE, 1)


# ---------------------------------------------------------------- модель
def build_model():
    model = keras.Sequential(
        [
            keras.Input(shape=(IMG_SIZE, IMG_SIZE, 1)),

            # Блок 1: два сверточных слоя + подвыборка (8x8 -> 4x4)
            layers.Conv2D(32, kernel_size=3, padding="same", activation="relu"),
            layers.Conv2D(32, kernel_size=3, padding="same", activation="relu"),
            layers.MaxPooling2D(pool_size=2),
            layers.Dropout(0.25),

            # Блок 2: сверточный слой + подвыборка (4x4 -> 2x2)
            layers.Conv2D(64, kernel_size=3, padding="same", activation="relu"),
            layers.MaxPooling2D(pool_size=2),
            layers.Dropout(0.25),

            # Классификатор: полносвязная часть
            layers.Flatten(),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.5),
            layers.Dense(NUM_CLASSES, activation="softmax"),
        ]
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# ---------------------------------------------------------------- графики
def save_curves(history, path):
    """Сохраняет графики обучения (если установлен matplotlib)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib не установлен - графики не сохранены.")
        return

    h = history.history
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(h["loss"], label="обучение")
    axes[0].plot(h["val_loss"], label="валидация")
    axes[0].set_title("Функция потерь")
    axes[0].set_xlabel("эпоха")
    axes[0].legend()
    axes[1].plot(h["accuracy"], label="обучение")
    axes[1].plot(h["val_accuracy"], label="валидация")
    axes[1].set_title("Точность")
    axes[1].set_xlabel("эпоха")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f"Графики обучения сохранены в {path}")


# ---------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description="Обучение CNN на optdigits")
    parser.add_argument("--train", default="optdigits.tra", help="файл обучающей выборки")
    parser.add_argument("--test", default="optdigits.tes", help="файл тестовой выборки")
    parser.add_argument("--out", default="digits_cnn.keras", help="куда сохранить модель")
    parser.add_argument("--epochs", type=int, default=60, help="максимум эпох")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--val-split", type=float, default=0.1,
                        help="доля обучающей выборки для валидации")
    args = parser.parse_args()

    keras.utils.set_random_seed(SEED)

    # 1. Загрузка и подготовка данных
    x_train, y_train = load_csv(args.train)
    x_test, y_test = load_csv(args.test)
    x_train, x_test = preprocess(x_train), preprocess(x_test)
    y_train = keras.utils.to_categorical(y_train, NUM_CLASSES)   # one-hot
    y_test = keras.utils.to_categorical(y_test, NUM_CLASSES)
    print(f"Обучающая выборка: {x_train.shape}, тестовая: {x_test.shape}")

    # 2. Выделяем валидационную часть из обучающей выборки.
    #    Тестовая выборка в обучении НЕ участвует - только для финальной оценки.
    rng = np.random.default_rng(SEED)
    idx = rng.permutation(len(x_train))
    n_val = int(len(idx) * args.val_split)
    val_idx, tr_idx = idx[:n_val], idx[n_val:]
    x_val, y_val = x_train[val_idx], y_train[val_idx]
    x_tr, y_tr = x_train[tr_idx], y_train[tr_idx]
    print(f"Обучение: {len(x_tr)}, валидация: {len(x_val)}, тест: {len(x_test)}")

    # 3. Создание модели
    model = build_model()
    model.summary()

    # 4. Обучение
    callbacks = [
        # остановить обучение, если val_loss не улучшается 8 эпох, и вернуть лучшие веса
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=8,
                                      restore_best_weights=True),
        # уменьшать скорость обучения в 2 раза, если val_loss "застрял" на 4 эпохи
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                          patience=4, min_lr=1e-5),
    ]
    history = model.fit(
        x_tr, y_tr,
        validation_data=(x_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=2,
    )

    # 5. Итоговая оценка на тестовой выборке
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"\nТестовая выборка: loss = {test_loss:.4f}, accuracy = {test_acc * 100:.2f}%")

    # 6. Сохранение модели (архитектура + веса + настройки обучения) в один файл
    model.save(args.out)
    print(f"Модель сохранена в файл {args.out}")

    save_curves(history, "training_curves.png")


if __name__ == "__main__":
    main()
