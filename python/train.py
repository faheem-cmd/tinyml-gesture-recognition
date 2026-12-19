"""Step 2: train a tiny 1D-CNN gesture classifier.

Examples:
    python python/train.py
    python python/train.py --val-subjects P03        # test on an unseen person
    python python/train.py --epochs 60 --augment-copies 4
"""

from __future__ import annotations

import argparse

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

from config import (KERAS_MODEL_PATH, LABELS, MODELS_DIR, NUM_AXES,
                    PARAM_BUDGET, REPRESENTATIVE_SAMPLES, SEED, SPLIT_PATH,
                    WINDOW_SIZE)
from data_utils import (augment, describe_dataset, load_dataset,
                        print_confusion_matrix, split_dataset)


def build_model(num_classes: int = len(LABELS)) -> tf.keras.Model:
    model = tf.keras.Sequential([
        layers.Input(shape=(WINDOW_SIZE, NUM_AXES)),   # 200 timesteps, 3 axes
        layers.Conv1D(8, 5, activation="relu"),
        layers.MaxPooling1D(4),
        layers.Conv1D(16, 5, activation="relu"),
        layers.GlobalAveragePooling1D(),
        layers.Dense(num_classes, activation="softmax"),  # wave, punch, circle, idle
    ], name="gesture_cnn")
    model.compile(optimizer="adam",
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--patience", type=int, default=10,
                   help="Early-stopping patience in epochs")
    p.add_argument("--val-fraction", type=float, default=0.2)
    p.add_argument("--val-subjects", nargs="*",
                   help="Subject ids held out entirely for validation")
    p.add_argument("--augment-copies", type=int, default=2,
                   help="Jittered copies added per training window (0 = off)")
    args = p.parse_args()

    tf.keras.utils.set_random_seed(SEED)

    X, y, subjects = load_dataset()
    describe_dataset(y, subjects)

    x_train, y_train, x_val, y_val = split_dataset(
        X, y, subjects, val_subjects=args.val_subjects,
        val_fraction=args.val_fraction, seed=SEED)
    x_fit, y_fit = augment(x_train, y_train, copies=args.augment_copies,
                           rng=np.random.default_rng(SEED))
    print(f"Train: {len(x_train)} windows ({len(x_fit)} after augmentation), "
          f"validation: {len(x_val)}")

    model = build_model()
    model.summary()
    params = model.count_params()
    if params > PARAM_BUDGET:
        print(f"WARNING: {params} parameters exceeds the {PARAM_BUDGET} budget.")

    model.fit(
        x_fit, y_fit,
        validation_data=(x_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=[tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=args.patience,
            restore_best_weights=True)],
        verbose=2,
    )

    _, val_acc = model.evaluate(x_val, y_val, verbose=0)
    y_pred = np.argmax(model.predict(x_val, verbose=0), axis=1)
    print(f"\nParameters: {params}")
    print(f"Validation accuracy: {val_acc * 100:.1f}%")
    print_confusion_matrix(y_val, y_pred)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model.save(KERAS_MODEL_PATH)

    # Save what quantize.py needs: un-augmented training windows to calibrate
    # int8 ranges, and the validation set to compare float vs int8 accuracy.
    rng = np.random.default_rng(SEED)
    rep_idx = rng.permutation(len(x_train))[:REPRESENTATIVE_SAMPLES]
    np.savez(SPLIT_PATH, x_rep=x_train[rep_idx], x_val=x_val, y_val=y_val)

    print(f"\nSaved {KERAS_MODEL_PATH}")
    print(f"Saved {SPLIT_PATH}")
    print("Next: python python/quantize.py")


if __name__ == "__main__":
    main()
