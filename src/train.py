
from pathlib import Path
import json
import csv
import gc

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import joblib

from sklearn.utils.class_weight import compute_class_weight

from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau
)

from .preprocessing import load_and_prepare_data
from .ann_model import build_ann
from .dnn_model import build_dnn


ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = ROOT / "models"
RESULT_DIR = ROOT / "results"

MODEL_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)

EPOCHS = 40


ANN_CONFIGS = [
    {
        "neurons": 32,
        "hidden_layers": 1,
        "dropout_rate": 0.2,
        "learning_rate": 0.001,
        "batch_size": 128,
        "optimizer": "adam"
    },
    {
        "neurons": 64,
        "hidden_layers": 1,
        "dropout_rate": 0.3,
        "learning_rate": 0.001,
        "batch_size": 256,
        "optimizer": "adam"
    },
    {
        "neurons": 64,
        "hidden_layers": 2,
        "dropout_rate": 0.3,
        "learning_rate": 0.0005,
        "batch_size": 128,
        "optimizer": "adam"
    },
    {
        "neurons": 128,
        "hidden_layers": 1,
        "dropout_rate": 0.4,
        "learning_rate": 0.0005,
        "batch_size": 64,
        "optimizer": "rmsprop"
    },
    {
        "neurons": 128,
        "hidden_layers": 2,
        "dropout_rate": 0.2,
        "learning_rate": 0.0001,
        "batch_size": 128,
        "optimizer": "adam"
    },
    {
        "neurons": 64,
        "hidden_layers": 2,
        "dropout_rate": 0.4,
        "learning_rate": 0.001,
        "batch_size": 64,
        "optimizer": "rmsprop"
    }
]


DNN_CONFIGS = [
    {
        "neurons": 64,
        "hidden_layers": 2,
        "dropout_rate": 0.2,
        "learning_rate": 0.001,
        "batch_size": 128,
        "optimizer": "adam"
    },
    {
        "neurons": 128,
        "hidden_layers": 2,
        "dropout_rate": 0.3,
        "learning_rate": 0.001,
        "batch_size": 256,
        "optimizer": "adam"
    },
    {
        "neurons": 128,
        "hidden_layers": 3,
        "dropout_rate": 0.3,
        "learning_rate": 0.0005,
        "batch_size": 128,
        "optimizer": "adam"
    },
    {
        "neurons": 64,
        "hidden_layers": 3,
        "dropout_rate": 0.4,
        "learning_rate": 0.0005,
        "batch_size": 64,
        "optimizer": "rmsprop"
    },
    {
        "neurons": 128,
        "hidden_layers": 3,
        "dropout_rate": 0.2,
        "learning_rate": 0.0001,
        "batch_size": 128,
        "optimizer": "adam"
    },
    {
        "neurons": 64,
        "hidden_layers": 2,
        "dropout_rate": 0.4,
        "learning_rate": 0.001,
        "batch_size": 64,
        "optimizer": "rmsprop"
    }
]


def plot_history(history, model_name):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(
        history.history["accuracy"],
        label="Training"
    )

    axes[0].plot(
        history.history["val_accuracy"],
        label="Validation"
    )

    axes[0].set_title(f"{model_name} Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()

    axes[1].plot(
        history.history["loss"],
        label="Training"
    )

    axes[1].plot(
        history.history["val_loss"],
        label="Validation"
    )

    axes[1].set_title(f"{model_name} Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()

    fig.tight_layout()

    fig.savefig(
        RESULT_DIR / f"{model_name.lower()}_training.png",
        dpi=150
    )

    plt.close(fig)


def train_configurations(
    model_name,
    configs,
    build_function,
    input_dim,
    data,
    class_weights
):
    X_train, X_val, y_train, y_val = data

    best_auc = -1
    best_config = None
    best_history = None

    results = []

    for trial, config in enumerate(configs, start=1):

        print(f"\n{model_name} - Experiment {trial}/{len(configs)}")
        print(f"Configuration: {config}")

        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(42)

        model = build_function(
            input_dim=input_dim,
            neurons=config["neurons"],
            dropout_rate=config["dropout_rate"],
            hidden_layers=config["hidden_layers"],
            learning_rate=config["learning_rate"],
            optimizer=config["optimizer"]
        )

        callbacks = [
            EarlyStopping(
                monitor="val_AUC",
                mode="max",
                patience=5,
                restore_best_weights=True
            ),

            ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=2,
                min_lr=1e-6
            )
        ]

        history = model.fit(
            X_train,
            y_train,
            validation_data=(X_val, y_val),
            epochs=EPOCHS,
            batch_size=config["batch_size"],
            class_weight=class_weights,
            callbacks=callbacks,
            verbose=1
        )

        best_epoch_index = int(
            np.argmax(history.history["val_AUC"])
        )

        trial_auc = float(
            history.history["val_AUC"][best_epoch_index]
        )

        trial_accuracy = float(
            history.history["val_accuracy"][best_epoch_index]
        )

        trial_loss = float(
            history.history["val_loss"][best_epoch_index]
        )

        result = {
            "model": model_name,
            "trial": trial,
            **config,
            "best_epoch": best_epoch_index + 1,
            "val_accuracy": trial_accuracy,
            "val_auc": trial_auc,
            "val_loss": trial_loss
        }

        results.append(result)

        print(f"Validation accuracy: {trial_accuracy:.4f}")
        print(f"Validation AUC: {trial_auc:.4f}")
        print(f"Validation loss: {trial_loss:.4f}")

        if trial_auc > best_auc:

            best_auc = trial_auc
            best_config = config.copy()
            best_history = history

            model.save(
                MODEL_DIR / f"{model_name.lower()}.keras"
            )

            print(f"New best {model_name} model saved.")

        del model
        gc.collect()

    if best_config is None:
        raise RuntimeError(
            f"No successful {model_name} training trial."
        )

    plot_history(best_history, model_name)

    return results, best_config, best_auc


def main():

    print("Loading and preprocessing dataset...")

    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test,
        preprocessor,
        df
    ) = load_and_prepare_data()

    joblib.dump(
        preprocessor,
        MODEL_DIR / "preprocessor.joblib"
    )

    classes = np.unique(y_train)

    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y_train
    )

    class_weights = {
        int(c): float(w)
        for c, w in zip(classes, weights)
    }

    print(f"Dataset rows with known target: {len(df):,}")
    print(f"Training: {len(y_train):,}")
    print(f"Validation: {len(y_val):,}")
    print(f"Test: {len(y_test):,}")
    print(f"Features: {X_train.shape[1]}")
    print(f"Class weights: {class_weights}")

    data = (
        X_train,
        X_val,
        y_train,
        y_val
    )

    all_results = []
    best_models = {}

    model_experiments = [
        ("ANN", ANN_CONFIGS, build_ann),
        ("DNN", DNN_CONFIGS, build_dnn)
    ]

    for model_name, configs, build_function in model_experiments:

        results, best_config, best_auc = train_configurations(
            model_name=model_name,
            configs=configs,
            build_function=build_function,
            input_dim=X_train.shape[1],
            data=data,
            class_weights=class_weights
        )

        all_results.extend(results)

        best_models[model_name] = {
            "best_configuration": best_config,
            "best_validation_auc": best_auc
        }

        print(f"\nBest {model_name} configuration:")
        print(best_config)
        print(f"Best validation AUC: {best_auc:.4f}")

    csv_path = RESULT_DIR / "hyperparameter_tuning.csv"

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(all_results[0].keys())
        )

        writer.writeheader()
        writer.writerows(all_results)

    json_path = RESULT_DIR / "best_hyperparameters.json"

    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            best_models,
            file,
            indent=4
        )

    print("\nHyperparameter tuning completed.")

    print(f"Experiment results: {csv_path}")
    print(f"Best configurations: {json_path}")

    print("\nBest ANN and DNN models have been saved.")

    print("Now run: python -m src.evaluate")


if __name__ == "__main__":
    main()
