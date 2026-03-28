import os
import json
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Bidirectional
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
import matplotlib.pyplot as plt
import joblib


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    tf.random.set_seed(seed)


def load_data(data_dir: str = "processed_data"):
    X_train = np.load(os.path.join(data_dir, "X_train.npy"))
    y_train = np.load(os.path.join(data_dir, "y_train.npy"))
    X_val = np.load(os.path.join(data_dir, "X_val.npy"))
    y_val = np.load(os.path.join(data_dir, "y_val.npy"))
    X_test = np.load(os.path.join(data_dir, "X_test.npy"))
    y_test = np.load(os.path.join(data_dir, "y_test.npy"))
    target_scaler = joblib.load(os.path.join(data_dir, "target_scaler.pkl"))

    print("Data loading completed:")
    print(f"X_train shape: {X_train.shape}")
    print(f"y_train shape: {y_train.shape}")
    print(f"X_val shape: {X_val.shape}")
    print(f"y_val shape: {y_val.shape}")
    print(f"X_test shape: {X_test.shape}")
    print(f"y_test shape: {y_test.shape}")

    return X_train, y_train, X_val, y_val, X_test, y_test, target_scaler


def create_model(input_shape, output_shape, loss_fn):
    model = Sequential([
        Bidirectional(LSTM(64, return_sequences=True), input_shape=input_shape),
        Dropout(0.2),
        LSTM(32, return_sequences=False),
        Dropout(0.2),
        Dense(64, activation="relu"),
        Dropout(0.2),
        Dense(output_shape, activation="linear"),
    ])

    model.compile(
        optimizer="adam",
        loss=loss_fn,
        metrics=["mae", "mape"],
    )
    return model


def run_single_experiment(loss_name, loss_fn, X_train, y_train, X_val, y_val, X_test, y_test):
    input_shape = X_train.shape[1:]
    output_shape = y_train.shape[1]
    model = create_model(input_shape, output_shape, loss_fn)

    ckpt_path = f"best_model_{loss_name}.h5"
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
        ModelCheckpoint(ckpt_path, monitor="val_loss", save_best_only=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-5),
    ]

    print(f"\n===== Start training with {loss_name} =====")
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=100,
        batch_size=32,
        callbacks=callbacks,
        verbose=1,
    )

    test_loss, test_mae, test_mape = model.evaluate(X_test, y_test, verbose=0)
    best_val_loss = float(np.min(history.history["val_loss"]))
    best_val_mae = float(np.min(history.history["val_mae"]))
    best_val_mape = float(np.min(history.history["val_mape"]))
    final_train_loss = float(history.history["loss"][-1])

    metrics = {
        "loss_name": loss_name,
        "epochs_ran": len(history.history["loss"]),
        "final_train_loss": final_train_loss,
        "best_val_loss": best_val_loss,
        "best_val_mae": best_val_mae,
        "best_val_mape": best_val_mape,
        "test_loss": float(test_loss),
        "test_mae": float(test_mae),
        "test_mape": float(test_mape),
    }
    print(f"===== Finished {loss_name}: {metrics} =====")
    return history.history, metrics


def plot_histories(all_histories):
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 3, 1)
    for loss_name, h in all_histories.items():
        plt.plot(h["loss"], label=f"{loss_name} train")
        plt.plot(h["val_loss"], linestyle="--", label=f"{loss_name} val")
    plt.title("Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend(fontsize=8)

    plt.subplot(1, 3, 2)
    for loss_name, h in all_histories.items():
        plt.plot(h["mae"], label=f"{loss_name} train")
        plt.plot(h["val_mae"], linestyle="--", label=f"{loss_name} val")
    plt.title("MAE")
    plt.xlabel("Epoch")
    plt.ylabel("MAE")
    plt.legend(fontsize=8)

    plt.subplot(1, 3, 3)
    for loss_name, h in all_histories.items():
        plt.plot(h["mape"], label=f"{loss_name} train")
        plt.plot(h["val_mape"], linestyle="--", label=f"{loss_name} val")
    plt.title("MAPE")
    plt.xlabel("Epoch")
    plt.ylabel("MAPE (%)")
    plt.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig("loss_comparison_history.png", dpi=150)
    plt.close()


def main():
    set_seed(42)
    X_train, y_train, X_val, y_val, X_test, y_test, _ = load_data("processed_data")

    loss_setups = {
        "MSE": "mse",
        "MAE": "mae",
        "Huber": tf.keras.losses.Huber(),
    }

    all_histories = {}
    all_metrics = []

    for loss_name, loss_fn in loss_setups.items():
        history, metrics = run_single_experiment(
            loss_name, loss_fn, X_train, y_train, X_val, y_val, X_test, y_test
        )
        all_histories[loss_name] = history
        all_metrics.append(metrics)

    df = pd.DataFrame(all_metrics).sort_values(by="best_val_loss", ascending=True)
    df.to_csv("loss_comparison_results.csv", index=False, encoding="utf-8-sig")
    with open("loss_comparison_results.json", "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, ensure_ascii=False, indent=2)

    plot_histories(all_histories)

    print("\n===== Loss Function Comparison (sorted by best_val_loss) =====")
    print(df.to_string(index=False))
    print("\nSaved files:")
    print("- loss_comparison_results.csv")
    print("- loss_comparison_results.json")
    print("- loss_comparison_history.png")


if __name__ == "__main__":
    main()
