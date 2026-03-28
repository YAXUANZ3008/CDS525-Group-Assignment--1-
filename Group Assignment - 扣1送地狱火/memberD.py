import os
import json
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Bidirectional
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.optimizers import Adam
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
    
    print("Data loading completed:")
    print(f"X_train shape: {X_train.shape}")
    print(f"y_train shape: {y_train.shape}")
    print(f"X_val shape: {X_val.shape}")
    print(f"y_val shape: {y_val.shape}")
    
    return X_train, y_train, X_val, y_val, X_test, y_test


def create_model(input_shape, output_shape, loss_fn, learning_rate):
    model = Sequential([
        Bidirectional(LSTM(64, return_sequences=True), input_shape=input_shape),
        Dropout(0.2),
        LSTM(32, return_sequences=False),
        Dropout(0.2),
        Dense(64, activation="relu"),
        Dropout(0.2),
        Dense(output_shape, activation="linear"),
    ])
    
    optimizer = Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss=loss_fn,
        metrics=["mae", "mape"],
    )
    return model


def run_single_experiment(loss_name, loss_fn, learning_rate, batch_size, 
                          X_train, y_train, X_val, y_val, X_test, y_test):
    input_shape = X_train.shape[1:]
    output_shape = y_train.shape[1]
    model = create_model(input_shape, output_shape, loss_fn, learning_rate)
    
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
    ]
    
    print(f"\n===== Start training: {loss_name}, LR={learning_rate}, BS={batch_size} =====")
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=100,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1,
    )
    
    test_loss, test_mae, test_mape = model.evaluate(X_test, y_test, verbose=0)
    best_val_loss = float(np.min(history.history["val_loss"]))
    best_val_mae = float(np.min(history.history["val_mae"]))
    best_val_mape = float(np.min(history.history["val_mape"]))
    
    metrics = {
        "loss_name": loss_name,
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "epochs_ran": len(history.history["loss"]),
        "best_val_loss": best_val_loss,
        "best_val_mae": best_val_mae,
        "best_val_mape": best_val_mape,
        "test_loss": float(test_loss),
        "test_mae": float(test_mae),
        "test_mape": float(test_mape),
    }
    print(f"===== Finished: {metrics} =====")
    return history.history, metrics


def plot_learning_rate_comparison(all_results_df, loss_name, output_dir):
    df = all_results_df[all_results_df["loss_name"] == loss_name]
    
    plt.figure(figsize=(14, 6))
    
    plt.subplot(1, 2, 1)
    for lr in sorted(df["learning_rate"].unique()):
        lr_data = df[df["learning_rate"] == lr]
        plt.plot(lr_data["batch_size"], lr_data["best_val_loss"], 
                marker='o', label=f'LR={lr}')
    plt.title(f'Val Loss vs Batch Size (Learning Rate Comparison) - {loss_name}')
    plt.xlabel('Batch Size')
    plt.ylabel('Validation Loss')
    plt.xscale('log', base=2)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    for lr in sorted(df["learning_rate"].unique()):
        lr_data = df[df["learning_rate"] == lr]
        plt.plot(lr_data["batch_size"], lr_data["test_mae"], 
                marker='o', label=f'LR={lr}')
    plt.title(f'Test MAE vs Batch Size (Learning Rate Comparison) - {loss_name}')
    plt.xlabel('Batch Size')
    plt.ylabel('Test MAE')
    plt.xscale('log', base=2)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'learning_rate_comparison_{loss_name}.png'), dpi=150)
    plt.close()


def plot_batch_size_comparison(all_results_df, loss_name, output_dir):
    df = all_results_df[all_results_df["loss_name"] == loss_name]
    
    plt.figure(figsize=(14, 6))
    
    plt.subplot(1, 2, 1)
    for bs in sorted(df["batch_size"].unique()):
        bs_data = df[df["batch_size"] == bs]
        plt.plot(bs_data["learning_rate"], bs_data["best_val_loss"], 
                marker='o', label=f'BS={bs}')
    plt.title(f'Val Loss vs Learning Rate (Batch Size Comparison) - {loss_name}')
    plt.xlabel('Learning Rate')
    plt.ylabel('Validation Loss')
    plt.xscale('log')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    for bs in sorted(df["batch_size"].unique()):
        bs_data = df[df["batch_size"] == bs]
        plt.plot(bs_data["learning_rate"], bs_data["test_mae"], 
                marker='o', label=f'BS={bs}')
    plt.title(f'Test MAE vs Learning Rate (Batch Size Comparison) - {loss_name}')
    plt.xlabel('Learning Rate')
    plt.ylabel('Test MAE')
    plt.xscale('log')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'batch_size_comparison_{loss_name}.png'), dpi=150)
    plt.close()


def plot_summary_comparison(all_results_df):
    pass


def main():
    set_seed(42)
    X_train, y_train, X_val, y_val, X_test, y_test = load_data("processed_data")
    
    # Create output directory
    output_dir = "memberD_result"
    os.makedirs(output_dir, exist_ok=True)
    
    loss_setups = {
        "Huber": tf.keras.losses.Huber(),
    }
    
    learning_rates = [0.1, 0.01, 0.001, 0.0001]
    batch_sizes = [8, 16, 32, 64, 128]
    
    all_metrics = []
    
    for loss_name, loss_fn in loss_setups.items():
        for lr in learning_rates:
            for bs in batch_sizes:
                _, metrics = run_single_experiment(
                    loss_name, loss_fn, lr, bs, 
                    X_train, y_train, X_val, y_val, X_test, y_test
                )
                all_metrics.append(metrics)
    
    df = pd.DataFrame(all_metrics)
    df.to_csv(os.path.join(output_dir, "hyperparameter_sensitivity_results.csv"), index=False, encoding="utf-8-sig")
    with open(os.path.join(output_dir, "hyperparameter_sensitivity_results.json"), "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, ensure_ascii=False, indent=2)
    
    for loss_name in loss_setups.keys():
        plot_learning_rate_comparison(df, loss_name, output_dir)
        plot_batch_size_comparison(df, loss_name, output_dir)
    
    print("\n===== Hyperparameter Sensitivity Analysis Results (Huber Loss) =====")
    loss_df = df
    best_idx = loss_df["best_val_loss"].idxmin()
    best_config = loss_df.loc[best_idx]
    print(f"\nBest configuration:")
    print(f"  Learning Rate: {best_config['learning_rate']}")
    print(f"  Batch Size: {int(best_config['batch_size'])}")
    print(f"  Val Loss: {best_config['best_val_loss']:.6f}")
    print(f"  Test MAE: {best_config['test_mae']:.6f}")
    print(f"  Test MAPE: {best_config['test_mape']:.6f}")
    
    print("\n\nSensitivity Analysis:")
    print(f"- Learning Rate Sensitivity:")
    for lr in sorted(learning_rates):
        lr_avg = loss_df[loss_df["learning_rate"] == lr]["best_val_loss"].mean()
        print(f"  LR={lr}: Average Val Loss = {lr_avg:.6f}")
    
    print(f"\n- Batch Size Sensitivity:")
    for bs in sorted(batch_sizes):
        bs_avg = loss_df[loss_df["batch_size"] == bs]["best_val_loss"].mean()
        print(f"  BS={bs}: Average Val Loss = {bs_avg:.6f}")
    
    print("\nSaved files:")
    print(f"- {os.path.join(output_dir, 'hyperparameter_sensitivity_results.csv')}")
    print(f"- {os.path.join(output_dir, 'hyperparameter_sensitivity_results.json')}")
    for loss_name in loss_setups.keys():
        print(f"- {os.path.join(output_dir, f'learning_rate_comparison_{loss_name}.png')}")
        print(f"- {os.path.join(output_dir, f'batch_size_comparison_{loss_name}.png')}")


if __name__ == "__main__":
    main()
