import numpy as np
import os
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Bidirectional
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
import matplotlib.pyplot as plt
import joblib

"""
成员B的工作：模型设计、训练和评估

该脚本负责：
1. 加载成员A预处理的数据
2. 设计和构建深度学习模型
3. 训练模型并优化超参数
4. 评估模型性能
5. 保存训练好的模型
6. 可视化训练过程和预测结果
"""

# 1. Load data
data_dir = "processed_data"

X_train = np.load(os.path.join(data_dir, "X_train.npy"))
y_train = np.load(os.path.join(data_dir, "y_train.npy"))
X_val = np.load(os.path.join(data_dir, "X_val.npy"))
y_val = np.load(os.path.join(data_dir, "y_val.npy"))
X_test = np.load(os.path.join(data_dir, "X_test.npy"))
y_test = np.load(os.path.join(data_dir, "y_test.npy"))

feature_scaler = joblib.load(os.path.join(data_dir, "feature_scaler.pkl"))
target_scaler = joblib.load(os.path.join(data_dir, "target_scaler.pkl"))

print("Data loading completed:")
print(f"X_train shape: {X_train.shape}")
print(f"y_train shape: {y_train.shape}")
print(f"X_val shape: {X_val.shape}")
print(f"y_val shape: {y_val.shape}")
print(f"X_test shape: {X_test.shape}")
print(f"y_test shape: {y_test.shape}")

# 2. Model design
def create_model(input_shape, output_shape):
    model = Sequential([
        # Bidirectional LSTM layer to capture bidirectional time dependencies
        Bidirectional(LSTM(64, return_sequences=True), input_shape=input_shape),
        Dropout(0.2),
        
        # Second LSTM layer
        LSTM(32, return_sequences=False),
        Dropout(0.2),
        
        # Fully connected layer
        Dense(64, activation='relu'),
        Dropout(0.2),
        
        # Output layer, predicting 4 target variables
        Dense(output_shape, activation='linear')
    ])
    
    model.compile(
        optimizer='adam',
        loss='mse',
        metrics=['mae', 'mape']
    )
    
    return model

# 3. Get input and output shapes
input_shape = X_train.shape[1:]
output_shape = y_train.shape[1]

print(f"\nModel input shape: {input_shape}")
print(f"Model output shape: {output_shape}")

# 4. Create model
model = create_model(input_shape, output_shape)
model.summary()

# 5. Set up callbacks
callbacks = [
    EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
    ModelCheckpoint('best_model.h5', monitor='val_loss', save_best_only=True),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-5)
]

# 6. Model training
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=100,
    batch_size=32,
    callbacks=callbacks
)

# 7. Model evaluation
test_loss, test_mae, test_mape = model.evaluate(X_test, y_test)
print(f"\nTest set evaluation results:")
print(f"Loss: {test_loss:.4f}")
print(f"MAE: {test_mae:.4f}")
print(f"MAPE: {test_mape:.4f}")

# 8. Save model
model.save('final_model.h5')
print("\nModel saved as 'final_model.h5'")

# 9. Visualize training process
def plot_training_history(history):
    plt.figure(figsize=(12, 6))
    
    # Plot loss curve
    plt.subplot(1, 3, 1)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    
    # Plot MAE curve
    plt.subplot(1, 3, 2)
    plt.plot(history.history['mae'], label='Training MAE')
    plt.plot(history.history['val_mae'], label='Validation MAE')
    plt.title('MAE')
    plt.xlabel('Epochs')
    plt.ylabel('MAE')
    plt.legend()
    
    # Plot MAPE curve
    plt.subplot(1, 3, 3)
    plt.plot(history.history['mape'], label='Training MAPE')
    plt.plot(history.history['val_mape'], label='Validation MAPE')
    plt.title('MAPE')
    plt.xlabel('Epochs')
    plt.ylabel('MAPE (%)')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('training_history.png')
    plt.show()

plot_training_history(history)

# 10. Model prediction example
def predict_example(model, X_test, y_test, target_scaler, n_samples=5):
    # Randomly select several samples for prediction
    indices = np.random.choice(len(X_test), n_samples, replace=False)
    
    for i in indices:
        # Prediction
        X_sample = X_test[i:i+1]
        y_true = y_test[i]
        y_pred = model.predict(X_sample)[0]
        
        # Inverse normalization
        y_true_original = target_scaler.inverse_transform([y_true])[0]
        y_pred_original = target_scaler.inverse_transform([y_pred])[0]
        
        print(f"\nSample {i}:")
        print(f"True values: {y_true_original}")
        print(f"Predicted values: {y_pred_original}")
        print(f"Error: {abs(y_true_original - y_pred_original)}")

predict_example(model, X_test, y_test, target_scaler)
