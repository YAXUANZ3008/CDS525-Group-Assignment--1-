import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import joblib
import os

# 1. 文件路径
input_path = "AirQualityUCI.csv"
output_dir = "processed_data"
os.makedirs(output_dir, exist_ok=True)

# 2. 读取 CSV
df = pd.read_csv(input_path, sep=';', decimal=',')

print("原始数据形状:", df.shape)

# 3. 删除空列和全空行
df = df.drop(columns=["Unnamed: 15", "Unnamed: 16"], errors="ignore")
df = df.dropna(how="all")

print("删除空列空行后形状:", df.shape)

# 4. 合并日期和时间
df["DateTime"] = pd.to_datetime(
    df["Date"] + " " + df["Time"].str.replace(".", ":", regex=False),
    format="%d/%m/%Y %H:%M:%S",
    errors="coerce"
)

df = df.drop(columns=["Date", "Time"])
df = df.dropna(subset=["DateTime"])
df = df.sort_values("DateTime").reset_index(drop=True)

print("时间处理后形状:", df.shape)

# 5. 把 -200 替换成 NaN
numeric_cols = df.columns.drop("DateTime")
for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")
    df[col] = df[col].replace(-200, np.nan)

print("\n各列缺失比例：")
print(df.isna().mean().sort_values(ascending=False))

# 6. 删除高缺失列
missing_ratio = df.isna().mean()
drop_cols = missing_ratio[missing_ratio > 0.5].index.tolist()

if "DateTime" in drop_cols:
    drop_cols.remove("DateTime")

df = df.drop(columns=drop_cols)

print("\n删除的高缺失列:", drop_cols)
print("当前剩余列:", df.columns.tolist())

# 7. 缺失值填补
df = df.set_index("DateTime")
df = df.interpolate(method="time").ffill().bfill()

print("\n缺失值处理后：")
print(df.isna().sum())

# 8. 设置目标列和特征列
target_cols = ["CO(GT)", "C6H6(GT)", "NOx(GT)", "NO2(GT)"]

feature_cols = [
    "CO(GT)",
    "PT08.S1(CO)",
    "C6H6(GT)",
    "PT08.S2(NMHC)",
    "NOx(GT)",
    "PT08.S3(NOx)",
    "NO2(GT)",
    "PT08.S4(NO2)",
    "PT08.S5(O3)",
    "T",
    "RH",
    "AH"
]

X = df[feature_cols].copy()
y = df[target_cols].copy()

# 9. 按时间划分数据集
n = len(df)
train_end = int(n * 0.7)
val_end = int(n * 0.85)

X_train_raw = X.iloc[:train_end]
X_val_raw = X.iloc[train_end:val_end]
X_test_raw = X.iloc[val_end:]

y_train_raw = y.iloc[:train_end]
y_val_raw = y.iloc[train_end:val_end]
y_test_raw = y.iloc[val_end:]

print("\n划分结果：")
print("X_train_raw:", X_train_raw.shape)
print("X_val_raw  :", X_val_raw.shape)
print("X_test_raw :", X_test_raw.shape)
print("y_train_raw:", y_train_raw.shape)
print("y_val_raw  :", y_val_raw.shape)
print("y_test_raw :", y_test_raw.shape)

# 10. 归一化
feature_scaler = MinMaxScaler()
target_scaler = MinMaxScaler()

X_train_scaled = feature_scaler.fit_transform(X_train_raw)
X_val_scaled = feature_scaler.transform(X_val_raw)
X_test_scaled = feature_scaler.transform(X_test_raw)

y_train_scaled = target_scaler.fit_transform(y_train_raw)
y_val_scaled = target_scaler.transform(y_val_raw)
y_test_scaled = target_scaler.transform(y_test_raw)

# 11. 构建滑动窗口
look_back = 24

def create_sequences(X_data, y_data, look_back=24):
    X_seq, y_seq = [], []
    for i in range(len(X_data) - look_back):
        X_seq.append(X_data[i:i+look_back])
        y_seq.append(y_data[i+look_back])
    return np.array(X_seq), np.array(y_seq)

X_train, y_train = create_sequences(X_train_scaled, y_train_scaled, look_back)
X_val, y_val = create_sequences(X_val_scaled, y_val_scaled, look_back)
X_test, y_test = create_sequences(X_test_scaled, y_test_scaled, look_back)

print("\n滑动窗口后：")
print("X_train:", X_train.shape)
print("y_train:", y_train.shape)
print("X_val  :", X_val.shape)
print("y_val  :", y_val.shape)
print("X_test :", X_test.shape)
print("y_test :", y_test.shape)

# 12. 保存结果
np.save(os.path.join(output_dir, "X_train.npy"), X_train)
np.save(os.path.join(output_dir, "y_train.npy"), y_train)
np.save(os.path.join(output_dir, "X_val.npy"), X_val)
np.save(os.path.join(output_dir, "y_val.npy"), y_val)
np.save(os.path.join(output_dir, "X_test.npy"), X_test)
np.save(os.path.join(output_dir, "y_test.npy"), y_test)

joblib.dump(feature_scaler, os.path.join(output_dir, "feature_scaler.pkl"))
joblib.dump(target_scaler, os.path.join(output_dir, "target_scaler.pkl"))

df.to_csv(os.path.join(output_dir, "cleaned_airquality.csv"))

with open(os.path.join(output_dir, "preprocessing_notes.txt"), "w", encoding="utf-8") as f:
    f.write("Task: Multivariate multi-output time series forecasting\n")
    f.write(f"Target columns: {target_cols}\n")
    f.write(f"Feature columns: {feature_cols}\n")
    f.write(f"Look back window: {look_back}\n")
    f.write("Split ratio: train=70%, val=15%, test=15%\n")
    f.write(f"X_train shape: {X_train.shape}\n")
    f.write(f"y_train shape: {y_train.shape}\n")
    f.write(f"X_val shape: {X_val.shape}\n")
    f.write(f"y_val shape: {y_val.shape}\n")
    f.write(f"X_test shape: {X_test.shape}\n")
    f.write(f"y_test shape: {y_test.shape}\n")

print("\n预处理完成，文件已保存到 processed_data/")