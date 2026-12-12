import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.model_selection import train_test_split

# 修改后的MSE指标（直接比较向量）
def vector_mse(y_true, y_pred):
    return tf.reduce_mean(tf.square(y_true - y_pred))  # 直接计算向量分量的MSE

class BestEpochTracker(tf.keras.callbacks.Callback):
    def __init__(self):
        super().__init__()
        self.best_epoch = 0
        self.best_weights = None
    
    def on_epoch_end(self, epoch, logs=None):
        current_val_mse = logs.get('val_vector_mse')  # 注意这里改为val_vector_mse
        if not hasattr(self, 'best_val_mse') or current_val_mse < self.best_val_mse:
            self.best_val_mse = current_val_mse
            self.best_epoch = epoch + 1
            self.best_weights = self.model.get_weights()

class MSEMetricPrinter(tf.keras.callbacks.Callback):
    def __init__(self, X_sample, y_sample):
        super().__init__()
        self.X_sample = X_sample
        self.y_sample = y_sample  # 保持原始向量格式
    
    def on_epoch_end(self, epoch, logs=None):
        train_mse = logs.get('vector_mse')
        val_mse = logs.get('val_vector_mse')
        print(f"Epoch {epoch+1} - 训练集向量MSE: {train_mse:.4f} - 验证集向量MSE: {val_mse:.4f}")
        
        # 显示向量形式的输入输出
        sample_pred = self.model.predict(self.X_sample[np.newaxis, ...])[0]
        
        print("\n样本输入向量:")
        print(self.X_sample)
        
        print("\n样本真实输出向量:")
        print(self.y_sample)
        
        print("\n样本预测输出向量:")
        print(sample_pred)
        print("-"*50)

# 主代码（数据预处理部分保持不变）
TIME_STEPS = 800
early_stopping = EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True)
best_epoch_tracker = BestEpochTracker()

'''
# 数据加载和预处理（保持原向量化处理）
clock_data = np.load('clock_data.npy')
angle_data = np.load('angle_data.npy')

X = np.stack([
    np.sin(clock_data * (2*np.pi/12)),
    np.cos(clock_data * (2*np.pi/12))
], axis=-1).astype(np.float32)

y = np.stack([
    np.sin(angle_data * np.pi/180),
    np.cos(angle_data * np.pi/180)
], axis=-1).astype(np.float32)
'''
# 数据加载和预处理（修复版）
clock_data = np.load('clock_data.npy')
angle_data = np.load('angle_data.npy')

# 移除多余的维度（如果存在）
if len(clock_data.shape) == 3:
    clock_data = np.squeeze(clock_data, axis=-1)  # 从(...,1)变为(...)
if len(angle_data.shape) == 3:
    angle_data = np.squeeze(angle_data, axis=-1)

# 创建周期性编码
X = np.stack([
    np.sin(clock_data * (2*np.pi/12)),
    np.cos(clock_data * (2*np.pi/12))
], axis=-1).astype(np.float32)  # 形状(NUM_SAMPLES, TIME_STEPS, 2)

y = np.stack([
    np.sin(angle_data * np.pi/180),
    np.cos(angle_data * np.pi/180)
], axis=-1).astype(np.float32)  # 形状(NUM_SAMPLES, TIME_STEPS, 2)

# 检查最终形状
print("X shape:", X.shape)  # 应为(样本数, 30, 2)
print("y shape:", y.shape)  # 应为(样本数, 30, 2)


X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.3, random_state=42)

# 准备样本（保持向量格式）
sample_idx = 0
X_sample = X_val[sample_idx]
y_sample = y_val[sample_idx]

# 模型结构（保持原状）
model = keras.Sequential([
    layers.LSTM(10, return_sequences=True, input_shape=(TIME_STEPS, 2)),
    layers.TimeDistributed(layers.Dense(2, activation='tanh'))
])

# 编译时使用新的指标名称
model.compile(
    optimizer='adam',
    loss='mse',
    metrics=[vector_mse]  # 使用新的向量MSE指标
)

# 打印模型结构
model.summary()

# 训练（回调使用新指标名）
mse_printer = MSEMetricPrinter(X_sample, y_sample)
history = model.fit(
    X_train, y_train,
    epochs=60,
    validation_data=(X_val, y_val),
    callbacks=[early_stopping, best_epoch_tracker, mse_printer],
    verbose=1
)

# 最终输出
print(f"\n最佳epoch: {best_epoch_tracker.best_epoch}")
print(f"对应验证集向量MSE: {best_epoch_tracker.best_val_mse:.4f}")

# 导出模型参数
model.set_weights(best_epoch_tracker.best_weights)
weights = model.get_weights()
for i, weight in enumerate(model.get_weights()):
    np.save(f"lstm_weight_{i}.npy", weight)

# 生成 C 语言头文件
with open("lstm_weights.h", "w") as f:
    f.write("#ifndef LSTM_WEIGHTS_H\n")
    f.write("#define LSTM_WEIGHTS_H\n\n")
    f.write("#include <stdint.h>\n\n")

    for i, weight in enumerate(weights):
        f.write(f"// Weight {i}, shape: {weight.shape}\n")
        f.write(f"const double weight_{i}[] = {{\n")
        f.write(", ".join(map(str, weight.flatten())))
        f.write("\n};\n\n")

    f.write("#endif // LSTM_WEIGHTS_H\n")

print("训练完成，模型参数已保存！")