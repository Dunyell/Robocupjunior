import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.model_selection import train_test_split

# 自定义角度MSE指标
def angle_mse(y_true, y_pred):
    true_deg = y_true * 360
    pred_deg = y_pred * 360
    diff = tf.abs(true_deg - pred_deg)
    squared_diff = tf.square(tf.minimum(diff, 360 - diff))
    return tf.reduce_mean(squared_diff)

class BestEpochTracker(tf.keras.callbacks.Callback):
    def __init__(self):
        super().__init__()
        self.best_epoch = 0
        self.best_weights = None
    
    def on_epoch_end(self, epoch, logs=None):
        current_val_mse = logs.get('val_angle_mse')
        if not hasattr(self, 'best_val_mse') or current_val_mse < self.best_val_mse:
            self.best_val_mse = current_val_mse
            self.best_epoch = epoch + 1
            self.best_weights = self.model.get_weights()

class MSEMetricPrinter(tf.keras.callbacks.Callback):
    def __init__(self, X_sample, y_sample):
        super().__init__()
        self.X_sample = X_sample
        self.y_sample = y_sample
    
    def on_epoch_end(self, epoch, logs=None):
        train_mse = logs.get('angle_mse')
        val_mse = logs.get('val_angle_mse')
        print(f"Epoch {epoch+1} - 训练集MSE: {train_mse:.2f}°² - 验证集MSE: {val_mse:.2f}°²")
        
        # 抽取样本进行预测并显示
        sample_pred = self.model.predict(self.X_sample[np.newaxis, ...])[0]
        
        print("\n样本输入数据 (原始时钟数据):")
        print(np.round(self.X_sample * (12/(2*np.pi))))  # 转换回原始时钟值
        
        print("\n样本真实角度 (度):")
        print(np.round(self.y_sample * 360, 1))
        
        print("\n样本预测角度 (度):")
        print(np.round(sample_pred * 360, 1))
        print("-"*50)

# 主代码
TIME_STEPS = 30
early_stopping = EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True)
best_epoch_tracker = BestEpochTracker()

# 数据加载和预处理
clock_data = np.load('clock_data.npy')
angle_data = np.load('angle_data.npy')
X = (clock_data * (2*np.pi/12)).astype(np.float32)
y = angle_data / 360.0
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.3, random_state=42)

# 准备一个样本用于展示 (取验证集的第一个样本)
sample_idx = 0
X_sample = X_val[sample_idx]
y_sample = y_val[sample_idx]

# 模型构建
model = keras.Sequential([
    layers.LSTM(15, return_sequences=True, input_shape=(TIME_STEPS, 1)),
    layers.TimeDistributed(layers.Dense(1, activation='sigmoid'))
])

model.compile(
    optimizer='adam',
    loss='mse',
    metrics=[angle_mse]  # 只使用角度MSE作为指标
)

# 打印模型结构
model.summary()

# 训练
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
print(f"对应验证集角度MSE: {best_epoch_tracker.best_val_mse:.2f}°²")

# 导出模型参数（使用最佳权重）
model.set_weights(best_epoch_tracker.best_weights)
for i, weight in enumerate(model.get_weights()):
    np.save(f"lstm_weight_{i}.npy", weight)