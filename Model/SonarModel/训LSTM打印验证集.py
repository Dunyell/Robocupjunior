import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.callbacks import EarlyStopping, Callback  # 导入早停法回调和回调基类
from sklearn.model_selection import train_test_split  # 导入数据集划分函数

# 自定义回调函数：每个 epoch 从验证集中抽取一个样本并输出相关信息
class SampleValidationCallback(Callback):
    def __init__(self, X_val, y_val):
        super().__init__()
        self.X_val = X_val  # 验证集输入
        self.y_val = y_val  # 验证集目标值

    def on_epoch_end(self, epoch, logs=None):
        # 随机选择一个样本
        sample_index = np.random.randint(0, len(self.X_val))
        sample_input = self.X_val[sample_index]
        sample_target = self.y_val[sample_index]

        # 使用模型预测
        sample_output = self.model.predict(sample_input[np.newaxis, ...])[0]

        # 计算该样本的损失
        sample_loss = self.model.evaluate(sample_input[np.newaxis, ...], sample_target[np.newaxis, ...], verbose=0)

        # 打印信息
        print(f"\nEpoch {epoch + 1} - 验证集样本信息：")
        print(f"输入数据:\n{sample_input}")
        print(f"模型输出:\n{sample_output}")
        print(f"目标值:\n{sample_target}")
        print(f"样本损失: {sample_loss}\n")

# 创建早停法回调
class CustomEarlyStopping(EarlyStopping):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.best_epoch = 0  # 记录最佳 epoch

    def on_epoch_end(self, epoch, logs=None):
        super().on_epoch_end(epoch, logs)
        if self.restore_best_weights and self.stopped_epoch > 0:
            self.best_epoch = self.best_epoch  # 记录最佳 epoch

# 加载数据
X_train = np.load("ultrasonic_data.npy")  # 加载超声波数据
y_train = np.load("position_data.npy")    # 加载机器人坐标数据
print(X_train)
print(y_train)

# 划分训练集和验证集（70% 训练，30% 验证）
X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.3, random_state=42)

# 定义 LSTM 模型
model = keras.Sequential()
model.add(layers.LSTM(50, return_sequences=True, input_shape=(18, 6)))  # 时间步数=18，特征数=9，隐藏单元数=30
model.add(layers.TimeDistributed(layers.Dense(2)))  # 每个时间步输出 2 个数

# 编译模型
model.compile(optimizer='adam', loss='mse')

# 打印模型结构
model.summary()

# 创建早停法回调实例
early_stopping_callback = CustomEarlyStopping(
    monitor='val_loss',  # 监控验证集 Loss
    patience=8,         # 允许 Loss 不下降的 Epoch 数
    restore_best_weights=True  # 恢复最佳权重
)

# 创建自定义回调实例
sample_validation_callback = SampleValidationCallback(X_val, y_val)

# 训练模型
history = model.fit(
    X_train, y_train,
    epochs=60,
    validation_data=(X_val, y_val),  # 使用验证集
    verbose=1,
    callbacks=[early_stopping_callback, sample_validation_callback]  # 使用早停法回调和自定义回调
)

# 输出最佳 epoch 和对应的损失
best_epoch = early_stopping_callback.best_epoch
best_train_loss = history.history['loss'][best_epoch]
best_val_loss = history.history['val_loss'][best_epoch]

print(f"\n最佳 epoch: {best_epoch + 1}")
print(f"训练集损失: {best_train_loss}")
print(f"验证集损失: {best_val_loss}")

# 导出模型参数
weights = model.get_weights()
for i, weight in enumerate(weights):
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