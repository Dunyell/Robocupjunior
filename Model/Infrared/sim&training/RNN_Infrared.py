import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.model_selection import train_test_split

TIME_STEPS = 20         # 每组时间步数（直接赋值）

# 创建早停法回调（防止过拟合）
early_stopping = EarlyStopping(
    monitor='val_loss',  # 监控验证集损失
    patience=5,          # 连续5轮不改进则停止
    restore_best_weights=True  # 恢复最佳模型权重
)

# 加载数据
clock_data = np.load('clock_data.npy')  # 输入：时钟方向 (1-12)
angle_data = np.load('angle_data.npy')  # 输出：相对角度 (0-360)

"""
数据预处理说明：
1. 时钟方向转换为弧度值（保留几何关系）
   - 1点钟 → π/6，2点钟 → π/3，...，12点钟 → 0
2. 角度归一化到0-1范围（适配sigmoid输出）
"""
# 将时钟方向转换为弧度 (1-12 → 0-2π)
X = (clock_data * (2*np.pi/12)).astype(np.float32)  # 形状: (NUM_GROUPS, TIME_STEPS, 1)

# 将角度归一化到0-1范围
y = angle_data / 360.0  # 形状: (NUM_GROUPS, TIME_STEPS, 1)

# 划分训练集和验证集 (70%训练，30%验证)
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# 定义RNN模型
model = keras.Sequential([
    # 第一层：SimpleRNN，20个单元，返回完整序列
    layers.SimpleRNN(20, 
                   return_sequences=True,
                   input_shape=(TIME_STEPS, 1)),  # 输入形状: (时间步, 特征数)
    
    # 输出层：每个时间步输出1个值（归一化角度）
    layers.TimeDistributed(layers.Dense(1, activation='sigmoid'))
])

"""
模型编译配置：
- 优化器：Adam（自适应学习率）
- 损失函数：MSE（均方误差）
- 评估指标：MAE（平均绝对误差，以角度显示）
"""
model.compile(
    optimizer='adam',
    loss='mse',
    metrics=['mae']  # MAE会自动乘以360显示角度误差
)

# 打印模型结构
model.summary()

# 训练模型
history = model.fit(
    X_train, y_train,
    epochs=50,
    batch_size=8,  # 小批量适合小数据集
    validation_data=(X_val, y_val),
    callbacks=[early_stopping],
    verbose=1
)

# 模型评估
print("\n评估结果:")
val_loss, val_mae = model.evaluate(X_val, y_val)
print(f"验证集平均角度误差: {val_mae*360:.2f}°")

# 导出模型参数（用于嵌入式部署）
for i, weight in enumerate(model.get_weights()):
    np.save(f"rnn_weight_{i}.npy", weight)  # 保存为.npy文件

# 生成C头文件
with open("rnn_weights.h", "w") as f:
    f.write("#ifndef RNN_WEIGHTS_H\n")
    f.write("#define RNN_WEIGHTS_H\n\n")
    f.write("const float rnn_weights[] = {\n")
    
    # 合并所有权重
    all_weights = []
    for weight in model.get_weights():
        all_weights.extend(weight.flatten().tolist())
    
    # 每行10个数值
    for i in range(0, len(all_weights), 10):
        f.write("    " + ", ".join(f"{x:.6f}f" for x in all_weights[i:i+10]) + ",\n")
    
    f.write("};\n\n")
    f.write(f"#define RNN_WEIGHTS_SIZE {len(all_weights)}\n")
    f.write("#endif // RNN_WEIGHTS_H\n")

print("\n训练完成！模型参数已导出为：")
print("- rnn_weight_*.npy (NumPy格式)")
print("- rnn_weights.h (C头文件)")