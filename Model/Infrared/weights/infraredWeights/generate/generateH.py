import numpy as np

# 定义权重文件名（假设有5个权重文件）
weight_files = [f"lstm_weight_{i}.npy" for i in range(5)]

# 生成 C 语言头文件
with open("lstm_weights.h", "w") as f:
    f.write("#ifndef LSTM_WEIGHTS_H\n")
    f.write("#define LSTM_WEIGHTS_H\n\n")
    f.write("#include <stdint.h>\n\n")

    for i, weight_file in enumerate(weight_files):
        # 加载 .npy 文件
        weight = np.load(weight_file)
        
        # 写入权重数据
        f.write(f"// Weight {i}, shape: {weight.shape}\n")
        f.write(f"const double weight_{i}[] = {{\n")
        
        # 将权重数据展平并写入
        flattened_weight = weight.flatten()
        for j, val in enumerate(flattened_weight):
            if j != 0:
                f.write(", ")
            if (j + 1) % 5 == 0:  # 每5个元素换行，提高可读性
                f.write("\n    ")
            f.write(f"{val:.8f}")  # 保留8位小数
        
        f.write("\n};\n\n")

    f.write("#endif // LSTM_WEIGHTS_H\n")

print("LSTM 权重已成功导出到 lstm_weights.h")