import math
import random
import numpy as np
import matplotlib.pyplot as plt

# 可调整参数
MAX_DISTANCE = 2.0       # 最大距离 (米)
MIN_DISTANCE = 0.16      # 最小距离 (米)
MEAN_SPEED = 1.2         # 平均速度 (米/秒)
SPEED_STD = 0.4          # 速度标准差 (米/秒)
MIN_SPEED = 0.8          # 最小速度 (米/秒)
MAX_SPEED = 2            # 最大速度 (米/秒)
DIRECTION_CHANGE_PROB = 20 # 方向变化概率 (次/秒)
DIRECTION_CHANGE_STD = 0.6 # 角度变化标准差 (弧度)
DETECTION_INTERVAL = 0.1 # 探测间隔 (秒)
NUM_GROUPS = 1           # 数据组数
TIME_STEPS = 30          # 每组时间步数


    
class Ball:
    def __init__(self):
        self.pos = self._random_position()
        self.velocity = self._random_velocity()
        
    def _random_position(self):
        angle = random.uniform(0, 2 * math.pi)
        distance = random.uniform(MIN_DISTANCE * 1.1, MAX_DISTANCE * 0.9)
        return np.array([distance * math.cos(angle), distance * math.sin(angle)])
    
    def _random_velocity(self):
        speed = self._get_normal_speed()
        angle = random.uniform(0, 2 * math.pi)
        return np.array([speed * math.cos(angle), speed * math.sin(angle)])
    
    def _get_normal_speed(self):
        while True:
            speed = random.gauss(MEAN_SPEED, SPEED_STD)
            if MIN_SPEED <= speed <= MAX_SPEED:
                return speed
    
    def update(self, dt):
        # 有概率改变方向和速度
        if random.random() < DIRECTION_CHANGE_PROB * dt:
            self._change_velocity()
        
        self.pos += self.velocity * dt
        self._handle_collisions()
    
    def _change_velocity(self):
        # 改变方向
        current_angle = math.atan2(self.velocity[1], self.velocity[0])
        angle_change = random.gauss(0, DIRECTION_CHANGE_STD)
        new_angle = current_angle + angle_change
        
        # 改变速度大小（保持正态分布）
        new_speed = self._get_normal_speed()
        
        self.velocity = np.array([new_speed * math.cos(new_angle), 
                                new_speed * math.sin(new_angle)])
    '''
    def _handle_collisions(self):
        distance = np.linalg.norm(self.pos)
        if distance > MAX_DISTANCE or distance < MIN_DISTANCE:
            normal = self.pos / distance if distance > MAX_DISTANCE else -self.pos / distance
            self.velocity = self.velocity - 2 * np.dot(self.velocity, normal) * normal
            boundary_dist = MAX_DISTANCE if distance > MAX_DISTANCE else MIN_DISTANCE
            self.pos = boundary_dist * normal * 0.999
    '''
    def _handle_collisions(self):
        distance = np.linalg.norm(self.pos)
        if distance > MAX_DISTANCE or distance < MIN_DISTANCE:
            # 计算法向量
            if distance > MAX_DISTANCE:
                normal = self.pos / distance  # 外圈法向量（向外）
                boundary_dist = MAX_DISTANCE
                pos_scale = 0.999  # 外圈向内调整
            else:
                normal = -self.pos / distance  # 内圈法向量（向外）
                boundary_dist = MIN_DISTANCE
                pos_scale = 1.001  # 内圈向外调整
            
            # 速度反射
            self.velocity -= 2 * np.dot(self.velocity, normal) * normal
            
            # 位置修正
            if distance > MAX_DISTANCE:
                self.pos = boundary_dist * normal * pos_scale
            else:
                self.pos = boundary_dist * -normal * pos_scale

    def get_clock_direction(self):
        angle = (math.pi/2 - math.atan2(self.pos[1], self.pos[0])) % (2*math.pi)
        return int(round(angle / (math.pi/6))) % 12 or 12
    
    def get_relative_angle(self):
        return math.degrees(math.atan2(self.pos[1], self.pos[0])) % 360
    
    def get_speed(self):
        return np.linalg.norm(self.velocity)
    
    def get_velocity_direction(self):
        return math.degrees(math.atan2(self.velocity[1], self.velocity[0])) % 360





def visualize_ball_trajectory(positions, velocities, steps=50, interval=0.1):
    """
    可视化球的运动轨迹
    :param positions: 位置列表
    :param velocities: 速度列表
    :param steps: 总步数
    :param interval: 测量间隔(秒)
    """
    # 转换为数组
    positions = np.array(positions)
    x = positions[:, 0]
    y = positions[:, 1]
    
    # 创建图形
    plt.figure(figsize=(10, 10))
    ax = plt.subplot(111, aspect='equal')
    
    # 绘制边界
    circle_out = plt.Circle((0, 0), MAX_DISTANCE, color='r', fill=False, linestyle='--', linewidth=1)
    circle_in = plt.Circle((0, 0), MIN_DISTANCE, color='b', fill=False, linestyle='--', linewidth=1)
    ax.add_artist(circle_out)
    ax.add_artist(circle_in)
    
    # 绘制轨迹
    plt.plot(x, y, 'g-', linewidth=1, alpha=0.5, label='trajectory')
    plt.scatter(x, y, c=range(len(positions)), cmap='viridis', s=20, label='position')
    
    # 标记起点和终点
    plt.scatter(positions[0, 0], positions[0, 1], c='green', s=100, marker='o', label='start')
    plt.scatter(positions[-1, 0], positions[-1, 1], c='red', s=100, marker='x', label='end')
    
    # 添加速度矢量
    for i in range(0, len(positions), max(1, len(positions)//10)):
        dx = velocities[i][0] * 0.2
        dy = velocities[i][1] * 0.2
        plt.arrow(x[i], y[i], dx, dy, head_width=0.05, head_length=0.1, fc='blue', ec='blue')
    
    # 设置图形属性
    plt.title(f'motion (interval={interval}s, steps={steps})')
    plt.xlabel('X-coordinate (m)')
    plt.ylabel('Y-coordinate (m)')
    plt.grid(True)
    plt.legend()
    plt.colorbar(label='timestep')
    
    # 设置坐标轴范围
    limit = MAX_DISTANCE * 1.1
    plt.xlim(-limit, limit)
    plt.ylim(-limit, limit)
    
    plt.show()









def generate_data():
    """生成并打印模拟数据"""
    print(f"开始生成 {NUM_GROUPS} 组数据，每组 {TIME_STEPS} 步...\n")
    print(f"速度参数: 均值={MEAN_SPEED}m/s, 标准差={SPEED_STD}m/s, 范围=[{MIN_SPEED},{MAX_SPEED}]m/s\n")
    
    for group in range(NUM_GROUPS):
        ball = Ball()
        print(f"\n=== 第 {group+1}/{NUM_GROUPS} 组模拟 ===")
        print("时间(s) | 时间步 | X坐标(m) | Y坐标(m) | 速度(m/s) | 速度方向(°) | 时钟方向 | 相对角度(°)")
        print("-" * 110)
        
        speed_history = []
        positions = []  # 存储位置用于可视化
        velocities = []  # 存储速度用于可视化
        
        for step in range(TIME_STEPS):
            current_time = step * DETECTION_INTERVAL
            ball.update(DETECTION_INTERVAL)
            positions.append(np.copy(ball.pos))  # 保存位置
            velocities.append(np.copy(ball.velocity))  # 保存速度
            
            # 获取所有变量
            x, y = ball.pos
            speed = ball.get_speed()
            speed_history.append(speed)
            vel_dir = ball.get_velocity_direction()
            clock_dir = ball.get_clock_direction()
            rel_angle = ball.get_relative_angle()
            
            # 打印当前时间步数据
            print(f"{current_time:6.1f} | {step+1:4}  | {x:7.2f} | {y:7.2f} | {speed:8.2f} | {vel_dir:10.2f}° | {clock_dir:8} | {rel_angle:9.2f}°")
        
        # 打印本组速度统计信息
        avg_speed = np.mean(speed_history)
        std_speed = np.std(speed_history)
        print(f"\n本组速度统计: 平均={avg_speed:.2f}m/s, 标准差={std_speed:.2f}m/s, "
              f"最小值={min(speed_history):.2f}m/s, 最大值={max(speed_history):.2f}m/s")
        
        # 可视化这一组的轨迹
        visualize_ball_trajectory(positions, velocities, TIME_STEPS, DETECTION_INTERVAL)

if __name__ == "__main__":
    generate_data()