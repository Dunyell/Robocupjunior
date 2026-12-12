import math
import random
import numpy as np

# 可调整参数
MAX_DISTANCE = 2.0       # 最大距离 (米)
MIN_DISTANCE = 0.16      # 最小距离 (米)
MEAN_SPEED = 1.5         # 平均速度 (米/秒)
SPEED_STD = 0.3          # 速度标准差 (米/秒)
MIN_SPEED = 1.2          # 最小速度 (米/秒)
MAX_SPEED = 3            # 最大速度 (米/秒)
DIRECTION_CHANGE_PROB = 5 # 方向变化概率 (次/秒)
DIRECTION_CHANGE_STD = 1.3 # 角度变化标准差 (弧度)
DETECTION_INTERVAL = 0.1 # 探测间隔 (秒)
NUM_GROUPS = 1           # 数据组数
TIME_STEPS = 50          # 每组时间步数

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
    
    def _handle_collisions(self):
        distance = np.linalg.norm(self.pos)
        if distance > MAX_DISTANCE or distance < MIN_DISTANCE:
            normal = self.pos / distance if distance > MAX_DISTANCE else -self.pos / distance
            self.velocity = self.velocity - 2 * np.dot(self.velocity, normal) * normal
            boundary_dist = MAX_DISTANCE if distance > MAX_DISTANCE else MIN_DISTANCE
            self.pos = boundary_dist * normal * 0.999
    
    def get_clock_direction(self):
        angle = (math.pi/2 - math.atan2(self.pos[1], self.pos[0])) % (2*math.pi)
        return int(round(angle / (math.pi/6))) % 12 or 12
    
    def get_relative_angle(self):
        return math.degrees(math.atan2(self.pos[1], self.pos[0])) % 360
    
    def get_speed(self):
        return np.linalg.norm(self.velocity)
    
    def get_velocity_direction(self):
        return math.degrees(math.atan2(self.velocity[1], self.velocity[0])) % 360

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
        
        for step in range(TIME_STEPS):
            current_time = step * DETECTION_INTERVAL
            ball.update(DETECTION_INTERVAL)
            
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

if __name__ == "__main__":
    generate_data()