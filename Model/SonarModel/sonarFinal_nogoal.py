import random
import time
import math
import numpy as np

# 场地尺寸（长边与 y 轴平行，短边与 x 轴平行）
field_width = 182  # cm (短边，x 轴方向)
field_height = 243  # cm (长边，y 轴方向)

# 边界距离（可调整）
boundary_distance = 7  # cm

# 机器人速度 (1m/s = 100cm/s)
robot_speed = random.uniform(10,45)  # cm/s

# 超声波探测角度
ultrasonic_angle = 30  # 度

#超声波一次探测间隔
ultrasonic_interval = 0.02 # 秒

#机器自身半径
robot_radius = 4.2 # cm


# 干扰物体
class Obstacle:
    def __init__(self):
        self.radius = 5  # cm
        self.x = random.uniform(boundary_distance + self.radius, field_width - boundary_distance - self.radius)
        self.y = random.uniform(boundary_distance + self.radius, field_height - boundary_distance - self.radius)
        self.angle = random.uniform(0, 360)  # 初始运动方向
        self.speed = random.uniform(5,20)  # cm/s

    def move(self):
        # 更新位置
        delta_x = self.speed * ultrasonic_interval * math.cos(math.radians(self.angle))
        delta_y = self.speed * ultrasonic_interval * math.sin(math.radians(self.angle))
        self.x += delta_x + np.random.normal(loc=0.0, scale=1, size=None)
        self.y += delta_y + np.random.normal(loc=0.0, scale=1, size=None)

        # 确保物体在场地内
        self.x = max(boundary_distance + self.radius, min(self.x, field_width - boundary_distance - self.radius))
        self.y = max(boundary_distance + self.radius, min(self.y, field_height - boundary_distance - self.radius))

        # 随机改变方向
        if random.random() < 0.8:  # 80% 的概率改变方向
            self.angle = random.uniform(0, 360)
        if random.random() < 0.8:
            self.speed = random.uniform(5,20)


obstacles = [Obstacle() for _ in range(3)]

goal = 1.6
goal_pos = [[61,238.4],[121,238.4],[61,4.6],[121,4.6]]
compen = 2.3

nogoal = 40
# 模拟超声波探测
def get_ultrasonic_distance(x, y, angle):
    distance = float('inf')  # 初始化为无穷大

    # 检查与场地边界的距离
    if angle == 0:
        distance = min(distance, field_width - x)
    elif angle == 90:
        if(61 <= x and x <= 121):
            if(nogoal+goal <= y and y <= field_height-nogoal-goal):
                distance = min(distance, field_height - y - goal)
            else:
                distance = min(distance, field_height - y)
        else:
            distance = min(distance, field_height - y)
    elif angle == 180:
        distance = min(distance, x)
    else:
        if(61 <= x and x <= 121):
            if(nogoal+goal <= y and y <= field_height-nogoal-goal):
                distance = min(distance, y - goal)
            else:
                distance = min(distance, y)
        else:
            distance = min(distance, y)
    
    # # 检查与干扰物体的距离
    for obstacle in obstacles:
        # 计算机器人与干扰物体中心的连线方向
        dx = obstacle.x - x
        dy = obstacle.y - y
        dist_to_obstacle = math.hypot(dx, dy)
        angle_to_obstacle = (math.degrees(math.atan2(dy, dx)) + 360) % 360
        # 检查干扰物体是否在超声波探测范围内
        angle_diff = abs(angle_to_obstacle - angle)
        
        if angle_diff <= ultrasonic_angle / 2:
            # 计算机器人与干扰物体边缘的距离
            distance = min(distance, dist_to_obstacle - obstacle.radius)
    
    return distance


# 模拟机器人运动并生成 .npy 文件
def simulate_robot():
    time_steps = 18  # 每个样本的时间步数
    samples_ultrasonic = []  # 存储超声波数据
    samples_position = []  # 存储机器人坐标数据

    while len(samples_ultrasonic) < 500000:  # 生成 10 个样本
        # 重新初始化机器人位置
        robot_x = random.uniform(boundary_distance + robot_radius, field_width - boundary_distance - robot_radius)  # 距离边界至少 boundary_distance
        robot_y = random.uniform(boundary_distance + robot_radius, field_height - boundary_distance - robot_radius)  # 距离边界至少 boundary_distance
        robot_angle = random.uniform(0,360)  # 90度表示面向 y 轴正方向
        robot_speed = random.uniform(10,45)

        # 重新初始化障碍物
        obstacles = [Obstacle() for _ in range(3)]

        sample_ultrasonic = []  # 存储当前样本的超声波数据
        sample_position = []  # 存储当前样本的机器人坐标数据
        for _ in range(time_steps):
            # 获取四个超声波的数据（前、左、右、后）
            front_distance = get_ultrasonic_distance(robot_x, robot_y + robot_radius, 90) + np.random.normal(loc=0.0, scale=2, size=None)
            left_distance = get_ultrasonic_distance(robot_x - robot_radius, robot_y, 180) + np.random.normal(loc=0.0, scale=2, size=None)
            right_distance = get_ultrasonic_distance(robot_x + robot_radius, robot_y, 0) + np.random.normal(loc=0.0, scale=2, size=None)
            back_distance = get_ultrasonic_distance(robot_x, robot_y - robot_radius, 270) + np.random.normal(loc=0.0, scale=2, size=None)

            # 计算机器人下一步的位置
            if random.random() < 0.8: robot_angle = random.uniform(0,360)
            if random.random() < 0.8: robot_speed = random.uniform(10,45)
            
            delta_x = robot_speed * ultrasonic_interval * math.cos(math.radians(robot_angle))
            delta_y = robot_speed * ultrasonic_interval * math.sin(math.radians(robot_angle))
            robot_x += delta_x + np.random.normal(loc=0.0, scale=2, size=None)
            robot_y += delta_y + np.random.normal(loc=0.0, scale=2, size=None)
            
            # 确保机器人在场地内
            robot_x = max(boundary_distance + robot_radius, min(robot_x, field_width - boundary_distance - robot_radius))
            robot_y = max(boundary_distance + robot_radius, min(robot_y, field_height - boundary_distance - robot_radius))

            # 更新干扰物体的位置
            for obstacle in obstacles:
                obstacle.move()


            # 将超声波数据和机器人坐标分别存储
            #sample_ultrasonic.append([front_distance, left_distance, right_distance, back_distance, robot_angle, robot_speed, ultrasonic_interval, 
            #robot_speed * ultrasonic_interval * math.cos(math.radians(robot_angle)), robot_speed * ultrasonic_interval * math.sin(math.radians(robot_angle))])
            sample_ultrasonic.append([front_distance, left_distance, right_distance, back_distance,
            robot_speed * ultrasonic_interval * math.cos(math.radians(robot_angle)), robot_speed * ultrasonic_interval * math.sin(math.radians(robot_angle))])

            sample_position.append([robot_x, robot_y])

        # 将当前样本添加到样本列表中
        samples_ultrasonic.append(sample_ultrasonic)
        samples_position.append(sample_position)
        print(len(samples_ultrasonic))

    # 将数据保存为 .npy 文件
    ultrasonic_data = np.array(samples_ultrasonic, dtype=np.float32)
    position_data = np.array(samples_position, dtype=np.float32)
    print(ultrasonic_data)
    print(position_data)
    np.save("ultrasonic_data.npy", ultrasonic_data)
    np.save("position_data.npy", position_data)

    print("Simulated data has been saved to 'ultrasonic_data.npy' and 'position_data.npy'.")




# 开始模拟
simulate_robot()
#print(get_ultrasonic_distance(73.3,211.8,0))