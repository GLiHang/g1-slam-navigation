#!/usr/bin/env python3
import rospy
import numpy as np
from nav_msgs.msg import OccupancyGrid, Path, Odometry
from geometry_msgs.msg import PoseStamped, Point, PoseWithCovarianceStamped
from tf.transformations import euler_from_quaternion
import heapq
import math
from scipy import ndimage
import os
import time
import csv
import tf2_ros
import geometry_msgs.msg

"""
A*全局规划：f(n)=g(n)+h(n)，h(n)为到终点的欧几里得距离。
open_set保存(f, g, node)，closed_set记录已扩展节点，came_from用于回溯。
邻居代价严格改善时更新g并重新入堆，出堆时跳过过期条目。
八邻域直行代价为1，对角代价为sqrt(2)，不允许穿越障碍物角点。
目标不可达时发布空Path，通知下游停车；成功时发布地图栅格中心坐标。
"""

class AStarPlanner:
    def __init__(self):
        # 初始化ROS节点
        rospy.init_node('astar_planner', anonymous=True)
        
        # 参数
        self.map_data = None
        self.inflated_map = None
        self.map_width = 0
        self.map_height = 0
        self.map_resolution = 0.05
        self.map_origin_x = 0
        self.map_origin_y = 0
        self.robot_radius = rospy.get_param('~robot_radius', 0.3)
        self.inflation_radius_m = max(
            self.robot_radius, rospy.get_param('~inflation_radius', 0.5))
        
        # 起点和终点
        self.start_x = 0
        self.start_y = 0
        self.goal_x = 0
        self.goal_y = 0
        self.start_set = False  # 添加标志，表示是否设置了起点
        self.is_planning = False  # 添加标志，表示是否正在规划路径  
        
        # 路径
        self.path = None
        
        # 添加TF缓存区和监听器，自动订阅TF相关话题，将收到的坐标变换信息存入self.tf_buffer。
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)
        
        # 保留现有的发布者
        self.path_pub = rospy.Publisher('/astar_path', Path, queue_size=1, latch=True)
        self.inflated_map_pub = rospy.Publisher('/inflated_map', OccupancyGrid, queue_size=1)
        
        # ROS订阅和发布
        # 订阅map_server发布的2d占据栅格导航地图
        self.map_sub = rospy.Subscriber('/map', OccupancyGrid, self.map_callback)
        # 订阅目标终点
        self.goal_sub = rospy.Subscriber('/move_base_simple/goal', PoseStamped, self.goal_callback)
        
        # 使用融合定位替代手动设置的初始位置
        self.odom_sub = rospy.Subscriber('/odometry/map', Odometry, self.odom_callback)
        
    def map_callback(self, data):
        """接收地图数据"""
        self.map_data = np.array(data.data).reshape((data.info.height, data.info.width))
        self.map_width = data.info.width
        self.map_height = data.info.height
        self.map_resolution = data.info.resolution
        self.map_origin_x = data.info.origin.position.x
        self.map_origin_y = data.info.origin.position.y
        
        # 创建膨胀地图
        self.create_inflated_map(data)
    
    def odom_callback(self, data):
        """从融合定位获取机器人当前位置作为起点"""
        if self.map_data is None:
            rospy.logwarn("尚未接收到地图数据，无法设置起始位置")
            return
            
        try:
            # 获取当前位置
            curr_x = data.pose.pose.position.x
            curr_y = data.pose.pose.position.y
            
            # 检查frame_id和child_frame_id并记录
            source_frame = data.header.frame_id
            child_frame = data.child_frame_id
            rospy.loginfo_throttle(1, f"接收到里程计消息，坐标系: {source_frame}->{child_frame}")
            
            # 将世界坐标转换为地图坐标
            start_x, start_y = self.world_to_map(curr_x, curr_y)
            self.start_x, self.start_y = start_x, start_y
            self.start_set = True
            
            # 打印当前位置，调试用
            rospy.loginfo_throttle(1, f"当前机器人位置: 世界坐标({curr_x:.2f}, {curr_y:.2f}), 地图坐标({start_x}, {start_y})")
        except Exception as e:
            rospy.logerr(f"处理里程计数据时出错: {e}")
    
    def create_inflated_map(self, map_msg):
        """创建膨胀地图"""
        try:
            # 创建二值障碍物地图
            binary_obstacle_map = np.zeros_like(self.map_data)
            binary_obstacle_map[(self.map_data >= 50) | (self.map_data < 0)] = 1
            
            # 使用距离变换来膨胀障碍物
            from scipy import ndimage
            # 距离变换算法计算每个自由空间点到最近障碍物的距离
            # 1 - binary_obstacle_map：这样障碍物变为0，自由空间变为1。
            # 距离变换会计算每个“1”点到最近“0”点（障碍物）的距离。
            # * self.map_resolution把像素距离转换为实际物理距离（米）。
            # 地图外也不可通行；补一圈障碍物，避免空地图的距离变换偏向一侧。
            free_map = np.pad(1 - binary_obstacle_map, 1, constant_values=0)
            distance_from_obstacles = ndimage.distance_transform_edt(free_map)[1:-1, 1:-1] * self.map_resolution
            
            # 创建膨胀地图
            self.inflated_map = np.copy(self.map_data)
            # 生成膨胀掩码（inflation_mask）
            # distance_from_obstacles <= self.inflation_radius_m：找出地图中所有距离障碍物小于等于膨胀半径的点
            # self.map_data < 50：只考虑原本是自由空间的点
            inflation_mask = (distance_from_obstacles <= self.inflation_radius_m) & (self.map_data < 50)
            # 标记膨胀区域（距离障碍物小于膨胀半径的区域）
            self.inflated_map[inflation_mask] = 99  # 将膨胀区域标记为99（接近障碍物）
            
            # 发布膨胀地图以便在RViz中可视化
            inflated_map_msg = OccupancyGrid()
            inflated_map_msg.header.stamp = rospy.Time.now()
            inflated_map_msg.header.frame_id = "map"
            
            # 完整复制地图元数据，确保所有必要字段都设置
            inflated_map_msg.info = map_msg.info
            
            # 确保地图数据正确格式化
            flat_data = self.inflated_map.flatten()
            inflated_map_msg.data = [int(cell) for cell in flat_data]
            
            # 发布膨胀地图
            self.inflated_map_pub.publish(inflated_map_msg)
            
            # 持续发布膨胀地图，确保RViz能够接收到
            rospy.Timer(rospy.Duration(1.0), self.publish_inflated_map_callback, oneshot=True)
            
        except Exception as e:
            rospy.logerr(f"创建膨胀地图时出错: {e}")
    
    def publish_inflated_map_callback(self, event):
        """定时回调，再次发布膨胀地图"""
        if self.inflated_map is not None and self.map_data is not None:
            try:
                inflated_map_msg = OccupancyGrid()
                inflated_map_msg.header.stamp = rospy.Time.now()
                inflated_map_msg.header.frame_id = "map"
                
                # 正确设置地图信息
                inflated_map_msg.info.resolution = self.map_resolution
                inflated_map_msg.info.width = self.map_width
                inflated_map_msg.info.height = self.map_height
                inflated_map_msg.info.origin.position.x = self.map_origin_x
                inflated_map_msg.info.origin.position.y = self.map_origin_y
                inflated_map_msg.info.origin.orientation.w = 1.0
                
                # 确保地图数据正确格式化和转换
                flat_data = self.inflated_map.flatten()
                inflated_map_msg.data = [int(cell) for cell in flat_data]
                
                # 发布消息
                self.inflated_map_pub.publish(inflated_map_msg)
                
                # 持续发布膨胀地图
                rospy.Timer(rospy.Duration(2.0), self.publish_inflated_map_callback, oneshot=True)
            except Exception as e:
                rospy.logerr(f"再次发布膨胀地图时出错: {e}")
        
    def goal_callback(self, data):
        """接收目标点"""
        if self.map_data is None:
            rospy.logwarn("尚未接收到地图数据，无法规划路径")
            return
            
        # 将世界坐标转换为地图坐标
        goal_x, goal_y = self.world_to_map(data.pose.position.x, data.pose.position.y)
        self.goal_x, self.goal_y = goal_x, goal_y
        
        # 如果起点已设置（通过odom_callback），则规划路径
        if self.start_set:
            self.plan_path()
        else:
            rospy.logwarn("尚未接收到有效的机器人位置，无法规划路径")
    
    def world_to_map(self, world_x, world_y):
        """将世界坐标转换为地图坐标"""
        x = math.floor((world_x - self.map_origin_x) / self.map_resolution)
        y = math.floor((world_y - self.map_origin_y) / self.map_resolution)
        return x, y
    
    def map_to_world(self, map_x, map_y):
        """将地图坐标转换为世界坐标"""
        world_x = (map_x + 0.5) * self.map_resolution + self.map_origin_x
        world_y = (map_y + 0.5) * self.map_resolution + self.map_origin_y
        return world_x, world_y
    
    def is_valid(self, x, y):
        """检查坐标是否有效，考虑膨胀地图"""
        if x < 0 or x >= self.map_width or y < 0 or y >= self.map_height:
            return False
            
        # 使用膨胀地图进行检查，避开障碍物和膨胀区域
        if self.inflated_map is not None:
            return 0 <= self.inflated_map[y][x] < 50
        else:
            return self.map_data is not None and 0 <= self.map_data[y][x] < 50
    
    def get_neighbors(self, x, y):
        """获取邻居节点"""
        neighbors = []
        for dx, dy in [(0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]:
            nx, ny = x + dx, y + dy
            if self.is_valid(nx, ny):
                # 对角移动不能穿过两个障碍物之间的角点。
                if dx != 0 and dy != 0 and not (
                        self.is_valid(x + dx, y) and self.is_valid(x, y + dy)):
                    continue
                cost = math.sqrt(2.0) if dx != 0 and dy != 0 else 1.0
                neighbors.append((nx, ny, cost))
        return neighbors
    
    def heuristic(self, x, y, goal=None):
        if goal is None:
            goal=(self.goal_x,self.goal_y)
        return math.hypot(goal[0]-x,goal[1]-y)
    
    def plan_path(self):
        """A*：严格松弛邻居，重复入堆更新优先级，跳过过期条目。"""
        if self.is_planning:
            return
        self.is_planning = True
        try:
            if self.map_data is None:
                rospy.logwarn("尚未接收到地图数据，无法规划路径")
                self.publish_path([])
                return

            # 固定本轮起终点，里程计回调仍可更新下一轮的起点。
            start = (self.start_x, self.start_y)
            goal = (self.goal_x, self.goal_y)
            if not self.is_valid(*start) or not self.is_valid(*goal):
                rospy.logwarn(f"起点{start}或终点{goal}无效或处于障碍物中")
                self.publish_path([])
                return

            heuristic = lambda x, y: self.heuristic(x,y,goal)
            open_set = [(heuristic(*start), 0.0, start)]
            closed_set = set()
            came_from = {}
            g_score = {start: 0.0}
            while open_set:
                _, queued_g, current = heapq.heappop(open_set)
                if current in closed_set or queued_g > g_score[current]:
                    continue
                if current == goal:
                    path = [current]
                    while current in came_from:
                        current = came_from[current]
                        path.append(current)
                    path.reverse()
                    self.publish_path(path)
                    rospy.loginfo(f"A*规划成功：{start} -> {goal},代价={queued_g:.3f}")
                    return path

                closed_set.add(current)
                for nx, ny, cost in self.get_neighbors(*current):
                    neighbor = (nx, ny)
                    if neighbor in closed_set:
                        continue
                    self.relax_neighbor(current, neighbor, cost, queued_g,
                                        g_score, came_from, open_set, heuristic)


            # 未填写或搜索失败时，清除旧路径
            rospy.logwarn("无法找到路径")
            self.publish_path([])
        finally:
            self.is_planning = False

    def relax_neighbor(self, current, neighbor, cost, current_g,
                       g_score, came_from, open_set, heuristic):
        candidate = current_g+cost
        if candidate < g_score.get(neighbor,float('inf')):
            came_from[neighbor] = current
            g_score[neighbor] = candidate
            heapq.heappush(open_set,(candidate+heuristic(*neighbor),candidate,neighbor))
            return True
        
        return False

    def publish_path(self, path):
        """发布路径消息"""
        path_msg = Path()
        path_msg.header.stamp = rospy.Time.now()
        path_msg.header.frame_id = "map"
        
        # 保存世界坐标路径点
        world_path = [] # 是一个包含字典的列表，每个字典表示一个路径点，包含x和y两个键
        # 将A*计算出的地图坐标转换成世界坐标，供机器人实际运动控制
        for x, y in path:
            world_x, world_y = self.map_to_world(x, y)
            world_path.append({'x': world_x, 'y': world_y})
            
            pose = PoseStamped()
            pose.header.stamp = rospy.Time.now()
            pose.header.frame_id = "map"
            pose.pose.position.x = world_x
            pose.pose.position.y = world_y
            pose.pose.position.z = 0
            
            # 简单的朝向计算
            if len(path_msg.poses) > 0:
                # path_msg.poses[-1]：path_msg中已经添加的最后一个pose
                # 即当前点的前一个点
                prev_x = path_msg.poses[-1].pose.position.x
                prev_y = path_msg.poses[-1].pose.position.y
                yaw = math.atan2(world_y - prev_y, world_x - prev_x) 
                
                # 四元数，表示当前的朝向旋转
                pose.pose.orientation.x = 0
                pose.pose.orientation.y = 0
                pose.pose.orientation.z = math.sin(yaw / 2)
                pose.pose.orientation.w = math.cos(yaw / 2)
            else:
                pose.pose.orientation.w = 1.0
            
            path_msg.poses.append(pose)
        
        # 空路径表示规划失败，清除下游旧路径，不能伪造穿越障碍物的直线。
        self.path = path
        if world_path:
            self.save_path_to_file(world_path)

        # 发布路径消息
        self.path_pub.publish(path_msg)
        rospy.loginfo(f"已发布包含{len(path_msg.poses)}个点的路径")
    
    def save_path_to_file(self, world_path):
        """将路径保存到CSV文件"""
        try:
            # 获取包的路径
            package_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            
            # 创建path文件夹（如果不存在）
            path_dir = os.path.join(package_path, 'path')
            if not os.path.exists(path_dir):
                os.makedirs(path_dir)
            
            # 使用时间戳创建唯一文件名
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = os.path.join(path_dir, f'path_{timestamp}.csv')
            
            # 保存到CSV文件
            with open(filename, 'w', newline='') as csvfile:
                # 创建CSV写入器
                writer = csv.writer(csvfile)
                
                # 写入标题行
                writer.writerow(['x', 'y'])
                
                # 写入所有路径点
                for point in world_path:
                    writer.writerow([point['x'], point['y']])
            
            rospy.loginfo(f"路径已保存到CSV文件: {filename}")
        except Exception as e:
            rospy.logerr(f"保存路径到文件时出错: {e}")

if __name__ == '__main__':
    try:
        planner = AStarPlanner()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
