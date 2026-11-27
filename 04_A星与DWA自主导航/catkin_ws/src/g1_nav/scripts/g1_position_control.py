#!/usr/bin/env python3

# 实现控制功能

import rospy
from nav_msgs.msg import Odometry, Path
from geometry_msgs.msg import PoseStamped, Twist, Point
from tf.transformations import euler_from_quaternion
import math
import numpy as np

# 控制机器人位姿的类
class G1PositionControl:
    # 作用等同于c++的构造函数
    def __init__(self):
        # 初始化ROS节点
        rospy.init_node('g1_position_control')
        
        # 机器人速度指令发布者
        self.vel_pub = rospy.Publisher('/cmd_vel', Twist, queue_size = 10)
        rospy.on_shutdown(self.publish_stop)
        
        # 初始化目标位置的标志
        self.has_goal = False
        self.has_path = False

        # 障碍物避障模式的标志位
        self.has_obstacle = False
        self.obstacle_avoidance_active = False  # 障碍物的规避标志位
        
        # 设置导航的参数
        self.control_mode = rospy.get_param('~control_mode', 'dwa')
        if self.control_mode not in ('astar', 'dwa'):
            raise ValueError("control_mode必须为astar或dwa")
        self.waypoint_distance = rospy.get_param('~waypoint_distance', 0.5)
        self.goal_tolerance = rospy.get_param('~goal_tolerance', 0.2)
        self.max_linear_speed = rospy.get_param('~max_linear_speed', 0.8)
        self.max_angular_speed = rospy.get_param('~max_angular_speed', 0.5)
        self.max_in_place_angular_speed = rospy.get_param('~max_in_place_angular_speed', 0.8)
        self.lookahead_distance = rospy.get_param('~lookahead_distance', 0.35)
        self.rotate_in_place_angle = rospy.get_param('~rotate_in_place_angle', 1.2)
        self.resume_forward_angle = rospy.get_param('~resume_forward_angle', 0.35)
        self.turn_gain = rospy.get_param('~turn_gain', 1.5)
        self.data_timeout = rospy.get_param('~data_timeout', 1.0)
        if not all(math.isfinite(value) and value > 0 for value in (
                self.waypoint_distance, self.goal_tolerance, self.max_linear_speed,
                self.max_angular_speed, self.max_in_place_angular_speed,
                self.lookahead_distance, self.turn_gain,
                self.data_timeout)):
            raise ValueError("路径跟随参数必须为有限正数")
        if not (0 < self.resume_forward_angle < self.rotate_in_place_angle < math.pi / 2):
            raise ValueError("转向阈值必须满足0 < resume_forward_angle < rotate_in_place_angle < pi/2")
        
        # 存储机器人当前的位置、目标和路径
        self.current_pose = None    # 当前位置参数
        self.last_odom_time = None
        self.path_frame = None
        self.goal_pose = None    # 目标位置
        self.waypoints = []    # 目标路径是散的位姿点，所以需要一个数组把他们组合起来，这里初始化就要初始化成一个数组
        
        # A*路径规划的变量
        self.current_waypoint_index = 0
        self.astar_rotating = False
        
        # 初始化一个DWA的控制命令
        self.dwa_cmd = None
        self.last_dwa_cmd_time = None
        
        # 消息计数器，用于减少ROS发布日志的频率
        self.count = 0
        
        rospy.loginfo("G1导航控制节点已启动，模式=%s，等待路径信息...", self.control_mode)
        if self.control_mode == 'astar':
            rospy.logwarn("A*教学模式：仅跟随全局路径，不使用实时点云避障；用于Gazebo对比实验")
        
        # 订阅ROS的定位话题，获取机器人当前的位置
        self.odom_sub = rospy.Subscriber('/odometry/map', Odometry, self.odom_callback, queue_size = 10)
        
        # 订阅2d NAV GOAL设置的目标位置话题
        self.goal_sub = rospy.Subscriber('/move_base_simple/goal', PoseStamped, self.goal_callback, queue_size = 10)
        
        # 订阅A*导航路径话题
        self.path_sub = rospy.Subscriber('/astar_path', Path, self.path_callback, queue_size = 10)
        
        # 订阅dwa避障控制命令话题
        if self.control_mode == 'dwa':
            self.dwa_cmd_sub = rospy.Subscriber('/dwa_cmd_vel', Twist, self.dwa_cmd_callback, queue_size = 10)
            self.obstacle_status_sub = rospy.Subscriber('/obstacle_status', Point, self.obstacle_status_callback, queue_size = 10)
        

        # 创建一个定时器，每100ms检查机器人是否需要移动
        self.control_timer = rospy.Timer(rospy.Duration(0.1), self.control_loop)
        
        # 获取机器人位姿话题的回调函数
    def odom_callback(self, msg):
        self.current_pose = msg
        self.last_odom_time = rospy.Time.now()
            
        # 输出当前位置，便于后续调试
        # 每50次打印消息一次，避免日志过多
        if self.count % 50 == 0:
            rospy.loginfo(f"当前位置：x = {msg.pose.pose.position.x:.2f}, y = {msg.pose.pose.position.y:.2f}, frame_id = {msg.header.frame_id}")
        self.count += 1
           
    # 获取机器人目标位置的回调函数 
    def goal_callback(self,msg):
        self.goal_pose = msg
        self.has_goal = True
            
        rospy.loginfo(f"收到新目标：x = {msg.pose.position.x:.2f}, y = {msg.pose.position.y:.2f}, frame_id = {msg.header.frame_id}")
            
    def path_callback(self,msg):
        self.path_frame = msg.header.frame_id
        if not msg.poses:
            self.waypoints.clear()
            self.has_path = False
            self.has_goal = False
            self.astar_rotating = False
            self.dwa_cmd = None
            self.last_dwa_cmd_time = None
            self.vel_pub.publish(Twist())
            rospy.logwarn("全局路径为空，清除旧路径并停车")
            return
        # 整体替换路径，避免控制定时器读取到只填了一部分的路点列表。
        self.waypoints = list(msg.poses)
        rospy.loginfo("全部路径点：")
                
        self.has_path = True
        self.current_waypoint_index = 0
        # 新路径先快速对齐；误差已足够小时，下一次控制立即开始前进。
        self.astar_rotating = self.control_mode == 'astar'
            
        rospy.loginfo(f"收到新路径，包含 {len(self.waypoints)} 个位姿点， frame_id = {msg.header.frame_id}")
            
        # 设置最终的目标点
        # 如果路径点数组不为空，就把最后一个路径点作为目标点，并设置has_goal = True
        if self.waypoints:
            self.goal_pose = self.waypoints[-1]
            self.has_goal = True
                
        # 重置避障状态
        # 路径重置后，避障状态也要根据新路径检查是否有障碍物被重置
        if self.obstacle_avoidance_active:
            rospy.loginfo("收到新路径，重置避障状态")
            self.obstacle_avoidance_active = False
            self.has_obstacle = False
    
    # 接收DWA的控制指令    
    def dwa_cmd_callback(self,msg):
        self.dwa_cmd = msg
        self.last_dwa_cmd_time = rospy.Time.now()
        
        # 添加调试信息,每50次发布一次调试信息
        if self.count % 50 == 0:
            rospy.loginfo(f"收到DWA的控制命令： vx = {msg.linear.x:.2f}, vyaw = {msg.angular.z:.2f}")
            
    # 障碍物处理回调
    def obstacle_status_callback(self,msg):
        # msg.x：0表示无障碍物，1表示有障碍物 
        # msg.y：0表示未激活避障，1表示激活避障
        new_has_obstacle = (msg.x > 0.5)
        new_avoidance_active = (msg.y > 0.5)
        
        # 障碍物状态变化是记录日志
        if new_has_obstacle != self.has_obstacle:
            if new_has_obstacle:
                rospy.loginfo("检测到了障碍物")
            else:
                rospy.loginfo("障碍物已清除")
        
        if new_avoidance_active != self.obstacle_avoidance_active:
            if new_avoidance_active:
                rospy.loginfo("启动DWA避障模式")
            else:
                rospy.loginfo("local_planner：退出DWA避障模式，恢复回A*的全局路径跟踪")
                
                # 避障模式关闭时，寻找新的路径点
                self.find_closet_waypoint()
        self.has_obstacle = new_has_obstacle
        self.obstacle_avoidance_active = new_avoidance_active
    
    # 寻找新的路径点
    def find_closet_waypoint(self):
        if not self.has_path or not self.current_pose or not self.waypoints:
            return
        
        # 机器人当前的位置信息
        robot_x = self.current_pose.pose.pose.position.x
        robot_y = self.current_pose.pose.pose.position.y
        
        # 下一步获取机器人路径点的下标
        closet_idx = self.current_waypoint_index
        min_dist = float('inf')  # 无穷大
        
        # 从当前的下标开始查找最近的路径点
        for i in range(self.current_waypoint_index, len(self.waypoints)):
            # 计算每一个路径点机器人位置的距离
            waypoint = self.waypoints[i]
            # 计算路径点之间的欧式距离
            dist = math.sqrt((waypoint.pose.position.x - robot_x)**2 + (waypoint.pose.position.y - robot_y)**2)
            
            if dist < min_dist:
                min_dist = dist
                closet_idx = i
                
        # 如果找到的路径点就是当前的路径点，尝试前进至少2-3个身位以避开障碍物
        if closet_idx == self.current_waypoint_index and closet_idx + 3 < len(self.waypoints):
            closet_idx += 3
        
        if closet_idx != self.current_waypoint_index:
            rospy.loginfo(f"避障后重新定位到路径点 {closet_idx} (原路径点： {self.current_waypoint_index}, 总路径点： {len(self.waypoints)})")
            self.current_waypoint_index = closet_idx
            
    def astar_lookahead_target(self, waypoints, x, y):
        """投影到尚未走完的路径，再沿弧长插值得到前视点。"""
        last_index = len(waypoints) - 1
        start_index = min(self.current_waypoint_index, last_index)
        if start_index == last_index:
            goal = waypoints[-1].pose.position
            return goal.x, goal.y

        nearest_distance_sq = float('inf')
        nearest_index = start_index
        projection_x, projection_y = x, y
        for index in range(start_index, last_index):
            point = waypoints[index].pose.position
            next_point = waypoints[index + 1].pose.position
            dx, dy = next_point.x - point.x, next_point.y - point.y
            length_sq = dx * dx + dy * dy
            fraction = (max(0.0, min(1.0, ((x - point.x) * dx + (y - point.y) * dy)
                                    / length_sq)) if length_sq > 1e-12 else 0.0)
            px, py = point.x + fraction * dx, point.y + fraction * dy
            distance_sq = (x - px) ** 2 + (y - py) ** 2
            if distance_sq < nearest_distance_sq:
                nearest_distance_sq = distance_sq
                nearest_index = index
                projection_x, projection_y = px, py

        # 不要求进入路点的小圆圈，横向偏离或越过路点也能更新进度。
        self.current_waypoint_index = nearest_index
        remaining = self.lookahead_distance
        for index in range(nearest_index + 1, len(waypoints)):
            point = waypoints[index].pose.position
            dx, dy = point.x - projection_x, point.y - projection_y
            length = math.hypot(dx, dy)
            if length > 1e-12 and length >= remaining:
                fraction = remaining / length
                return projection_x + fraction * dx, projection_y + fraction * dy
            remaining -= length
            projection_x, projection_y = point.x, point.y
        return projection_x, projection_y

    def astar_tracking_command(self):
        """纯追踪全局路径；普通偏航边走边转，大角度偏航才原地调整。"""
        cmd_vel = Twist()
        waypoints = list(self.waypoints)
        if (not self.has_path or not waypoints or self.current_pose is None
                or self.last_odom_time is None):
            return cmd_vel
        elapsed = (rospy.Time.now() - self.last_odom_time).to_sec()
        if not 0 <= elapsed < self.data_timeout:
            return cmd_vel
        if (self.path_frame != 'map'
                or self.current_pose.header.frame_id != self.path_frame):
            rospy.logwarn_throttle(1.0, "路径与定位必须使用map坐标系，停车等待")
            return cmd_vel

        pose = self.current_pose.pose.pose
        x, y = pose.position.x, pose.position.y
        q = pose.orientation
        quaternion = [q.x, q.y, q.z, q.w]
        if (not all(math.isfinite(value) for value in [x, y] + quaternion)
                or sum(value * value for value in quaternion) < 1e-12
                or not all(math.isfinite(value) for point in waypoints
                           for value in (point.pose.position.x, point.pose.position.y))):
            return cmd_vel
        goal = waypoints[-1].pose.position
        goal_distance = math.hypot(goal.x - x, goal.y - y)
        if goal_distance <= self.goal_tolerance:
            self.has_path = False
            self.has_goal = False
            self.astar_rotating = False
            rospy.loginfo("A*路径跟随到达目标，停车")
            return cmd_vel

        target_x, target_y = self.astar_lookahead_target(waypoints, x, y)
        _, _, yaw = euler_from_quaternion(quaternion)
        heading_error = math.atan2(target_y - y, target_x - x) - yaw
        heading_error = math.atan2(math.sin(heading_error), math.cos(heading_error))
        # 使用两个阈值，避免在转向与前进之间反复切换。
        if self.astar_rotating:
            self.astar_rotating = abs(heading_error) > self.resume_forward_angle
        else:
            self.astar_rotating = abs(heading_error) > self.rotate_in_place_angle
        if self.astar_rotating:
            # 原地对齐独立限速，行走中仍采用较小的转向上限。
            cmd_vel.angular.z = max(-self.max_in_place_angular_speed,
                                    min(self.max_in_place_angular_speed, self.turn_gain * heading_error))
        else:
            target_distance = max(math.hypot(target_x - x, target_y - y), 1e-6)
            curvature = 2.0 * math.sin(heading_error) / target_distance
            speed = min(self.max_linear_speed, 0.8 * goal_distance) * max(0.0, math.cos(heading_error))
            # 转向达到上限时同步减速，保持弧线曲率，避免只限角速度而冲出路径。
            if abs(curvature) > 1e-6:
                speed = min(speed, self.max_angular_speed / abs(curvature))
            cmd_vel.linear.x = speed
            cmd_vel.angular.z = speed * curvature
        rospy.loginfo_throttle(
            1.0, "A*跟踪: yaw=%.2f, error=%.1fdeg, target=(%.2f,%.2f), index=%d/%d, rotating=%s, v=%.2f, w=%.2f" %
            (yaw, math.degrees(heading_error), target_x, target_y,
             self.current_waypoint_index, len(waypoints) - 1,
             self.astar_rotating, cmd_vel.linear.x, cmd_vel.angular.z))
        return cmd_vel

    def publish_stop(self):
        self.vel_pub.publish(Twist())

    def control_loop(self, event):
        """A*阶段跟随路径；DWA阶段原样中继速度，指令过期时停车。"""
        if self.control_mode == 'astar':
            self.vel_pub.publish(self.astar_tracking_command())
            return
        cmd_vel = Twist()
        if (self.current_pose is not None and self.has_path
                and self.dwa_cmd is not None and self.last_dwa_cmd_time is not None):
            elapsed = (rospy.Time.now() - self.last_dwa_cmd_time).to_sec()
            if 0 <= elapsed < 0.5:
                # DWA已经对这个速度进行轨迹评估，保持原样转发。
                cmd_vel.linear.x = self.dwa_cmd.linear.x
                cmd_vel.angular.z = self.dwa_cmd.angular.z
        self.vel_pub.publish(cmd_vel)


def main():
    try:
        node = G1PositionControl()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass

if __name__ == '__main__':
    main()
