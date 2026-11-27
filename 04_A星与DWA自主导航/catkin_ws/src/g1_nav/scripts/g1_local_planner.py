#!/usr/bin/env python3
 
import rospy
import math
import numpy as np
from geometry_msgs.msg import Twist, Point, PoseStamped
from nav_msgs.msg import Odometry, Path
from visualization_msgs.msg import Marker, MarkerArray
from tf.transformations import euler_from_quaternion, quaternion_matrix
from sensor_msgs.msg import PointCloud2
import sensor_msgs.point_cloud2 as pc2
import tf2_ros
import tf2_geometry_msgs

from scipy.spatial import cKDTree
from std_msgs.msg import Header

def filter_obstacle_points(points, robot_xy, settings):
    """Filter floor returns and isolated points in a common map frame.

    This function is independent of ROS so recorded clouds can be replayed.
    Height is measured above a locally fitted near-horizontal ground plane.
    """
    points = np.asarray(points, dtype=float).reshape((-1, 3))
    points = points[np.isfinite(points).all(axis=1)]
    stats = {'input': len(points), 'ground_fit': False, 'ground_support': 0,
             'height_removed': 0, 'self_removed': 0, 'outlier_removed': 0}
    if not settings.get('enabled', True):
        return points[points[:, 2] >= 0], stats
    if len(points) == 0:
        return points, stats

    robot_xy = np.asarray(robot_xy, dtype=float)
    distances = np.linalg.norm(points[:, :2] - robot_xy, axis=1)
    search_radius = float(settings.get('ground_search_radius', 3.0))
    hint = float(settings.get('ground_z_hint', 0.0))
    candidates = points[(distances <= search_radius) &
                        (distances >= float(settings.get('self_radius', 0.25))) &
                        (points[:, 2] >= hint - 0.25) &
                        (points[:, 2] <= hint + 0.4)]
    if len(candidates) > 1500:
        candidates = candidates[np.linspace(0, len(candidates)-1, 1500).astype(int)]
    normal = np.array([0.0, 0.0, 1.0])
    offset = -hint
    min_support = max(60, int(0.3 * len(candidates)))
    best_mask = None
    best_count = 0
    if len(candidates) >= min_support:
        rng = np.random.RandomState(7)
        for _ in range(64):
            triangle = candidates[rng.choice(len(candidates), 3, replace=False)]
            candidate_normal = np.cross(triangle[1]-triangle[0],
                                        triangle[2]-triangle[0])
            length = np.linalg.norm(candidate_normal)
            if length < 0.02:
                continue
            candidate_normal /= length
            if candidate_normal[2] < 0:
                candidate_normal = -candidate_normal
            if candidate_normal[2] < math.cos(math.radians(10.0)):
                continue
            candidate_offset = -candidate_normal.dot(triangle[0])
            mask = np.abs(candidates.dot(candidate_normal)+candidate_offset) < 0.025
            count = int(mask.sum())
            if count > best_count:
                best_count, best_mask = count, mask
        if best_count >= min_support:
            ground = candidates[best_mask]
            center = ground.mean(axis=0)
            _, _, directions = np.linalg.svd(ground-center, full_matrices=False)
            fitted_normal = directions[-1]
            if fitted_normal[2] < 0:
                fitted_normal = -fitted_normal
            # Require a two-dimensional support region, not a short line.
            spread = np.linalg.eigvalsh(np.cov(ground[:, :2].T))
            if (fitted_normal[2] >= math.cos(math.radians(10.0)) and
                    spread[0] > 0.01):
                normal = fitted_normal
                offset = -normal.dot(center)
                stats['ground_fit'] = True
                stats['ground_support'] = best_count

    stats['ground_z_at_robot'] = float(
        -(normal[0]*robot_xy[0]+normal[1]*robot_xy[1]+offset)/normal[2])
    height = points.dot(normal)+offset
    height_ok = ((height >= float(settings.get('min_height', 0.12))) &
                 (height <= float(settings.get('max_height', 1.8))))
    stats['height_removed'] = int((~height_ok).sum())
    self_ok = distances >= float(settings.get('self_radius', 0.25))
    stats['self_removed'] = int((height_ok & ~self_ok).sum())
    # DWA only consumes a 1.2 m neighborhood; keep a wider region for neighbors.
    points = points[height_ok & self_ok &
                    (distances <= search_radius)]
    radius = float(settings.get('outlier_radius', 0.15))
    min_neighbors = int(settings.get('min_neighbors', 3))
    if len(points) and radius > 0 and min_neighbors > 0:
        neighbors = cKDTree(points).query_ball_point(points, radius)
        supported = np.fromiter((len(items)-1 >= min_neighbors for items in neighbors),
                                dtype=bool, count=len(points))
        stats['outlier_removed'] = int((~supported).sum())
        points = points[supported]
    stats['output'] = len(points)
    return points, stats

class DWAPlanner:
    def __init__(self):
        # 初始化节点
        rospy.init_node('g1_local_planner', anonymous=False)
        
        # 状态变量
        self.goal_x = None
        self.goal_y = None
        self.odom_data = None
        self.astar_path = None
        self.waypoints = []
        self.current_waypoint_index = 0
        self.has_path = False
        self.has_goal = False
        self.goal_pose = None
        self.goal_reached = False
        self.waypoint_distance = 0.1  # 路点到达阈值
        
        # 避障状态
        self.obstacle_detected = False
        self.obstacle_avoidance_active = False
        self.last_obstacle = None  # 记录最后一个检测到的障碍物位置
        
        # 点云数据
        self.pointcloud_data = None
        self.obstacles = []  # 检测到的障碍物列表
        
        # 动态窗口参数：单位分别为m/s、rad/s、m/s²、rad/s²。
        self.max_speed = rospy.get_param('~max_speed', 0.3)
        # 继承 G1PositionControl 的速度安全上限
        self.position_max_linear_speed = rospy.get_param('~position_max_linear_speed', 0.8)
        self.position_max_angular_speed = rospy.get_param('~position_max_angular_speed', 0.8)
        self.max_speed = min(self.max_speed, self.position_max_linear_speed)
        self.min_speed = rospy.get_param('~min_speed', 0.0)
        self.max_turn = min(rospy.get_param('~max_turn', 0.3), self.position_max_angular_speed)
        self.max_accel = rospy.get_param('~max_accel', 0.5)
        self.max_turn_accel = rospy.get_param('~max_turn_accel', 1.0)
        # 本工程locate_node只填写pose，twist恒为0；默认使用上次控制指令。
        self.use_odom_velocity = rospy.get_param('~use_odom_velocity', False)
        self.speed_resolution = rospy.get_param('~speed_resolution', 0.025)
        self.turn_resolution = rospy.get_param('~turn_resolution', 0.05)
        self.step_time = rospy.get_param('~step_time', 0.1)
        self.predict_time = rospy.get_param('~predict_time', 2.0)
        self.lookahead_distance = rospy.get_param('~lookahead_distance', 0.6)
        self.goal_tolerance = rospy.get_param('~goal_tolerance', 0.15)
        self.safety_margin = rospy.get_param('~safety_margin', 0.2)
        self.robot_radius = rospy.get_param('~robot_radius', 0.3)
        self.detection_range = rospy.get_param('~detection_range', 2.5)
        self.min_obstacle_radius = rospy.get_param('~min_obstacle_radius', 0.1)
        self.min_obstacle_points = rospy.get_param('~min_obstacle_points', 20)
        self.clustering_distance = rospy.get_param('~clustering_distance', 0.3)
        # 地图坐标系中的高度，室内地面为z=0；可根据地图调整。
        self.obstacle_min_height = rospy.get_param('~obstacle_min_height', 0.1)
        self.obstacle_max_height = rospy.get_param('~obstacle_max_height', 1.5)
        self.data_timeout = rospy.get_param('~data_timeout', 1.0)
        self.goal_weight = rospy.get_param('~goal_weight', 3.0)
        self.heading_weight = rospy.get_param('~heading_weight', 1.5)
        self.clearance_weight = rospy.get_param('~clearance_weight', 0.8)
        self.path_weight = rospy.get_param('~path_weight', 2.0)
        self.speed_weight = rospy.get_param('~speed_weight', 0.8)
        self.smoothness_weight = rospy.get_param('~smoothness_weight', 0.2)
        self.direction_weight = rospy.get_param('~direction_weight', 0.1)
                # ========== 自适应避障参数配置 ==========
        # 备份原始默认参数，用于恢复
        self.default_params = {
            'max_speed': self.max_speed,
            'max_turn': self.max_turn,
            'max_accel': self.max_accel,
            'max_turn_accel': self.max_turn_accel,
            'safety_margin': self.safety_margin,
            'goal_weight': self.goal_weight,
            'clearance_weight': self.clearance_weight,
            'predict_time': self.predict_time
        }
        # 自适应平滑系数：越大参数调整越快，建议0.2~0.5
        self.adapt_alpha = rospy.get_param('~adapt_alpha', 0.3)
        # 自适应触发距离：小于该距离开始启动调参
        self.adapt_trigger_dist = rospy.get_param('~adapt_trigger_dist', 1.5)
        # 最小适应因子：参数最保守时的比例，建议0.2~0.4
        self.min_adapt_factor = rospy.get_param('~min_adapt_factor', 0.3)
        # 当前适应因子（1.0=正常通行，越小越保守）
        self.adaptation_factor = 1.0
        # 前方最近障碍物距离
        self.closest_obstacle_dist = float('inf')

        if not (0 <= self.min_speed < self.max_speed and self.max_turn > 0):
            raise ValueError("速度范围无效，要求0 <= min_speed < max_speed且max_turn > 0")
        if min(self.max_accel, self.max_turn_accel, self.speed_resolution,
               self.turn_resolution, self.step_time, self.predict_time,
               self.lookahead_distance, self.data_timeout) <= 0:
            raise ValueError("加速度、采样间隔、预测时间和超时参数必须为正数")
        if self.min_speed != 0:
            rospy.logwarn("min_speed > 0会限制原地转向；建议设为0，紧急停车仍返回0")
        self.preferred_turn_direction = None
        self.last_cmd_vel = {'linear': 0.0, 'angular': 0.0}
        self.last_odom_time = None
        self.last_pointcloud_time = None
        self.pointcloud_valid = False
        self.debug = rospy.get_param('~debug', False)
        self.last_debug_time = rospy.Time.now()
        self.debug_interval = rospy.Duration(1)

        self.pointcloud_filter_config = {
            'enabled': rospy.get_param('~enable_pointcloud_filter', True),
            'ground_z_hint': rospy.get_param('~ground_z_hint', 0.0),
            'ground_search_radius': rospy.get_param('~ground_search_radius', 3.0),
            'min_height': rospy.get_param('~min_obstacle_height', 0.12),
            'max_height': rospy.get_param('~max_obstacle_height', 1.8),
            'self_radius': rospy.get_param('~self_filter_radius', 0.25),
            'outlier_radius': rospy.get_param('~outlier_radius', 0.15),
            'min_neighbors': rospy.get_param('~outlier_min_neighbors', 3),
        }
        # TF缓存
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)
        
        # 发布者
        self.cmd_publisher = rospy.Publisher('/cmd_vel', Twist, queue_size=1)
        self.path_publisher = rospy.Publisher('/dwa_paths', Marker, queue_size=1)
        self.obstacle_status_pub = rospy.Publisher('/obstacle_status', Point, queue_size=1)
        self.obstacles_marker_pub = rospy.Publisher('/detected_obstacles', MarkerArray, queue_size=1)
        self.filtered_points_pub = rospy.Publisher('/filtered_points', Marker, queue_size=1)
        
        self.filtered_cloud_pub = rospy.Publisher('/dwa_filtered_cloud', PointCloud2, queue_size=1)

        # 订阅者
        self.odom_sub = rospy.Subscriber('/odometry/map', Odometry, self.odom_callback, queue_size=1)
        self.path_sub = rospy.Subscriber('/astar_path', Path, self.path_callback, queue_size=1)
        self.goal_sub = rospy.Subscriber('/move_base_simple/goal', PoseStamped, self.goal_callback, queue_size=1)
        self.pointcloud_sub = rospy.Subscriber('/aligned', PointCloud2, self.pointcloud_callback, queue_size=1)
        

        # 定时器
        self.timer = rospy.Timer(rospy.Duration(self.step_time), self.movement_loop)
        
        rospy.loginfo("G1 Local Planner started: A* global path + DWA local obstacle avoidance, publishing /cmd_vel")

    def odom_callback(self, msg):
        self.odom_data = msg
        self.last_odom_time = rospy.Time.now()
        
    def goal_callback(self, msg):
        """接收 RViz 目标；A* 生成全局路径，DWA 负责局部跟踪与避障。"""
        self.goal_pose = msg
        self.goal_x = msg.pose.position.x
        self.goal_y = msg.pose.position.y
        self.has_goal = True
        # 新目标到达后先停下，避免继续执行旧路径，等待 A* 发布新路径。
        self.has_path = False
        self.waypoints = []
        self.goal_reached = False
        self.obstacle_avoidance_active = False
        self.preferred_turn_direction = None
        self.publish_stop()
        rospy.loginfo("收到新导航目标 (%.2f, %.2f)，等待 A* 更新全局路径",
                      self.goal_x, self.goal_y)

    def pointcloud_callback(self, msg):
        """处理点云数据"""
        self.pointcloud_data = msg
        self.last_pointcloud_time = rospy.Time.now()
        
    # 订阅A*路径
    def path_callback(self, msg):
        if not msg.poses:
            self.waypoints = []
            self.has_path = False
            self.has_goal = False
            self.goal_x = self.goal_y = None
            self.obstacle_avoidance_active = False
            self.preferred_turn_direction = None
            self.publish_stop()
            self.publish_obstacle_status(0)
            rospy.logwarn("收到空路径，清除旧目标并停车")
            return
        
        # 清空当前路径点
        self.waypoints = list(msg.poses)
        
        self.has_path = True
        self.current_waypoint_index = 0
        self.goal_reached = False  # 重置目标到达标志
        
        rospy.loginfo(f"收到新路径，包含 {len(self.waypoints)} 个路点，frame_id={msg.header.frame_id}")
        
        # 设置最终目标
        if self.waypoints:
            self.goal_pose = self.waypoints[-1]
            self.has_goal = True
            # 更新全局目标坐标
            self.goal_x = self.goal_pose.pose.position.x
            self.goal_y = self.goal_pose.pose.position.y
            rospy.loginfo(f"设置新目标: x={self.goal_x}, y={self.goal_y}")
            
            # 确保从避障模式重置
            if self.obstacle_avoidance_active:
                self.obstacle_avoidance_active = False
                self.preferred_turn_direction = None
                self.publish_obstacle_status(0)
                rospy.loginfo("收到新路径，重置避障状态")

    def process_pointcloud(self):
        """Transform once, remove ground/outliers, and retain obstacles on every side."""
        self.pointcloud_valid = False
        self.obstacles = []
        if self.pointcloud_data is None or self.odom_data is None:
            return []
        cloud, odom = self.pointcloud_data, self.odom_data
        source_frame, target_frame = cloud.header.frame_id, odom.header.frame_id
        if not source_frame or not target_frame:
            rospy.logwarn_throttle(1.0, "点云或定位坐标系为空，停车等待")
            return []
        try:
            points = np.asarray(list(pc2.read_points(cloud, field_names=("x", "y", "z"),
                                    skip_nans=True)), dtype=float).reshape((-1, 3))
            if source_frame != target_frame:
                transform = self.tf_buffer.lookup_transform(target_frame, source_frame,
                                  rospy.Time(0), rospy.Duration(0.1))
                q, t = transform.transform.rotation, transform.transform.translation
                rotation = quaternion_matrix([q.x, q.y, q.z, q.w])[:3, :3]
                points = points.dot(rotation.T) + np.array([t.x, t.y, t.z])
            position = odom.pose.pose.position
            points, stats = filter_obstacle_points(points, (position.x, position.y),
                                                  self.pointcloud_filter_config)
            distances = np.linalg.norm(points[:, :2] - [position.x, position.y], axis=1)
            local = points[distances <= self.detection_range]
            local_distances = distances[distances <= self.detection_range]
            filtered = [(float(p[0]), float(p[1]), float(d))
                        for p, d in zip(local, local_distances)]
            self.obstacles = self.cluster_points(filtered)
            self.pointcloud_valid = True
            self.publish_obstacles_visualization()
            self.publish_filtered_points(filtered)
            header = Header(frame_id=target_frame,
                            stamp=getattr(cloud.header, 'stamp', rospy.Time.now()))
            self.filtered_cloud_pub.publish(pc2.create_cloud_xyz32(header, local.tolist()))
            rospy.loginfo_throttle(1.0, "点云过滤: input=%d, kept=%d, ground=%s, obstacles=%d" %
                (stats['input'], len(local), stats['ground_fit'], len(self.obstacles)))
            return self.obstacles
        except Exception as error:
            self.pointcloud_valid = False
            self.obstacles = []
            rospy.logwarn_throttle(1.0, "点云或TF处理失败，停车等待: %s" % error)
            return []
    
    def cluster_points(self, filtered_points):
        """KDTree连通聚类；大墙体拆成局部圆包络，避免一个巨圆覆盖可行通道。"""
        if not filtered_points:
            return []
        from scipy.spatial import cKDTree
        points = np.asarray(filtered_points, dtype=float)
        tree = cKDTree(points[:, :2])
        visited = np.zeros(len(points), dtype=bool)
        obstacles = []
        for seed in range(len(points)):
            if visited[seed]:
                continue
            visited[seed] = True
            component, queue = [], [seed]
            while queue:
                index = queue.pop()
                component.append(index)
                for neighbor in tree.query_ball_point(points[index, :2], self.clustering_distance):
                    if not visited[neighbor]:
                        visited[neighbor] = True
                        queue.append(neighbor)
            if len(component) < self.min_obstacle_points:
                continue
            cluster = points[component]
            groups = [cluster]
            if np.max(np.ptp(cluster[:, :2], axis=0)) > .6:
                bins = np.floor(cluster[:, :2] / .3).astype(int)
                groups = [cluster[np.all(bins == key, axis=1)]
                          for key in np.unique(bins, axis=0)]
            for group in groups:
                center = group[:, :2].mean(axis=0)
                radius = max(self.min_obstacle_radius,
                             float(np.max(np.linalg.norm(group[:, :2] - center, axis=1))))
                obstacles.append({'x': float(center[0]), 'y': float(center[1]),
                                  'radius': radius, 'distance': float(group[:, 2].min()),
                                  'points': len(group)})
        return obstacles

    def publish_obstacles_visualization(self):
        """发布障碍物可视化"""
        marker_array = MarkerArray()
        
        # obstacles就是上面的clusters
        # enumerate会同时返回每个障碍物的索引（i，从0开始）和障碍物字典（obstacle）
        for i, obstacle in enumerate(self.obstacles):
            # 创建障碍物标记
            marker = Marker()
            marker.header.frame_id = "map"
            marker.header.stamp = rospy.Time.now()
            marker.ns = "obstacles"
            marker.id = i
            marker.type = Marker.CYLINDER
            marker.action = Marker.ADD
            marker.scale.x = obstacle['radius'] * 2
            marker.scale.y = obstacle['radius'] * 2
            marker.scale.z = 0.5
            marker.color.r = 1.0
            marker.color.g = 0.0
            marker.color.b = 0.0
            marker.color.a = 0.7
            marker.pose.position.x = obstacle['x']
            marker.pose.position.y = obstacle['y']
            marker.pose.position.z = 0.25
            marker.pose.orientation.w = 1.0
            marker.lifetime = rospy.Duration(0.5)  # 0.5秒
            
            marker_array.markers.append(marker)
            
            # 添加文本标记显示距离
            text_marker = Marker()
            text_marker.header.frame_id = "map"
            text_marker.header.stamp = rospy.Time.now()
            text_marker.ns = "obstacle_texts"
            text_marker.id = i
            text_marker.type = Marker.TEXT_VIEW_FACING
            text_marker.action = Marker.ADD
            text_marker.scale.z = 0.2  # 文本高度
            text_marker.color.r = 1.0
            text_marker.color.g = 1.0
            text_marker.color.b = 1.0
            text_marker.color.a = 0.8
            text_marker.pose.position.x = obstacle['x']
            text_marker.pose.position.y = obstacle['y']
            text_marker.pose.position.z = 0.6
            text_marker.text = f"{obstacle['distance']:.2f}m"
            text_marker.lifetime = rospy.Duration(0.5)  # 0.5秒
            
            marker_array.markers.append(text_marker)
        
        self.obstacles_marker_pub.publish(marker_array)
    
    def check_obstacles(self):
        """检查是否有障碍物在路径上并确定最佳避障方向"""
        # 处理当前一帧点云数据，获取障碍物
        self.process_pointcloud()
        
        if not self.obstacles or not self.odom_data:
            # 如果没有障碍物数据，但之前检测到障碍物，则重置状态
            if self.obstacle_detected:
                rospy.loginfo("障碍物数据为空，重置检测状态")
                self.obstacle_detected = False
                self.obstacle_avoidance_active = False
                self.preferred_turn_direction = None  # 重置优先转向方向
                self.publish_obstacle_status(0)  # 0表示无障碍物
            return False
            
        # 获取机器人当前位置和朝向
        robot_x = self.odom_data.pose.pose.position.x
        robot_y = self.odom_data.pose.pose.position.y
        orient = self.odom_data.pose.pose.orientation
        roll, pitch, yaw = euler_from_quaternion([orient.x, orient.y, orient.z, orient.w])
        
        # 威胁走廊跟随A*局部目标，避免原地转向使避障标志反复切换。
        waypoint = self.find_closest_waypoint()
        corridor_yaw = yaw
        if waypoint is not None:
            corridor_yaw = math.atan2(waypoint.pose.position.y - robot_y,
                                      waypoint.pose.position.x - robot_x)

        # 记录是否检测到前方有障碍物
        obstacle_in_front = False
        closest_obstacle = None
        closest_distance = float('inf')
        
        # 计算目标方向（如果有目标）
        goal_direction = None
        if self.goal_x is not None and self.goal_y is not None:
            goal_angle = math.atan2(self.goal_y - robot_y, self.goal_x - robot_x)
            goal_direction = self.normalize_angle(goal_angle - yaw)
        
        # 在这里，我们检查是否有障碍物在机器人前方的路径上（找到前方最近的障碍物）
        for obstacle in self.obstacles:
            # 计算障碍物相对于机器人的距离和角度
            dx = obstacle['x'] - robot_x
            dy = obstacle['y'] - robot_y
            distance = math.sqrt(dx*dx + dy*dy)
            
            # 计算障碍物相对于机器人的角度
            angle = math.atan2(dy, dx)
            relative_angle = self.normalize_angle(angle - yaw)
            angle_diff = abs(relative_angle)
            
            # 定期打印调试信息
            now = rospy.Time.now()
            if self.debug and (now - self.last_debug_time) > self.debug_interval:
                self.last_debug_time = now
                rospy.loginfo(f"障碍物检测: 距离={distance:.2f}m, 角度差={angle_diff:.2f}rad, 相对角度={relative_angle:.2f}rad")
                rospy.loginfo(f"机器人位置: ({robot_x:.2f}, {robot_y:.2f}), 障碍物: ({obstacle['x']:.2f}, {obstacle['y']:.2f}), 半径: {obstacle['radius']:.2f}m")
            
            # 仅当前运动走廊内的近期障碍触发方向奖励。
            # 远处侧墙仍参与所有轨迹的硬碰撞检查，但不强制改变绕行方向。
            forward = dx * math.cos(corridor_yaw) + dy * math.sin(corridor_yaw)
            lateral = abs(-dx * math.sin(corridor_yaw) + dy * math.cos(corridor_yaw))
            envelope = obstacle['radius'] + self.safety_margin + self.robot_radius
            if 0 <= forward <= self.lookahead_distance + envelope and lateral <= envelope:
                obstacle_in_front = True
                
                # 记录最近的障碍物
                if distance < closest_distance:
                    closest_distance = distance
                    closest_obstacle = obstacle
                    # 给这个字典新增一个键值对，记录该障碍物相对于机器人朝向的角度
                    closest_obstacle['relative_angle'] = self.normalize_angle(angle - corridor_yaw)  # 记录相对角度用于确定转向方向
        
        # 如果找到了障碍物，确定最佳避障方向
        if obstacle_in_front and closest_obstacle:
            if not self.obstacle_detected:
                # 新检测到障碍物，确定避障方向
                relative_angle = closest_obstacle['relative_angle']
                
                # 确定最佳避障方向（根据障碍物位置和目标位置）
                if self.preferred_turn_direction is None:
                    # 如果障碍物在左侧，则向右转避障；如果在右侧，则向左转避障
                    suggested_direction = 1 if relative_angle < 0 else -1
                    
                    # 考虑目标位置的影响
                    if goal_direction is not None:
                        # 如果目标在障碍物的一侧，优先选择朝目标方向绕行
                        # 根据两种情况对方向取反
                        if (goal_direction < 0 and relative_angle > 0) or (goal_direction > 0 and relative_angle < 0):
                            suggested_direction = -1 if relative_angle > 0 else 1
                    
                    self.preferred_turn_direction = suggested_direction
                    rospy.loginfo(f"确定避障方向: {'左' if self.preferred_turn_direction > 0 else '右'}, 障碍物相对角度: {relative_angle:.2f}rad")
                
                rospy.loginfo(f"检测到障碍物: 距离={closest_distance:.2f}m, 角度差={abs(relative_angle):.2f}rad")
                self.obstacle_detected = True
                self.obstacle_avoidance_active = True
                self.last_obstacle = closest_obstacle
                self.publish_obstacle_status(1)  # 1表示检测到障碍物
        
        # 如果前方没有障碍物但是标志位还是True，需要重置状态
        elif not obstacle_in_front and self.obstacle_detected:
            rospy.loginfo("已避开障碍物")
            self.obstacle_detected = False
            self.obstacle_avoidance_active = False
            self.preferred_turn_direction = None  # 重置优先转向方向
            self.publish_obstacle_status(0)  # 0表示无障碍物
            return False
        
                # 保存前方最近障碍物距离，用于自适应调参
        self.closest_obstacle_dist = closest_distance
        

        return obstacle_in_front
        
    def adapt_parameters(self):
        """根据前方障碍物距离自适应调节DWA核心参数
        逻辑：障碍物越近，速度越低、安全裕度越大、避障权重越高
        """
        # 1. 计算目标适应因子
        if self.obstacle_detected and self.closest_obstacle_dist < self.adapt_trigger_dist:
            # 安全距离下限：机器人半径 + 默认安全裕度
            min_safe_dist = self.robot_radius + self.default_params['safety_margin']
            
            if self.closest_obstacle_dist <= min_safe_dist:
                # 距离极近，进入最保守模式
                target_factor = self.min_adapt_factor
            else:
                # 距离线性映射：[安全下限, 触发距离] -> [最小因子, 1.0]
                ratio = (self.closest_obstacle_dist - min_safe_dist) / (self.adapt_trigger_dist - min_safe_dist)
                target_factor = self.min_adapt_factor + (1.0 - self.min_adapt_factor) * ratio
        else:
            # 无前方障碍物，恢复正常参数
            target_factor = 1.0
        
        # 2. 平滑过渡，避免参数突变导致机器人抖动
        self.adaptation_factor = self.adaptation_factor * (1 - self.adapt_alpha) + target_factor * self.adapt_alpha
        factor = self.adaptation_factor
        dp = self.default_params
        
        # 3. 根据因子调节各项参数
        # 速度与加速度：障碍物越近，速度、加速度越低
        self.max_speed = dp['max_speed'] * (0.3 + 0.7 * factor)
        self.max_speed = min(self.max_speed, self.position_max_linear_speed)  # 不超过硬件上限
        self.max_accel = dp['max_accel'] * (0.5 + 0.5 * factor)
        
        # 转向性能：障碍物越近，转向加速度越高，反应更灵敏
        self.max_turn = dp['max_turn'] * (0.9 + 0.1 * factor)
        self.max_turn_accel = dp['max_turn_accel'] * (1.5 - 0.5 * factor)
        
        # 安全裕度：障碍物越近，预留的安全空间越大
        self.safety_margin = dp['safety_margin'] * (2.0 - factor)
        
        # 评分权重：障碍物越近，越重视避障，弱化目标吸引
        self.goal_weight = dp['goal_weight'] * factor
        self.clearance_weight = dp['clearance_weight'] * (2.0 - factor)
        
        # 预测时间：障碍物越近，预测时域越短，控制更灵活
        self.predict_time = dp['predict_time'] * (0.6 + 0.4 * factor)
        
        # 调试日志（0.5秒限流）
        if self.debug:
            rospy.loginfo_throttle(0.5,
                f"[自适应调参] 因子={factor:.2f} | 最近障碍={self.closest_obstacle_dist:.2f}m | "
                f"速度={self.max_speed:.2f}m/s | 安全裕度={self.safety_margin:.2f}m")

    def publish_obstacle_status(self, status):
        """发布障碍物状态信息"""
        msg = Point()
        msg.x = float(status)  # 0: 无障碍物, 1: 有障碍物
        msg.y = float(self.obstacle_avoidance_active)  # 避障是否激活
        self.obstacle_status_pub.publish(msg)
        
        # 添加日志
        if self.debug:
            rospy.loginfo(f"发布障碍物状态: 检测={status}, 避障激活={self.obstacle_avoidance_active}")
        
    def normalize_angle(self, angle):
        """归一化角度到[-pi, pi]"""
        while angle > math.pi:
            angle -= 2.0 * math.pi
        while angle < -math.pi:
            angle += 2.0 * math.pi
        return angle
        
    def predict_motion(self, speed, turn_rate):
        """对差速/单轮模型积分，包含当前点，预测长度由predict_time决定。"""
        if self.odom_data is None:
            return []
        pose = self.odom_data.pose.pose
        x, y = pose.position.x, pose.position.y
        q = pose.orientation
        _, _, yaw = euler_from_quaternion([q.x, q.y, q.z, q.w])
        path = [(x, y)]
        elapsed = 0.0
        while elapsed < self.predict_time - 1e-9:
            dt = min(self.step_time, self.predict_time - elapsed)
            if abs(turn_rate) < 1e-9:
                x += speed * math.cos(yaw) * dt
                y += speed * math.sin(yaw) * dt
            else:
                next_yaw = yaw + turn_rate * dt
                x += speed / turn_rate * (math.sin(next_yaw) - math.sin(yaw))
                y += speed / turn_rate * (math.cos(yaw) - math.cos(next_yaw))
                yaw = next_yaw
            path.append((x, y))
            elapsed += dt
        return path

    def path_clearance(self, path):
        """轨迹线段到圆形障碍物的最小净空，扣除机器人半径和安全裕度。"""
        if not path:
            return float('-inf')
        if not self.obstacles:
            return float('inf')
        points = np.asarray(path, dtype=float)
        starts = points[:-1] if len(points) > 1 else points
        ends = points[1:] if len(points) > 1 else points
        segments = ends - starts
        length_sq = np.sum(segments * segments, axis=1)
        clearance = float('inf')
        for obstacle in self.obstacles:
            center = np.array([obstacle['x'], obstacle['y']])
            projections = np.sum((center - starts) * segments, axis=1)
            t = np.divide(projections, length_sq, out=np.zeros_like(projections),
                          where=length_sq > 1e-12)
            nearest = starts + np.clip(t, 0.0, 1.0)[:, None] * segments
            distance = np.min(np.linalg.norm(nearest - center, axis=1))
            clearance = min(clearance, float(distance) - obstacle['radius']
                            - self.robot_radius - self.safety_margin)
        return clearance

    def check_for_collisions(self, path):
        """碰撞为硬约束；安全轨迹返回[-1, 0]范围的净空评分。"""
        clearance = self.path_clearance(path)
        if clearance <= 0:
            return float('-inf')
        return 0.0 if math.isinf(clearance) else -1.0 / (1.0 + clearance)

    def dynamic_window(self):
        """TODO-D1：实现动态窗口，返回(v_min, v_max, w_min, w_max)。"""

        if self.odom_data is None:
            return None
        if self.use_odom_velocity:
            twist = self.odom_data.twist.twist
            speed = math.hypot(twist.linear.x, twist.linear.y)
            turn = twist.angular.z

        else:
            speed = self.last_cmd_vel['linear']
            turn = self.last_cmd_vel['angular']
        if not math.isfinite(speed) or not math.isfinite(turn):
            return None
        v_min = max(self.min_speed, speed - self.max_accel * self.step_time)
        v_max = min(self.max_speed, speed + self.max_accel * self.step_time)
        w_min = max(-self.max_turn, turn - self.max_turn_accel * self.step_time)
        w_max = min(self.max_turn, turn + self.max_turn_accel * self.step_time)
        if v_min > v_max or w_min > w_max:
            return None
        return v_min, v_max, w_min, w_max


    @staticmethod
    def sample_velocities(low, high, resolution):
        """确定性网格采样，包含边界及区间内的零速度。"""
        count = max(1, int(math.ceil((high - low) / resolution)))
        values = np.linspace(low, high, count + 1).tolist()
        if low <= 0 <= high:
            values.append(0.0)
        return sorted(set(values))

    def generate_paths(self):
        """在动态窗口内采样(v,w)，同时保留直行、两侧转弯和可达的停车。"""
        window = self.dynamic_window()
        if window is None:
            return []
        v_min, v_max, w_min, w_max = window
        return [(v, w, self.predict_motion(v, w))
                for v in self.sample_velocities(v_min, v_max, self.speed_resolution)
                for w in self.sample_velocities(w_min, w_max, self.turn_resolution)]

    def find_closest_waypoint(self):
        """在剩余路径找最近点，再沿路径弧长取前视目标，索引单调前进。"""
        if not self.has_path or not self.odom_data or not self.waypoints:
            return None
        position = self.odom_data.pose.pose.position
        start = max(0, min(self.current_waypoint_index, len(self.waypoints) - 1))
        closest = start
        min_distance = float('inf')
        arc_length = 0.0
        for i in range(start, len(self.waypoints)):
            point = self.waypoints[i].pose.position
            if i > start:
                previous = self.waypoints[i - 1].pose.position
                arc_length += math.hypot(point.x - previous.x, point.y - previous.y)
            distance = math.hypot(point.x - position.x, point.y - position.y)
            if distance < min_distance:
                closest, min_distance = i, distance
        self.current_waypoint_index = closest
        arc_length = 0.0
        target = closest
        while target + 1 < len(self.waypoints) and arc_length < self.lookahead_distance:
            previous = self.waypoints[target].pose.position
            target += 1
            point = self.waypoints[target].pose.position
            arc_length += math.hypot(point.x - previous.x, point.y - previous.y)
        return self.waypoints[target]

    def choose_best_path(self, possible_paths):
        """过滤碰撞及无法制动的轨迹，再按目标、朝向、净空等加权评分。"""
        if self.odom_data is None or self.goal_x is None or self.goal_y is None:
            return 0.0, 0.0
        pose = self.odom_data.pose.pose
        goal_distance = math.hypot(self.goal_x - pose.position.x,
                                   self.goal_y - pose.position.y)
        if goal_distance <= self.goal_tolerance:
            self.goal_reached = True
            return 0.0, 0.0
        target = self.find_closest_waypoint()
        if target is None:
            return 0.0, 0.0
        tx, ty = target.pose.position.x, target.pose.position.y
        if self.obstacle_detected and self.last_obstacle is not None:
            # 将局部目标移到首选绕行侧；硬碰撞约束仍决定轨迹是否可行。
            # 避免只有方向奖励时持续原地旋转，却没有平移绕行目标。
            route_heading = math.atan2(ty - pose.position.y, tx - pose.position.x)
            offset = (self.last_obstacle['radius'] + self.robot_radius
                      + self.safety_margin + .25)
            direction = self.preferred_turn_direction or -1
            tx -= direction * math.sin(route_heading) * offset
            ty += direction * math.cos(route_heading) * offset
        q = pose.orientation
        _, _, yaw = euler_from_quaternion([q.x, q.y, q.z, q.w])
        target_heading = math.atan2(ty - pose.position.y, tx - pose.position.x)
        heading_error = abs(self.normalize_angle(target_heading - yaw))
        # 当目标在侧面或身后时先转向；否则速度奖励会让低转速机器人持续画圆。
        alignment = max(0.0, math.cos(heading_error)) ** 2
        desired_speed = min(self.max_speed * alignment,
                            0.8 * goal_distance,
                            math.sqrt(2 * self.max_accel *
                                      max(0.0, goal_distance - self.goal_tolerance)))
        window = self.dynamic_window()
        if window is None:
            return 0.0, 0.0
        # 已在运动时按动态窗口逐周期减速，保持加速度约束。
        speed_limit = max(window[0], desired_speed)
        # 仅使用当前前方局部路径，避免弯道或自交路径的远处路点吸引机器人。
        reference = []
        arc_length = 0.0
        for waypoint in self.waypoints[self.current_waypoint_index:]:
            point = waypoint.pose.position
            if reference:
                arc_length += math.hypot(point.x - reference[-1][0], point.y - reference[-1][1])
            reference.append((point.x, point.y))
            if arc_length >= self.lookahead_distance + self.max_speed * self.predict_time:
                break
        reference = np.asarray(reference)
        best_score = float('-inf')
        best_speed, best_turn = 0.0, 0.0
        for speed, turn, path in possible_paths:
            if not path or speed > speed_limit + 1e-9:
                continue
            clearance = self.path_clearance(path)
            # 保留控制延迟和制动所需空间；碰撞不能靠其它奖励抵消。
            braking_distance = speed * self.step_time + speed * speed / (2 * self.max_accel)
            if clearance <= braking_distance:
                continue
            clearance_score = 0.0 if math.isinf(clearance) else -1.0 / (1.0 + clearance)
            goal_score = -math.hypot(path[-1][0] - tx, path[-1][1] - ty)
            predicted_yaw = yaw + turn * self.predict_time
            heading_score = -abs(self.normalize_angle(target_heading - predicted_yaw)) / math.pi
            trajectory = np.asarray(path)
            distances = np.linalg.norm(trajectory[:, None, :] - reference[None, :, :], axis=2)
            path_score = -float(np.mean(np.min(distances, axis=1)))
            # 减速接近终点，避免强制最小速度导致越过目标。
            speed_score = -abs(speed - desired_speed) / self.max_speed
            smoothness_score = -(abs(speed - self.last_cmd_vel['linear']) / self.max_speed
                                 + abs(turn - self.last_cmd_vel['angular']) / self.max_turn)
            direction_score = 0.0
            if self.obstacle_detected and self.preferred_turn_direction is not None:
                direction_score = self.preferred_turn_direction * turn / self.max_turn
            total_score = self.score_trajectory(goal_score, heading_score, clearance_score,
                                                path_score, speed_score, smoothness_score,
                                                direction_score)
            if total_score is None or not math.isfinite(total_score):
                continue
            if total_score > best_score:
                best_score = total_score
                best_speed, best_turn = speed, turn
        # 所有轨迹不可行时停车，不强制前进。
        rospy.loginfo_throttle(1.0,
            "DWA跟踪: xy=(%.2f,%.2f), yaw=%.2f, target=(%.2f,%.2f), index=%d/%d, v=%.2f, w=%.2f" %
            (pose.position.x, pose.position.y, yaw, tx, ty, self.current_waypoint_index,
             len(self.waypoints), best_speed, best_turn))
        return best_speed, best_turn

    def score_trajectory(self, goal_score, heading_score, clearance_score,
                         path_score, speed_score, smoothness_score, direction_score):
        """TODO-D2：组合各项评分，返回用于比较候选轨迹的有限数值。"""

        return (self.goal_weight*goal_score + self.heading_weight*heading_score
                + self.clearance_weight*clearance_score + self.path_weight*path_score
                + self.speed_weight*speed_score + self.smoothness_weight*smoothness_score
                + self.direction_weight*direction_score)


    def publish_stop(self):
        self.cmd_publisher.publish(Twist())
        self.last_cmd_vel = {'linear': 0.0, 'angular': 0.0}

    def movement_loop(self, event):
        if not self.has_path or self.goal_reached:
            if self.goal_reached:
                self.has_path = False
                self.has_goal = False
            self.publish_stop()
            return
        now = rospy.Time.now()
        if (self.odom_data is None or self.pointcloud_data is None
                or self.last_odom_time is None or self.last_pointcloud_time is None
                or (now - self.last_odom_time).to_sec() > self.data_timeout
                or (now - self.last_pointcloud_time).to_sec() > self.data_timeout):
            rospy.logwarn_throttle(1, "定位或点云缺失/超时，停车等待")
            self.publish_stop()
            return
        self.check_obstacles()
        self.adapt_parameters()
        
        if not self.pointcloud_valid:
            self.publish_stop()
            return
        possible_paths = self.generate_paths()
        speed, turn = self.choose_best_path(possible_paths)
        if self.goal_reached:
            self.has_path = False
            self.has_goal = False
            self.obstacle_avoidance_active = False
            self.preferred_turn_direction = None
            self.publish_obstacle_status(0)
            self.publish_stop()
            return
        # 直接发布已评分的可达速度；二次平滑会改变轨迹并破坏碰撞检查结果。
        cmd = Twist()
        cmd.linear.x = speed
        cmd.angular.z = turn
        self.cmd_publisher.publish(cmd)
        self.last_cmd_vel = {'linear': speed, 'angular': turn}
        self.publish_path_visualization(possible_paths)

    def publish_path_visualization(self, possible_paths):
        """发布路径可视化标记"""
        marker = Marker()
        marker.header.frame_id = "map"
        marker.header.stamp = rospy.Time.now()
        marker.type = Marker.LINE_LIST
        marker.action = Marker.ADD
        marker.scale.x = 0.01
        marker.color.r = 1.0
        marker.color.a = 1.0
        
        for _, _, path in possible_paths:
            # LINE_LIST按线段成对存储，避免不同候选轨迹之间出现连线。
            for start, end in zip(path, path[1:]):
                for x, y in (start, end):
                    point = Point()
                    point.x = x
                    point.y = y
                    point.z = 0.0
                    marker.points.append(point)
                
        self.path_publisher.publish(marker)
        
    def publish_filtered_points(self, points):
        """发布过滤后的点云可视化"""
        marker = Marker()
        marker.header.frame_id = "map"
        marker.header.stamp = rospy.Time.now()
        marker.type = Marker.POINTS
        marker.action = Marker.ADD
        marker.scale.x = 0.01
        marker.scale.y = 0.01
        marker.color.r = 0.0
        marker.color.g = 1.0
        marker.color.b = 0.0
        marker.color.a = 1.0
        
        for x, y, _ in points:
            point = Point()
            point.x = x
            point.y = y
            point.z = 0.0
            marker.points.append(point)
        
        self.filtered_points_pub.publish(marker)
        
    def run(self):
        """运行融合 DWA 与 G1 位置控制逻辑的局部规划器。"""
        rospy.spin()    # 让节点进入循环，持续处理回调（如订阅消息、定时器等），直到节点被关闭

# 表示只有直接运行本脚本时才会执行下面的代码（被 import 时不会执行）
if __name__ == '__main__':
    try:
        planner = DWAPlanner()
        planner.run()
    except rospy.ROSInterruptException:
        pass # Test
