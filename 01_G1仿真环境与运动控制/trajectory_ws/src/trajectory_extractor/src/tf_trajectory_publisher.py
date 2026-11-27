import rospy 
import tf2_ros
from gazebo_msgs.msg import ModelStates
from nav_msgs.msg import Path
from geometry_msgs.msg import PoseStamped, TransformStamped
class TrajectoryPublisher:
    def __init__(self):
        self.path_pub = rospy.Publisher('/robot_trajectory', Path, queue_size=10)
        self.path = Path()
        self.path.header.frame_id = 'world'
        self.tf_broadcaster = tf2_ros.TransformBroadcaster()
        self.sub = rospy.Subscriber('/gazebo/model_states', ModelStates,self.callback)
        self.last_publish_time = 0.0 # 用于节流发布
    def callback(self, msg):
        current_time = rospy.Time.now().to_sec()
        # 节流发布，限制频率为 ~30 Hz
        if current_time - self.last_publish_time < 0.033:
            return
        self.last_publish_time = current_time
        for i, name in enumerate(msg.name):
            if name == 'g1_12dof_gazebo':
    # 发布轨迹
                pose = PoseStamped()
                pose.header.stamp = rospy.Time.now()
                pose.header.frame_id = 'world'
                pose.pose = msg.pose[i] 
                self.path.poses.append(pose)
                # 限制最大点数为 5000，避免内存溢出
            if len(self.path.poses) > 5000:
                self.path.poses.pop(0)
            self.path.header.stamp = rospy.Time.now() #同步
            self.path_pub.publish(self.path)
            # 发布 TF 变换（world -> pelvis）
            t = TransformStamped()
            t.header.stamp = rospy.Time.now()
            t.header.frame_id = 'world'
            t.child_frame_id = 'pelvis'
            t.transform.translation.x = msg.pose[i].position.x
            t.transform.translation.y = msg.pose[i].position.y
            t.transform.translation.z = msg.pose[i].position.z
            t.transform.rotation = msg.pose[i].orientation
            self.tf_broadcaster.sendTransform(t)
if __name__ == '__main__':
    rospy.init_node('trajectory_publisher')
    traj_pub = TrajectoryPublisher()
    rospy.spin()