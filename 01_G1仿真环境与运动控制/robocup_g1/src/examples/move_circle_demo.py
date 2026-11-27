#!/usr/bin/env python

import rospy
from unitree_legged_msgs.msg import MoveCmd
import time

def Move(vx, vy, vyaw, move_time=0.0):
    """
    控制机器人移动的函数
    Args:
        vx: 左右方向速度 (正值为前进，负值为后退)
        vy: 前后方向速度 (正值为右移，负值为左移)
        vyaw: 旋转速度 (正值为顺时针旋转，负值为逆时针旋转)
        move_time: 移动持续时间(秒)，0表示持续移动直到下一个命令
    """
    pub = rospy.Publisher('/g1_12dof_gazebo/move_controller/command', MoveCmd, queue_size=10)
    command = MoveCmd()
    command.vx = vx
    command.vy = vy
    command.vyaw = vyaw
       
    if move_time > 0:
        # 如果指定了移动时间，则发布命令并等待指定时间
        start_time = time.time()
        while time.time() - start_time < move_time and not rospy.is_shutdown():
            pub.publish(command)
            rospy.sleep(0.1)  # 100ms interval
        # 发送停止命令
        command.vx = 0
        command.vy = 0
        command.vyaw = 0
        pub.publish(command)
    else:
        # 如果没有指定时间，则只发送一次命令
        pub.publish(command)
    
    

def MoveCircle():

    pub = rospy.Publisher('/g1_12dof_gazebo/move_controller/command', MoveCmd, queue_size=10) # 创建发布器

    command = MoveCmd()

    rospy.sleep(1)

    #
    for i in range(25):
        
        command.vx = 0
        command.vy = 1
        command.vyaw = 0

        pub.publish(command)
        rospy.sleep(0.1)


    #
    #
    for i in range(3):

        command.vx = 0
        command.vy = 0
        command.vyaw = -1

        pub.publish(command)
        rospy.sleep(0.1)

    #
    while not rospy.is_shutdown():
        rospy.sleep(1)

def main():

    rospy.init_node('move_g1_demo', anonymous=True)

    rospy.loginfo("start")

    MoveCircle()


if __name__ == '__main__':
    main()
