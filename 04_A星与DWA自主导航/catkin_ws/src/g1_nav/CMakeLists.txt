cmake_minimum_required(VERSION 3.0.2)
project(g1_nav)
find_package(catkin REQUIRED COMPONENTS rospy nav_msgs geometry_msgs sensor_msgs tf tf2_ros visualization_msgs)
catkin_package(CATKIN_DEPENDS rospy nav_msgs geometry_msgs sensor_msgs tf tf2_ros visualization_msgs)
catkin_install_python(PROGRAMS 
    scripts/astar_planner.py 
    scripts/dwa_planner_ros1_mid360.py
    scripts/g1_local_planner.py
    scripts/pcd2pgm.py 
    scripts/g1_position_control.py
    DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
    )

install(DIRECTORY config launch map rviz DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION})
