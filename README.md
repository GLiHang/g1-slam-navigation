# Unitree G1 室内 SLAM、重定位与自主导航

## 项目定位

围绕 Unitree G1 仿真平台，覆盖从机器人仿真控制、Livox MID-360 三维建图、点云重定位，到 3D-to-2D 栅格建图、A* 全局规划和 DWA 局部避障的导航链路。

本仓库只保留项目源码、配置、测试记录和说明文档。大型点云地图、ROS Bag、压缩包、`build`、`devel` 与第三方依赖不提交到 Git 历史。

![G1 navigation occupancy map](04_A星与DWA自主导航/catkin_ws/src/g1_nav/map/preview/map.png)

## 内容结构

| 子目录 | 对应原项目 | 主要内容 |
| --- | --- | --- |
| `01_G1仿真环境与运动控制` | 原 `1` | G1 Gazebo 仿真、状态机、ROS 控制接口、基础轨迹运动 |
| `03_SLAM与点云重定位` | 原 `3` | MID-360、FAST-LIO 建图、NDT + Fast-GICP 重定位 |
| `04_A星与DWA自主导航` | 原 `4` | 3D-to-2D 栅格建图、A* 全局规划、DWA 局部避障 |

## 项目重点

- 使用 FAST-LIO 和 Livox MID-360 完成三维点云建图。
- 使用体素降采样、RANSAC 地面拟合和法向空间采样控制配准规模。
- 使用 NDT 粗配准与 Fast-GICP 连续配准实现重定位。
- 生成 0.05 m 分辨率栅格地图并实现八邻域 A* 全局规划。
- 实现点云 DWA 局部避障、障碍聚类及传感器异常停车。

## 验证边界

- 当前结果来自 Gazebo/RViz 仿真。
- SLAM 项目尚无最终 ATE/RMSE 结果时，不应在简历或面试中声称达到特定定位精度。

## 依赖与复现

复现前需要安装 ROS Noetic，并按各源码包 README 准备 Livox SDK、Livox ROS Driver、FAST-LIO、Fast-GICP、PCL 等依赖。第三方项目保留其原有许可证和版权声明；本仓库中的适配代码应在对应上游项目基础上使用。

大型 PCD 地图不包含在仓库中。运行导航前需使用本项目的 FAST-LIO 流程重新生成地图，或从项目发布页获取地图文件。
