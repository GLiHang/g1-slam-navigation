# 将三维点云地图投影到二维坐标系里，生成栅格地图

import open3d as o3d
import numpy as np
from PIL import Image
import yaml
from pathlib import Path

# 配置参数

RESOLUTION = 0.05 #像素
OCCUPIDED_THRESH = 0.65 #生成栅格后，一个栅格的大小
FREE_THRESH = 0.196 #非占据栅格的大小
Z_THRESH = 0.2 #z轴的过滤阈值（单位：米）

# 地图目录：g1_nav/map
MAP_DIR = Path(__file__).resolve().parent.parent / "map"

# 输入的三维点云地图
PCD_FILE = MAP_DIR / "map.pcd"

# 输出的二维地图文件
PGM_FILE = MAP_DIR / "map.pgm"

# 输出的地图配置文件
YAML_FILE = MAP_DIR / "map.yaml"

#主函数
def main():
    # 读取点云数据
    pcd = o3d.io.read_point_cloud(str(PCD_FILE))
    points = np.asarray(pcd.points)
    
    # 过滤无效点
    valid_points = points[~np.isnan(points).any(axis = 1)]
    if len(valid_points) == 0:
        raise ValueError("点云数据中没有有效点")
    
    # 过滤地面点云（z轴的最低部分）
    valid_points = valid_points[valid_points[:, 2] > Z_THRESH]  # Z坐标大于阈值的点保留
    if len(valid_points) == 0:
        raise ValueError("过滤地面点云后没有剩余的有效点")
    
    # 计算点云的边界
    min_x, min_y = np.min(valid_points[:, 0]), np.min(valid_points[:, 1])  # 设置最小值的边界
    max_x, max_y = np.max(valid_points[:, 0]), np.max(valid_points[:, 1])  # 设置最大值的边界
    
    # 计算地图尺寸
    width = int(np.ceil(max_x - min_x) / RESOLUTION) + 1
    height = int(np.ceil(max_y - min_y) / RESOLUTION) + 1
    
    # 创建栅格
    grid_map = np.full((height, width), 255, dtype = np.uint8)
    
    # 填充障碍物（已过滤的地面点）
    for x, y in valid_points[:, 0:2]:    #[:, 0:2]是每个点的0,1下标
        j = int((x - min_x) / RESOLUTION)
        i = int((max_y - y) / RESOLUTION)
        if 0 <= j < width and 0 <= i < height:
            grid_map[i,j] = 0  # 障碍物设置为黑色
    
    # 把地图保存为PGM文件
    Image.fromarray(grid_map).save(str(PGM_FILE))    
    
    # 计算原点坐标（左下角） 
    origin_x = float(min_x)
    origin_y = float(max_y) - (height - 1) * RESOLUTION
    
    # 生成yaml文件
    yaml_data = {
        'image': 'map.pgm',
        'resolution': RESOLUTION,
        'origin': [origin_x, origin_y, 0.0],
        'negate': 0,
        'occupied_thresh': OCCUPIDED_THRESH,
        'free_thresh': FREE_THRESH
    }
    
    # 将yaml文件写进map.yaml中
    with open(YAML_FILE, 'w') as f:
        yaml.dump(yaml_data, f, default_flow_style = None)

if __name__ == "__main__":
    main()
