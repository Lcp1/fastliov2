/* 
This file is part of FAST-LIVO2: Fast, Direct LiDAR-Inertial-Visual Odometry.

Developer: Chunran Zheng <zhengcr@connect.hku.hk>

For commercial use, please contact me at <zhengcr@connect.hku.hk> or
Prof. Fu Zhang at <fuzhang@hku.hk>.

This file is subject to the terms and conditions outlined in the 'LICENSE' file,
which is included as part of this source code package.
*/

#ifndef VOXEL_MAP_H_
#define VOXEL_MAP_H_

#include "common_lib.h"
#include <Eigen/Dense>
#include <fstream>
#include <math.h>
#include <mutex>
#include <omp.h>
#include <pcl/common/io.h>
#include <ros/ros.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <visualization_msgs/Marker.h>
#include <visualization_msgs/MarkerArray.h>

#define VOXELMAP_HASH_P 116101
#define VOXELMAP_MAX_N 10000000000

static int voxel_plane_id = 0;

typedef struct VoxelMapConfig
{
  // 根体素边长，单位为米。
  double max_voxel_size_;
  // 八叉树允许达到的最大层数。
  int max_layer_;
  // 每帧状态估计允许执行的最大迭代次数。
  int max_iterations_;
  // 各八叉树层开始初始化所需的点数阈值。
  std::vector<int> layer_init_num_;
  // 单个节点最多保留的点数。
  int max_points_num_;
  // PCA 最小特征值的平面判定阈值。
  double planner_threshold_;
  // LiDAR 光束角度误差参数。
  double beam_err_;
  // LiDAR 测距误差参数，单位为米。
  double dept_err_;
  // 点到平面残差的统计门限倍数。
  double sigma_num_;
  // 是否发布平面地图可视化消息。
  bool is_pub_plane_map_;

  // config of local map sliding
  // 局部地图滑动触发的位移阈值，单位为米。
  double sliding_thresh;
  // 是否启用局部地图滑动清理。
  bool map_sliding_en;
  // 以当前位置为中心保留的根体素半径。
  int half_map_size;
} VoxelMapConfig;

typedef struct PointToPlane
{
  // 点在 LiDAR 机体系中的坐标。
  Eigen::Vector3d point_b_;
  // 点在世界坐标系中的坐标。
  Eigen::Vector3d point_w_;
  // 匹配平面的单位法向量。
  Eigen::Vector3d normal_;
  // 匹配平面的中心点。
  Eigen::Vector3d center_;
  // 平面参数估计协方差。
  Eigen::Matrix<double, 6, 6> plane_var_;
  // 点在机体系中的测量协方差。
  M3D body_cov_;
  // 匹配平面所在的八叉树层数。
  int layer_;
  // 平面方程中的常数项，满足 n^T p + d = 0。
  double d_;
  // 当前约束使用的特征值信息。
  double eigen_value_;
  // 当前点面约束是否有效。
  bool is_valid_;
  // 点代入平面方程得到的有符号距离。
  float dis_to_plane_;
} PointToPlane;

typedef struct VoxelPlane
{
  // 平面点集中心，单位为米。
  Eigen::Vector3d center_;
  // 平面单位法向量。
  Eigen::Vector3d normal_;
  // 平面局部 y 方向特征向量。
  Eigen::Vector3d y_normal_;
  // 平面局部 x 方向特征向量。
  Eigen::Vector3d x_normal_;
  // 平面点集的 3D 协方差矩阵。
  Eigen::Matrix3d covariance_;
  // 平面中心和法向量参数的协方差。
  Eigen::Matrix<double, 6, 6> plane_var_;
  // 平面在最大特征向量方向上的有效半径，单位为米。
  float radius_ = 0;
  // 最小特征值，反映点集沿法向量方向的厚度。
  float min_eigen_value_ = 1;
  // 中间特征值，反映平面内的次要展开程度。
  float mid_eigen_value_ = 1;
  // 最大特征值，反映平面内的主要展开程度。
  float max_eigen_value_ = 1;
  // 平面方程常数项，满足 n^T p + d = 0。
  float d_ = 0;
  // 用于拟合该平面的点数。
  int points_size_ = 0;
  // 当前节点是否被判定为平面。
  bool is_plane_ = false;
  // 当前平面参数是否已经初始化。
  bool is_init_ = false;
  // 平面的全局可视化 ID。
  int id_ = 0;
  // 当前平面是否在最近一次更新后需要发布。
  bool is_update_ = false;
  // 初始化平面参数、协方差和几何中心。
  VoxelPlane()
  {
    plane_var_ = Eigen::Matrix<double, 6, 6>::Zero();
    covariance_ = Eigen::Matrix3d::Zero();
    center_ = Eigen::Vector3d::Zero();
    normal_ = Eigen::Vector3d::Zero();
  }
} VoxelPlane;

class VOXEL_LOCATION
{
public:
  // 根体素在 X 方向的整数索引。
  int64_t x;
  // 根体素在 Y 方向的整数索引。
  int64_t y;
  // 根体素在 Z 方向的整数索引。
  int64_t z;

  // 构造三维根体素坐标，默认坐标为原点。
  VOXEL_LOCATION(int64_t vx = 0, int64_t vy = 0, int64_t vz = 0) : x(vx), y(vy), z(vz) {}

  // 判断两个根体素坐标是否完全相同。
  bool operator==(const VOXEL_LOCATION &other) const { return (x == other.x && y == other.y && z == other.z); }
};

// Hash value
namespace std
{
template <> struct hash<VOXEL_LOCATION>
{
  // 将三维根体素坐标映射为 unordered_map 使用的哈希值。
  int64_t operator()(const VOXEL_LOCATION &s) const
  {
    using std::hash;
    using std::size_t;
    return ((((s.z) * VOXELMAP_HASH_P) % VOXELMAP_MAX_N + (s.y)) * VOXELMAP_HASH_P) % VOXELMAP_MAX_N + (s.x);
  }
};
} // namespace std

struct DS_POINT
{
  // 点的三维坐标。
  float xyz[3];
  // 点的反射强度。
  float intensity;
  // 该点的累计计数。
  int count = 0;
};

// 根据 LiDAR 点、距离误差和角度误差计算机体系点测量协方差。
void calcBodyCov(Eigen::Vector3d &pb, const float range_inc, const float degree_inc, Eigen::Matrix3d &cov);

class VoxelOctoTree
{

public:
  // 默认构造八叉树节点；当前主流程主要使用带参数构造函数。
  VoxelOctoTree() = default;
  // 当前节点暂存的点及其协方差。
  std::vector<pointWithVar> temp_points_;
  // 当前节点持有的平面模型。
  VoxelPlane *plane_ptr_;
  // 当前节点在八叉树中的层级，根节点为 0。
  int layer_;
  // 节点状态：0 表示叶节点，1 表示仍需继续细分。
  int octo_state_;
  // 当前节点的最多八个子节点。
  VoxelOctoTree *leaves_[8];
  // 当前节点空间中心的三维坐标，单位为米。
  double voxel_center_[3];
  // 各层节点的初始化点数阈值。
  std::vector<int> layer_init_num_;
  // 当前节点边长的四分之一，单位为米。
  float quater_length_;
  // PCA 最小特征值的平面判定阈值。
  float planer_threshold_;
  // 节点开始初始化或拟合平面所需的最小点数。
  int points_size_threshold_;
  // 累积多少个新点后重新拟合一次平面。
  int update_size_threshold_;
  // 当前节点允许缓存的最大点数。
  int max_points_num_;
  // 八叉树允许达到的最大层级。
  int max_layer_;
  // 当前节点自上次初始化或更新后新增的点数。
  int new_points_;
  // 是否已经完成当前节点的八叉树初始化。
  bool init_octo_;
  // 是否允许继续缓存新点并更新平面。
  bool update_enable_;

  // 创建八叉树节点并初始化层级、点数阈值、子节点和平面对象。
  VoxelOctoTree(int max_layer, int layer, int points_size_threshold, int max_points_num, float planer_threshold)
      : max_layer_(max_layer), layer_(layer), points_size_threshold_(points_size_threshold), max_points_num_(max_points_num),
        planer_threshold_(planer_threshold)
  {
    temp_points_.clear();
    octo_state_ = 0;
    new_points_ = 0;
    update_size_threshold_ = 5;
    init_octo_ = false;
    update_enable_ = true;
    for (int i = 0; i < 8; i++)
    {
      leaves_[i] = nullptr;
    }
    plane_ptr_ = new VoxelPlane;
  }

  // 递归释放八个子节点及当前节点持有的平面对象。
  ~VoxelOctoTree()
  {
    for (int i = 0; i < 8; i++)
    {
      delete leaves_[i];
    }
    delete plane_ptr_;
  }
  // 使用节点点集进行 PCA，判断节点是否为平面并更新平面参数。
  void init_plane(const std::vector<pointWithVar> &points, VoxelPlane *plane);
  // 根据当前缓存点初始化节点；非平面节点继续进行八叉树细分。
  void init_octo_tree();
  // 将当前节点的缓存点分配到最多八个子节点并递归初始化。
  void cut_octo_tree();
  // 将一个带协方差的世界点增量插入八叉树并更新平面。
  void UpdateOctoTree(const pointWithVar &pv);

  // 按点的空间位置递归查找对应的叶节点或当前可用节点。
  VoxelOctoTree *find_correspond(Eigen::Vector3d pw);
  // 按八叉树路径插入点，并返回最终接收该点的节点。
  VoxelOctoTree *Insert(const pointWithVar &pv);
};

// 从 ROS 参数服务器加载体素地图和局部地图配置。
void loadVoxelConfig(ros::NodeHandle &nh, VoxelMapConfig &voxel_config);

class VoxelMapManager
{
public:
  // 默认构造地图管理器；通常由带配置和地图引用的构造函数完成初始化。
  VoxelMapManager() = default;
  // 体素地图和残差构建使用的配置参数。
  VoxelMapConfig config_setting_;
  // 当前处理帧编号。
  int current_frame_id_ = 0;
  // 平面地图可视化消息发布器。
  ros::Publisher voxel_map_pub_;
  // 以根体素坐标为键、八叉树根节点为值的稀疏地图。
  std::unordered_map<VOXEL_LOCATION, VoxelOctoTree *> voxel_map_;

  // 当前帧去畸变后的原始点云。
  PointCloudXYZI::Ptr feats_undistort_;
  // 当前帧降采样后的 LiDAR 机体系点云。
  PointCloudXYZI::Ptr feats_down_body_;
  // 当前帧降采样后的世界系点云。
  PointCloudXYZI::Ptr feats_down_world_;

  // LiDAR 到机体或外部参考坐标系的旋转外参。
  M3D extR_;
  // LiDAR 到机体或外部参考坐标系的平移外参。
  V3D extT_;
  // 单帧地图残差构建耗时和 EKF 耗时。
  float build_residual_time, ekf_time;
  // 累计平均残差构建耗时。
  float ave_build_residual_time = 0.0;
  // 累计平均 EKF 处理耗时。
  float ave_ekf_time = 0.0;
  // 已处理的扫描数量。
  int scan_count = 0;
  // 当前地图管理器使用的 LiDAR 状态及协方差。
  StatesGroup state_;
  // 上一次保存的估计位置。
  V3D position_last_;

  // 上一次执行局部地图滑动时的位置。
  V3D last_slide_position = {0,0,0};

  // 当前估计姿态对应的 ROS 四元数。
  geometry_msgs::Quaternion geoQuat_;

  // 当前帧降采样点数量。
  int feats_down_size_;
  // 当前帧有效点面约束数量。
  int effct_feat_num_;
  // 当前帧点的叉乘矩阵列表，用于构造状态 Jacobian。
  std::vector<M3D> cross_mat_list_;
  // 当前帧点的机体系测量协方差列表。
  std::vector<M3D> body_cov_list_;
  // 当前帧点及其世界坐标和协方差。
  std::vector<pointWithVar> pv_list_;
  // 当前帧通过地图匹配得到的点面约束列表。
  std::vector<PointToPlane> ptpl_list_;

  // 绑定配置和顶层根体素地图，并初始化当前帧点云缓存。
  VoxelMapManager(VoxelMapConfig &config_setting, std::unordered_map<VOXEL_LOCATION, VoxelOctoTree *> &voxel_map)
      : config_setting_(config_setting), voxel_map_(voxel_map)
  {
    current_frame_id_ = 0;
    feats_undistort_.reset(new PointCloudXYZI());
    feats_down_body_.reset(new PointCloudXYZI());
    feats_down_world_.reset(new PointCloudXYZI());
  };

  // 基于点到平面残差执行迭代 EKF，更新当前 LiDAR 状态。
  void StateEstimation(StatesGroup &state_propagat);
  // 将机体系点云按外参和位姿变换到目标坐标系。
  void TransformLidar(const Eigen::Matrix3d rot, const Eigen::Vector3d t, const PointCloudXYZI::Ptr &input_cloud,
                      pcl::PointCloud<pcl::PointXYZI>::Ptr &trans_cloud);

  // 使用当前帧世界系点云创建初始根体素地图。
  void BuildVoxelMap();
  // 根据输入点所在根体素生成可视化颜色。
  V3F RGBFromVoxel(const V3D &input_point);

  // 将当前帧点及其协方差增量写入已有或新建的根体素。
  void UpdateVoxelMap(const std::vector<pointWithVar> &input_points);

  // 并行查找当前帧点对应的有效点到平面约束。
  void BuildResidualListOMP(std::vector<pointWithVar> &pv_list, std::vector<PointToPlane> &ptpl_list);

  // 在一棵八叉树中递归筛选平面，输出概率最高的有效残差。
  void build_single_residual(pointWithVar &pv, const VoxelOctoTree *current_octo, const int current_layer, bool &is_sucess, double &prob,
                             PointToPlane &single_ptpl);

  // 收集并发布已更新的平面体素可视化 Marker。
  void pubVoxelMap();

  // 按当前位置和滑动阈值清理远离当前局部地图的根体素。
  void mapSliding();
  // 删除给定三维索引范围之外的根体素及其整棵八叉树。
  void clearMemOutOfMap(const int& x_max,const int& x_min,const int& y_max,const int& y_min,const int& z_max,const int& z_min );

private:
  // 递归收集节点及子树中需要发布的平面。
  void GetUpdatePlane(const VoxelOctoTree *current_octo, const int pub_max_voxel_layer, std::vector<VoxelPlane> &plane_list);

  // 将单个平面转换为 ROS 圆柱 Marker 并加入发布数组。
  void pubSinglePlane(visualization_msgs::MarkerArray &plane_pub, const std::string plane_ns, const VoxelPlane &single_plane, const float alpha,
                      const Eigen::Vector3d rgb);
  // 根据三个正交方向向量计算平面可视化所需的四元数。
  void CalcVectQuation(const Eigen::Vector3d &x_vec, const Eigen::Vector3d &y_vec, const Eigen::Vector3d &z_vec, geometry_msgs::Quaternion &q);

  // 将归一化标量映射为 Jet 颜色表中的 RGB 值。
  void mapJet(double v, double vmin, double vmax, uint8_t &r, uint8_t &g, uint8_t &b);
};
typedef std::shared_ptr<VoxelMapManager> VoxelMapManagerPtr;

#endif // VOXEL_MAP_H_