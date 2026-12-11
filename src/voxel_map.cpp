/* 
This file is part of FAST-LIVO2: Fast, Direct LiDAR-Inertial-Visual Odometry.

Developer: Chunran Zheng <zhengcr@connect.hku.hk>

For commercial use, please contact me at <zhengcr@connect.hku.hk> or
Prof. Fu Zhang at <fuzhang@hku.hk>.

This file is subject to the terms and conditions outlined in the 'LICENSE' file,
which is included as part of this source code package.
*/

#include "voxel_map.h"

/*
 * =============================================================================================
 * 文件说明：
 *   本文件实现 FAST-LIVO2 的 LiDAR 体素地图（VoxelMapManager）与八叉树节点（VoxelOctoTree）。
 *
 *   整体思路：
 *     - 世界系点云按固定边长 max_voxel_size_ 划分为根体素，根体素以 VOXEL_LOCATION 为键
 *       存放在 unordered_map 中，实现稀疏、可哈希的地图存储；
 *     - 每个根体素内部是一棵八叉树：节点点数足够且能通过 PCA 判定为平面时成为叶节点，
 *       否则继续细分为 8 个子节点，从而用少量平面模型描述大范围结构；
 *     - LiDAR 定位时在八叉树中为当前帧每个点查找最可能的平面，构建点到平面残差，
 *       再用迭代 EKF（StateEstimation）求解位姿；
 *     - 地图随载体运动增量更新，并通过滑动窗口（mapSliding）删除远处的体素以控制内存。
 *
 *   主要流程：
 *     BuildVoxelMap() / UpdateVoxelMap()  ->  BuildResidualListOMP()
 *       -> build_single_residual()  ->  StateEstimation()  ->  mapSliding()
 *
 *   坐标与符号约定：
 *     - point_b_   ：LiDAR 机体系坐标；
 *     - point_this ：经 LiDAR->IMU 外参 extR_/extT_ 变换后的体系坐标；
 *     - point_w_   ：世界系坐标；
 *     - 平面方程   ：n^T * p + d = 0，n 为单位法向量；
 *     - 协方差传播 ：cov_out = J * cov_in * J^T。
 * =============================================================================================
 */

// ---------------------------------------------------------------------------------------------
// 功能：根据 LiDAR 测距误差与光束角度误差，计算体系点 pb 的三维测量协方差 cov。
// 输入：pb         —— LiDAR 体系下的点坐标（引用，z 为 0 时会被微调）
//       range_inc  —— 测距误差标准差（m）
//       degree_inc —— 光束角度误差（deg）
// 输出：cov        —— 3x3 点测量协方差矩阵（体系）
// 逻辑：把误差分解为沿视线方向的测距误差和垂直于视线的角度误差：
//       cov = d * σ_r^2 * d^T + A * diag(σ_θ^2, σ_θ^2) * A^T，
//       其中 d 为视线单位向量，A = range * [d]_x * N 把角度误差映射到笛卡尔空间。
// 注意：pb 是引用参数，z=0 时会被就地改为 0.0001，避免构造切向基向量时除零。
// ---------------------------------------------------------------------------------------------
void calcBodyCov(Eigen::Vector3d &pb, const float range_inc, const float degree_inc, Eigen::Matrix3d &cov)
{
  // 防止方向向量 z 分量为 0 导致后面构造切向基向量时除零
  if (pb[2] == 0) pb[2] = 0.0001;
  // 视线距离及测距方差
  float range = sqrt(pb[0] * pb[0] + pb[1] * pb[1] + pb[2] * pb[2]);
  float range_var = range_inc * range_inc;
  // 两个正交切向方向上的角度误差方差（角度转弧度后取 sin^2）
  Eigen::Matrix2d direction_var;
  direction_var << pow(sin(DEG2RAD(degree_inc)), 2), 0, 0, pow(sin(DEG2RAD(degree_inc)), 2);
  // 视线单位向量
  Eigen::Vector3d direction(pb);
  direction.normalize();
  // 视线单位向量的反对称矩阵 [d]_x
  Eigen::Matrix3d direction_hat;
  direction_hat << 0, -direction(2), direction(1), direction(2), 0, -direction(0), -direction(1), direction(0), 0;
  // 构造与视线垂直的切向基向量：任取 (1,1,·) 使其与 d 正交再归一化
  Eigen::Vector3d base_vector1(1, 1, -(direction(0) + direction(1)) / direction(2));
  base_vector1.normalize();
  // 第二个切向基向量 = base1 × d
  Eigen::Vector3d base_vector2 = base_vector1.cross(direction);
  base_vector2.normalize();
  // N 的列向量为两个切向基向量
  Eigen::Matrix<double, 3, 2> N;
  N << base_vector1(0), base_vector2(0), base_vector1(1), base_vector2(1), base_vector1(2), base_vector2(2);
  // A = range * [d]_x * N：把切向角度误差映射为体系笛卡尔位移
  Eigen::Matrix<double, 3, 2> A = range * direction_hat * N;
  // 测距误差（沿视线）+ 角度误差（切向）两部分叠加
  cov = direction * range_var * direction.transpose() + A * direction_var * A.transpose();
}

// ---------------------------------------------------------------------------------------------
// 功能：从 ROS 参数服务器读取体素地图相关配置，填充 VoxelMapConfig。
// 输入：nh —— ROS 节点句柄；voxel_config —— 待填充的配置结构体（引用）
// 输出：voxel_config 的各字段被写入（未配置的项使用默认值）
// 逻辑：依次读取发布、LIO 八叉树/平面判定、局部地图滑动三组参数。
// 注意：参数名需与 config/*.yaml 中的层级保持一致。
// ---------------------------------------------------------------------------------------------
void loadVoxelConfig(ros::NodeHandle &nh, VoxelMapConfig &voxel_config)
{
  // 是否发布平面地图可视化
  nh.param<bool>("publish/pub_plane_en", voxel_config.is_pub_plane_map_, false);

  // LIO 八叉树与平面判定参数：最大层数、根体素边长、PCA 平面阈值等
  nh.param<int>("lio/max_layer", voxel_config.max_layer_, 1);
  nh.param<double>("lio/voxel_size", voxel_config.max_voxel_size_, 0.5);
  nh.param<double>("lio/min_eigen_value", voxel_config.planner_threshold_, 0.01);
  nh.param<double>("lio/sigma_num", voxel_config.sigma_num_, 3);
  nh.param<double>("lio/beam_err", voxel_config.beam_err_, 0.02);
  nh.param<double>("lio/dept_err", voxel_config.dept_err_, 0.05);
  nh.param<vector<int>>("lio/layer_init_num", voxel_config.layer_init_num_, vector<int>{5,5,5,5,5});
  nh.param<int>("lio/max_points_num", voxel_config.max_points_num_, 50);
  nh.param<int>("lio/max_iterations", voxel_config.max_iterations_, 5);

  // 局部地图滑动窗口参数：是否启用、保留半径（体素数）、触发位移阈值（m）
  nh.param<bool>("local_map/map_sliding_en", voxel_config.map_sliding_en, false);
  nh.param<int>("local_map/half_map_size", voxel_config.half_map_size, 100);
  nh.param<double>("local_map/sliding_thresh", voxel_config.sliding_thresh, 8);
}

// ---------------------------------------------------------------------------------------------
// 功能：对节点内的点集做 PCA 平面拟合，判定是否为平面，并计算平面参数及其协方差。
// 输入：points —— 节点内带测量协方差的点集（point_w 为世界系坐标）
//       plane  —— 待更新的平面对象
// 输出：plane 的 center_/normal_/x_normal_/y_normal_/特征值/d_/plane_var_/is_plane_ 等字段
// 逻辑：1) 累加一阶矩与二阶矩，求质心和 3D 协方差；
//       2) 特征分解，最小特征值对应法向量；
//       3) 最小特征值小于阈值则判为平面，并按一阶扰动传播点协方差得到平面参数协方差；
//       4) 否则标记为非平面，供上层继续八叉树细分。
// 注意：plane_var_ 的参数排列顺序为 [特征向量(法向); 中心]，与残差构建时的 J_nq 对应。
// ---------------------------------------------------------------------------------------------
void VoxelOctoTree::init_plane(const std::vector<pointWithVar> &points, VoxelPlane *plane)
{
  // 清零平面参数，记录参与拟合的点数
  plane->plane_var_ = Eigen::Matrix<double, 6, 6>::Zero();
  plane->covariance_ = Eigen::Matrix3d::Zero();
  plane->center_ = Eigen::Vector3d::Zero();
  plane->normal_ = Eigen::Vector3d::Zero();
  plane->points_size_ = points.size();
  plane->radius_ = 0;
  // 累加 Σp 和 Σp·p^T，用于计算质心与协方差
  for (auto pv : points)
  {
    plane->covariance_ += pv.point_w * pv.point_w.transpose();
    plane->center_ += pv.point_w;
  }
  // 质心 = Σp / N；协方差 = E[p·p^T] - μ·μ^T
  // Σ = (1/N) Σ (p_i - c)(p_i - c)^T
  // = (1/N) Σ [ p_i p_i^T - p_i c^T - c p_i^T + c c^T ]
  // = (1/N) Σ p_i p_i^T  -  [(1/N) Σ p_i] c^T  -  c [(1/N) Σ p_i]^T  +  c c^T
  // = S2/N  -  c c^T  -  c c^T  +  c c^T
  // = S2/N  -  c c^T
  plane->center_ = plane->center_ / plane->points_size_;
  plane->covariance_ = plane->covariance_ / plane->points_size_ - plane->center_ * plane->center_.transpose();
  // 对称协方差矩阵特征分解：特征值 λ 与特征向量 e
  Eigen::EigenSolver<Eigen::Matrix3d> es(plane->covariance_);
  Eigen::Matrix3cd evecs = es.eigenvectors();
  Eigen::Vector3cd evals = es.eigenvalues();
  Eigen::Vector3d evalsReal;
  evalsReal = evals.real();
  // 找出最小/最大特征值下标；三个下标之和为 3，故中间下标 = 3 - min - max
  Eigen::Matrix3f::Index evalsMin, evalsMax;
  evalsReal.rowwise().sum().minCoeff(&evalsMin);
  evalsReal.rowwise().sum().maxCoeff(&evalsMax);
  int evalsMid = 3 - evalsMin - evalsMax;
  // 最小特征值对应法向量，最大/中间特征值对应平面内两个主方向
  Eigen::Vector3d evecMin = evecs.real().col(evalsMin);
  Eigen::Vector3d evecMid = evecs.real().col(evalsMid);
  Eigen::Vector3d evecMax = evecs.real().col(evalsMax);
  // 质心对单点求导的 Jacobian：∂c/∂p_i = I / N
  Eigen::Matrix3d J_Q;
  J_Q << 1.0 / plane->points_size_, 0, 0, 0, 1.0 / plane->points_size_, 0, 0, 0, 1.0 / plane->points_size_;
  // && evalsReal(evalsMid) > 0.05
  //&& evalsReal(evalsMid) > 0.01
  // 平面判定：最小特征值（点集沿法向的厚度）小于阈值
  if (evalsReal(evalsMin) < planer_threshold_)
  {
    // 逐点计算平面参数（特征向量 + 质心）对点坐标的 Jacobian，并传播点协方差
    for (int i = 0; i < points.size(); i++)
    {
      Eigen::Matrix<double, 6, 3> J;
      Eigen::Matrix3d F;
      for (int m = 0; m < 3; m++)
      {
        if (m != (int)evalsMin)
        {
          // 非最小特征值方向：特征向量对点位置的一阶扰动导数
          Eigen::Matrix<double, 1, 3> F_m =
              (points[i].point_w - plane->center_).transpose() / ((plane->points_size_) * (evalsReal[evalsMin] - evalsReal[m])) *
              (evecs.real().col(m) * evecs.real().col(evalsMin).transpose() + evecs.real().col(evalsMin) * evecs.real().col(m).transpose());
          F.row(m) = F_m;
        }
        else
        {
          // 最小特征值对应的特征向量（法向）作为基准方向，其自身扰动项置零
          Eigen::Matrix<double, 1, 3> F_m;
          F_m << 0, 0, 0;
          F.row(m) = F_m;
        }
      }
      // J 前 3 行 = 特征向量导数，后 3 行 = 质心导数
      // J_i = [ J_n,i ]    ← 3×3，法向量对 p_i 的导数（非线性，难）
      //       [ J_c,i ]    ← 3×3，质心对 p_i 的导数（线性，易）
      J.block<3, 3>(0, 0) = evecs.real() * F;
      J.block<3, 3>(3, 0) = J_Q;
      // 累加 J * Σ_point * J^T，得到 6x6 平面参数协方差
      plane->plane_var_ += J * points[i].var * J.transpose();
    }

    // 记录法向量、平面内两个主方向及特征值
    plane->normal_ << evecs.real()(0, evalsMin), evecs.real()(1, evalsMin), evecs.real()(2, evalsMin);
    plane->y_normal_ << evecs.real()(0, evalsMid), evecs.real()(1, evalsMid), evecs.real()(2, evalsMid);
    plane->x_normal_ << evecs.real()(0, evalsMax), evecs.real()(1, evalsMax), evecs.real()(2, evalsMax);
    plane->min_eigen_value_ = evalsReal(evalsMin);
    plane->mid_eigen_value_ = evalsReal(evalsMid);
    plane->max_eigen_value_ = evalsReal(evalsMax);
    // 用最大特征值的平方根作为平面在平面内的有效半径
    plane->radius_ = sqrt(evalsReal(evalsMax));
    // 平面方程 n^T p + d = 0 的常数项 d = -n·c
    plane->d_ = -(plane->normal_(0) * plane->center_(0) + plane->normal_(1) * plane->center_(1) + plane->normal_(2) * plane->center_(2));
    // 标记为平面，并分配全局可视化 ID（仅首次初始化时）
    plane->is_plane_ = true;
    plane->is_update_ = true;
    if (!plane->is_init_)
    {
      plane->id_ = voxel_plane_id;
      voxel_plane_id++;
      plane->is_init_ = true;
    }
  }
  else
  {
    // 不满足平面条件：标记为非平面，上层据此继续细分
    plane->is_update_ = true;
    plane->is_plane_ = false;
  }
}

// ---------------------------------------------------------------------------------------------
// 功能：用节点缓存的 temp_points_ 完成八叉树节点的首次初始化。
// 输入：无（使用成员 temp_points_ 及阈值参数）
// 输出：更新 octo_state_/init_octo_/new_points_/update_enable_/temp_points_，必要时递归细分
// 逻辑：点数超过阈值才拟合平面；是平面则成为叶节点，否则调用 cut_octo_tree() 细分。
// 注意：点数不足时直接返回，节点保持未初始化状态，等待后续点继续累积。
// ---------------------------------------------------------------------------------------------
void VoxelOctoTree::init_octo_tree()
{
  // 点数足够时才尝试拟合平面
  if (temp_points_.size() > points_size_threshold_)
  {
    init_plane(temp_points_, plane_ptr_);
    if (plane_ptr_->is_plane_ == true)
    {
      // 判定为平面：作为叶节点，不再细分
      octo_state_ = 0;
      // new added
      // 平面点已饱和（超过 max_points_num_）：停止更新并释放缓存，避免内存持续增长
      if (temp_points_.size() > max_points_num_)
      {
        update_enable_ = false;
        std::vector<pointWithVar>().swap(temp_points_);
        new_points_ = 0;
      }
    }
    else
    {
      // 不是平面：继续八叉树细分
      octo_state_ = 1;
      cut_octo_tree();
    }
    // 标记初始化完成，重置新增点计数
    init_octo_ = true;
    new_points_ = 0;
  }
}

// ---------------------------------------------------------------------------------------------
// 功能：把当前节点缓存点按空间八分分配到 8 个子节点，并递归初始化子节点。
// 输入：无（使用成员 temp_points_、voxel_center_、quater_length_）
// 输出：创建/填充子节点，递归调用 init_plane()/cut_octo_tree()
// 逻辑：1) 达到最大层数则强制作为叶节点；
//       2) 每个点按与节点中心的相对位置确定八分体编号 leafnum = 4*x + 2*y + z；
//       3) 子节点不存在时新建，并以 quater_length_ 为偏移设置其中心与四分之一边长；
//       4) 子节点点数足够时拟合平面，非平面继续递归细分。
// 注意：temp_points_ 不会被清空，父节点仍保留原始点集。
// ---------------------------------------------------------------------------------------------
void VoxelOctoTree::cut_octo_tree()
{
  // 达到最大层数：停止细分，强制作为叶节点
  if (layer_ >= max_layer_)
  {
    octo_state_ = 0;
    return;
  }
  // 遍历缓存点，按与节点中心的相对位置确定所属八分体
  for (size_t i = 0; i < temp_points_.size(); i++)
  {
    int xyz[3] = {0, 0, 0};
    if (temp_points_[i].point_w[0] > voxel_center_[0]) { xyz[0] = 1; }
    if (temp_points_[i].point_w[1] > voxel_center_[1]) { xyz[1] = 1; }
    if (temp_points_[i].point_w[2] > voxel_center_[2]) { xyz[2] = 1; }
    // 三个方向的大小关系组合成 0~7 的八分体编号：4*x + 2*y + z
    int leafnum = 4 * xyz[0] + 2 * xyz[1] + xyz[2];
    if (leaves_[leafnum] == nullptr)
    {
      // 子节点不存在则新建：继承最大层数/阈值，层数 +1
      leaves_[leafnum] = new VoxelOctoTree(max_layer_, layer_ + 1, layer_init_num_[layer_ + 1], max_points_num_, planer_threshold_);
      leaves_[leafnum]->layer_init_num_ = layer_init_num_;
      // 子节点中心 = 父中心 ± 四分之一边长；子节点四分之一边长减半
      leaves_[leafnum]->voxel_center_[0] = voxel_center_[0] + (2 * xyz[0] - 1) * quater_length_;
      leaves_[leafnum]->voxel_center_[1] = voxel_center_[1] + (2 * xyz[1] - 1) * quater_length_;
      leaves_[leafnum]->voxel_center_[2] = voxel_center_[2] + (2 * xyz[2] - 1) * quater_length_;
      leaves_[leafnum]->quater_length_ = quater_length_ / 2;
    }
    // 点加入子节点缓存，并累计子节点新增点数
    leaves_[leafnum]->temp_points_.push_back(temp_points_[i]);
    leaves_[leafnum]->new_points_++;
  }
  // 对每个存在的子节点做初始化：拟合平面或继续细分
  for (uint i = 0; i < 8; i++)
  {
    if (leaves_[i] != nullptr)
    {
      // 子节点点数足够时才拟合平面
      if (leaves_[i]->temp_points_.size() > leaves_[i]->points_size_threshold_)
      {
        init_plane(leaves_[i]->temp_points_, leaves_[i]->plane_ptr_);
        if (leaves_[i]->plane_ptr_->is_plane_)
        {
          // 子节点是平面：作为叶节点
          leaves_[i]->octo_state_ = 0;
          // new added
          // 点数饱和后停止更新并释放内存
          if (leaves_[i]->temp_points_.size() > leaves_[i]->max_points_num_)
          {
            leaves_[i]->update_enable_ = false;
            std::vector<pointWithVar>().swap(leaves_[i]->temp_points_);
            new_points_ = 0;
          }
        }
        else
        {
          // 子节点非平面：递归细分
          leaves_[i]->octo_state_ = 1;
          leaves_[i]->cut_octo_tree();
        }
        // 子节点初始化完成，重置新增计数
        leaves_[i]->init_octo_ = true;
        leaves_[i]->new_points_ = 0;
      }
    }
  }
}

// ---------------------------------------------------------------------------------------------
// 功能：向八叉树增量插入一个带协方差的世界系点，并按需更新平面模型。
// 输入：pv —— 待插入点（point_w 世界坐标、var 世界系协方差）
// 输出：节点缓存、平面参数、new_points_/update_enable_ 等状态被更新
// 逻辑：1) 节点尚未初始化：先累积点，超过阈值后调用 init_octo_tree()；
//       2) 节点已是平面：继续累积新点，每积累 update_size_threshold_ 个重新拟合一次，
//          点数达到 max_points_num_ 后停止更新；
//       3) 节点非平面：未到最大层数则递归下推到对应子节点；已到最大层数则按叶节点累积。
// 注意：停止更新（update_enable_=false）后该节点保留现有平面，不再吸收新点。
// ---------------------------------------------------------------------------------------------
void VoxelOctoTree::UpdateOctoTree(const pointWithVar &pv)
{
  if (!init_octo_)
  {
    // 情况 1：节点尚未初始化，先缓存点，达到阈值后初始化
    new_points_++;
    temp_points_.push_back(pv);
    if (temp_points_.size() > points_size_threshold_) { init_octo_tree(); }
  }
  else
  {
    if (plane_ptr_->is_plane_)
    {
      // 情况 2：节点已是平面，增量更新平面
      if (update_enable_)
      {
        // 允许更新时才接收新点
        new_points_++;
        temp_points_.push_back(pv);
        // 新点累积到阈值后重新拟合平面
        if (new_points_ > update_size_threshold_)
        {
          init_plane(temp_points_, plane_ptr_);
          new_points_ = 0;
        }
        // 缓存达到上限：关闭更新并释放内存
        if (temp_points_.size() >= max_points_num_)
        {
          update_enable_ = false;
          std::vector<pointWithVar>().swap(temp_points_);
          new_points_ = 0;
        }
      }
    }
    else
    {
      // 情况 3：节点不是平面，需要继续往子节点下推
      if (layer_ < max_layer_)
      {
        // 未到最大层：计算点所属八分体并递归插入子节点
        int xyz[3] = {0, 0, 0};
        if (pv.point_w[0] > voxel_center_[0]) { xyz[0] = 1; }
        if (pv.point_w[1] > voxel_center_[1]) { xyz[1] = 1; }
        if (pv.point_w[2] > voxel_center_[2]) { xyz[2] = 1; }
        int leafnum = 4 * xyz[0] + 2 * xyz[1] + xyz[2];
        // 子节点已存在则直接递归；否则新建后递归
        if (leaves_[leafnum] != nullptr) { leaves_[leafnum]->UpdateOctoTree(pv); }
        else
        {
          leaves_[leafnum] = new VoxelOctoTree(max_layer_, layer_ + 1, layer_init_num_[layer_ + 1], max_points_num_, planer_threshold_);
          leaves_[leafnum]->layer_init_num_ = layer_init_num_;
          leaves_[leafnum]->voxel_center_[0] = voxel_center_[0] + (2 * xyz[0] - 1) * quater_length_;
          leaves_[leafnum]->voxel_center_[1] = voxel_center_[1] + (2 * xyz[1] - 1) * quater_length_;
          leaves_[leafnum]->voxel_center_[2] = voxel_center_[2] + (2 * xyz[2] - 1) * quater_length_;
          leaves_[leafnum]->quater_length_ = quater_length_ / 2;
          leaves_[leafnum]->UpdateOctoTree(pv);
        }
      }
      else
      {
        // 已到最大层：作为叶节点累积点并更新平面
        if (update_enable_)
        {
          new_points_++;
          temp_points_.push_back(pv);
          if (new_points_ > update_size_threshold_)//5个点
          {
            init_plane(temp_points_, plane_ptr_);
            new_points_ = 0;
          }
          if (temp_points_.size() > max_points_num_)//50个点
          {
            update_enable_ = false;
            std::vector<pointWithVar>().swap(temp_points_);
            new_points_ = 0;
          }
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------------------------
// 功能：在八叉树中查找包含世界点 pw 的最深可用节点。
// 输入：pw —— 世界系查询点
// 输出：返回八叉树节点指针：未初始化/已是平面/达到最大层时返回当前节点，
//       否则递归进入 pw 所在的子节点；子节点为空时返回当前节点。
// 逻辑：按点的空间位置逐层选择八分体，直到叶节点或平面节点。
// 注意：返回的节点不保证一定是平面，调用方需自行检查 plane_ptr_->is_plane_。
// ---------------------------------------------------------------------------------------------
VoxelOctoTree *VoxelOctoTree::find_correspond(Eigen::Vector3d pw)
{
  // 未初始化、已是平面或已到最大层：当前节点即为可返回节点
  if (!init_octo_ || plane_ptr_->is_plane_ || (layer_ >= max_layer_)) return this;

  // 计算查询点相对节点中心的八分体编号
  int xyz[3] = {0, 0, 0};
  xyz[0] = pw[0] > voxel_center_[0] ? 1 : 0;
  xyz[1] = pw[1] > voxel_center_[1] ? 1 : 0;
  xyz[2] = pw[2] > voxel_center_[2] ? 1 : 0;
  int leafnum = 4 * xyz[0] + 2 * xyz[1] + xyz[2];

  // printf("leafnum: %d. \n", leafnum);

  // 子节点存在则继续向下查找，否则返回当前节点
  return (leaves_[leafnum] != nullptr) ? leaves_[leafnum]->find_correspond(pw) : this;
}

// ---------------------------------------------------------------------------------------------
// 功能：按八叉树路径插入一个点，并返回最终接收该点的节点。
// 输入：pv —— 待插入点
// 输出：返回接收该点的节点指针；异常路径返回 nullptr
// 逻辑：与 find_correspond 的终止条件一致；终止节点缓存该点，否则继续下推到子节点。
// 注意：新建子节点时只初始化几何信息，不立即做平面拟合；拟合由 init_octo_tree() 触发。
// ---------------------------------------------------------------------------------------------
VoxelOctoTree *VoxelOctoTree::Insert(const pointWithVar &pv)
{
  // 终止条件：未初始化 / 当前节点是平面 / 已到最大层，直接把点缓存在本节点
  if ((!init_octo_) || (init_octo_ && plane_ptr_->is_plane_) || (init_octo_ && (!plane_ptr_->is_plane_) && (layer_ >= max_layer_)))
  {
    new_points_++;
    temp_points_.push_back(pv);
    return this;
  }

  // 内部节点：继续沿八分体下推
  if (init_octo_ && (!plane_ptr_->is_plane_) && (layer_ < max_layer_))
  {
    int xyz[3] = {0, 0, 0};
    xyz[0] = pv.point_w[0] > voxel_center_[0] ? 1 : 0;
    xyz[1] = pv.point_w[1] > voxel_center_[1] ? 1 : 0;
    xyz[2] = pv.point_w[2] > voxel_center_[2] ? 1 : 0;
    int leafnum = 4 * xyz[0] + 2 * xyz[1] + xyz[2];
    // 子节点存在则递归插入；否则新建子节点后递归
    if (leaves_[leafnum] != nullptr) { return leaves_[leafnum]->Insert(pv); }
    else
    {
      leaves_[leafnum] = new VoxelOctoTree(max_layer_, layer_ + 1, layer_init_num_[layer_ + 1], max_points_num_, planer_threshold_);
      leaves_[leafnum]->layer_init_num_ = layer_init_num_;
      leaves_[leafnum]->voxel_center_[0] = voxel_center_[0] + (2 * xyz[0] - 1) * quater_length_;
      leaves_[leafnum]->voxel_center_[1] = voxel_center_[1] + (2 * xyz[1] - 1) * quater_length_;
      leaves_[leafnum]->voxel_center_[2] = voxel_center_[2] + (2 * xyz[2] - 1) * quater_length_;
      leaves_[leafnum]->quater_length_ = quater_length_ / 2;
      return leaves_[leafnum]->Insert(pv);
    }
  }
  // 理论上不会到达；保留返回值以覆盖异常分支
  return nullptr;
}

// ---------------------------------------------------------------------------------------------
// 功能：基于当前帧的点到平面残差，执行迭代扩展卡尔曼滤波（IEKF），更新 LiDAR 状态。
// 输入：state_propagat —— IMU 预测得到的先验状态（旋转/平移/协方差），作为迭代先验
// 输出：成员 state_ 被更新为本帧估计结果；geoQuat_/position_last_ 同步更新
// 逻辑：1) 预计算每个降采样点的体系测量协方差与叉乘矩阵；
//       2) 每轮迭代：用当前位姿把点变换到世界系并传播协方差；
//       3) BuildResidualListOMP() 构建点面残差；
//       4) 组装测量 Jacobian H、信息矩阵 R^-1 与残差向量；
//       5) 以信息形式求解增量并更新状态，满足收敛条件后更新协方差并退出。
// 注意：迭代过程中 state_ 不断被修正，残差每轮都会重新匹配（rematch）。
// ---------------------------------------------------------------------------------------------
void VoxelMapManager::StateEstimation(StatesGroup &state_propagat)
{
  // 清空并预留每点缓存，避免循环中反复分配内存
  cross_mat_list_.clear();
  cross_mat_list_.reserve(feats_down_size_);
  body_cov_list_.clear();
  body_cov_list_.reserve(feats_down_size_);

  // build_residual_time = 0.0;
  // ekf_time = 0.0;
  // double t0 = omp_get_wtime();

  // 预计算每个降采样点的体系测量协方差和叉乘矩阵（用于旋转 Jacobian）
  for (size_t i = 0; i < feats_down_body_->size(); i++)
  {
    V3D point_this(feats_down_body_->points[i].x, feats_down_body_->points[i].y, feats_down_body_->points[i].z);
    // z 为 0 时微调，避免构造切向基向量时除零
    if (point_this[2] == 0) { point_this[2] = 0.001; }
    // LiDAR 体系测量协方差
    M3D var;
    calcBodyCov(point_this, config_setting_.dept_err_, config_setting_.beam_err_, var);
    body_cov_list_.push_back(var);
    // 变换到 IMU/体系坐标
    point_this = extR_ * point_this + extT_;
    // 体系点的反对称矩阵 [p]_x
    M3D point_crossmat;
    point_crossmat << SKEW_SYM_MATRX(point_this);
    cross_mat_list_.push_back(point_crossmat);
  }

  // 重置本帧点的世界坐标与协方差容器
  vector<pointWithVar>().swap(pv_list_);
  pv_list_.resize(feats_down_size_);

  int rematch_num = 0;
  // EKF 迭代所需的累积矩阵：G 为增益相关项，H_T_H 为 H^T R^-1 H
  MD(DIM_STATE, DIM_STATE) G, H_T_H, I_STATE;
  G.setZero();
  H_T_H.setZero();
  I_STATE.setIdentity();

  bool flg_EKF_inited, flg_EKF_converged, EKF_stop_flg = 0;
  // 迭代 EKF：每轮用最新位姿重新匹配并线性化
  for (int iterCount = 0; iterCount < config_setting_.max_iterations_; iterCount++)
  {
    double total_residual = 0.0;
    // 用当前估计位姿把机体系点云变换到世界系
    pcl::PointCloud<pcl::PointXYZI>::Ptr world_lidar(new pcl::PointCloud<pcl::PointXYZI>);
    TransformLidar(state_.rot_end, state_.pos_end, feats_down_body_, world_lidar);
    // 取出当前状态协方差中的旋转块与平移块
    M3D rot_var = state_.cov.block<3, 3>(0, 0);
    M3D t_var = state_.cov.block<3, 3>(3, 3);
    // 更新本帧每个点的世界坐标与观测协方差
    for (size_t i = 0; i < feats_down_body_->size(); i++)
    {
      pointWithVar &pv = pv_list_[i];
      // 记录体系点与世界系点
      pv.point_b << feats_down_body_->points[i].x, feats_down_body_->points[i].y, feats_down_body_->points[i].z;
      pv.point_w << world_lidar->points[i].x, world_lidar->points[i].y, world_lidar->points[i].z;

      // 世界系协方差 = 测量协方差 + 旋转不确定度 + 平移不确定度
      M3D cov = body_cov_list_[i];
      M3D point_crossmat = cross_mat_list_[i];
      cov = state_.rot_end * cov * state_.rot_end.transpose() + (-point_crossmat) * rot_var * (-point_crossmat.transpose()) + t_var;
      pv.var = cov;
      pv.body_var = body_cov_list_[i];
    }
    // 清空上一轮的匹配结果
    ptpl_list_.clear();

    // double t1 = omp_get_wtime();

    // 并行查找每个点对应的平面，构建点到平面残差
    BuildResidualListOMP(pv_list_, ptpl_list_);

    // build_residual_time += omp_get_wtime() - t1;

    // 统计平均点到平面距离，用于日志
    for (int i = 0; i < ptpl_list_.size(); i++)
    {
      total_residual += fabs(ptpl_list_[i].dis_to_plane_);
    }
    // 有效约束数量
    effct_feat_num_ = ptpl_list_.size();
    // 打印特征数量与平均残差，便于调试
    cout << "[ LIO ] Raw feature num: " << feats_undistort_->size() << ", downsampled feature num:" << feats_down_size_
         << " effective feature num: " << effct_feat_num_ << " average residual: " << total_residual / effct_feat_num_ << endl;

    /*** Computation of Measuremnt Jacobian matrix H and measurents covarience
     * ***/
    // 测量 Jacobian（N×6：前 3 列旋转、后 3 列平移）、加权矩阵与残差向量
    MatrixXd Hsub(effct_feat_num_, 6);
    MatrixXd Hsub_T_R_inv(6, effct_feat_num_);
    VectorXd R_inv(effct_feat_num_);
    VectorXd meas_vec(effct_feat_num_);
    meas_vec.setZero();
    // 逐条残差组装 H 行、信息矩阵对角元与测量向量
    for (int i = 0; i < effct_feat_num_; i++)
    {
      auto &ptpl = ptpl_list_[i];
      // 体系坐标（外参已并入）
      V3D point_this(ptpl.point_b_);
      point_this = extR_ * point_this + extT_;
      V3D point_body(ptpl.point_b_);
      M3D point_crossmat;
      point_crossmat << SKEW_SYM_MATRX(point_this);

      /*** get the normal vector of closest surface/corner ***/

      // 用先验状态预测世界坐标
      V3D point_world = state_propagat.rot_end * point_this + state_propagat.pos_end;
      // 残差对平面参数 [n; c] 的 Jacobian，用于传播平面协方差
      Eigen::Matrix<double, 1, 6> J_nq;
      J_nq.block<1, 3>(0, 0) = point_world - ptpl_list_[i].center_;
      J_nq.block<1, 3>(0, 3) = -ptpl_list_[i].normal_;

      M3D var;
      // V3D normal_b = state_.rot_end.inverse() * ptpl_list_[i].normal_;
      // V3D point_b = ptpl_list_[i].point_b_;
      // double cos_theta = fabs(normal_b.dot(point_b) / point_b.norm());
      // ptpl_list_[i].body_cov_ = ptpl_list_[i].body_cov_ * (1.0 / cos_theta) * (1.0 / cos_theta);

      // point_w cov
      // var = state_propagat.rot_end * extR_ * ptpl_list_[i].body_cov_ * (state_propagat.rot_end * extR_).transpose() +
      //       state_propagat.cov.block<3, 3>(3, 3) + (-point_crossmat) * state_propagat.cov.block<3, 3>(0, 0) * (-point_crossmat).transpose();

      // point_w cov (another_version)
      // var = state_propagat.rot_end * extR_ * ptpl_list_[i].body_cov_ * (state_propagat.rot_end * extR_).transpose() +
      //       state_propagat.cov.block<3, 3>(3, 3) - point_crossmat * state_propagat.cov.block<3, 3>(0, 0) * point_crossmat;

      // point_body cov
      // 仅考虑测量误差时世界系点协方差
      var = state_propagat.rot_end * extR_ * ptpl_list_[i].body_cov_ * (state_propagat.rot_end * extR_).transpose();

      // 平面参数不确定性引起的残差方差
      double sigma_l = J_nq * ptpl_list_[i].plane_var_ * J_nq.transpose();

      // 残差总方差 = 平面方差 + 点协方差沿法向投影 + 小正则项；信息 = 1/方差
      R_inv(i) = 1.0 / (0.001 + sigma_l + ptpl_list_[i].normal_.transpose() * var * ptpl_list_[i].normal_);
      // R_inv(i) = 1.0 / (sigma_l + ptpl_list_[i].normal_.transpose() * var * ptpl_list_[i].normal_);

      /*** calculate the Measuremnt Jacobian matrix H ***/
      // 残差对旋转的 Jacobian：A = [p]_x * R^T * n；对平移为 n
      V3D A(point_crossmat * state_.rot_end.transpose() * ptpl_list_[i].normal_);
      Hsub.row(i) << VEC_FROM_ARRAY(A), ptpl_list_[i].normal_[0], ptpl_list_[i].normal_[1], ptpl_list_[i].normal_[2];
      // H^T * R^-1 的列，用于信息矩阵累加
      Hsub_T_R_inv.col(i) << A[0] * R_inv(i), A[1] * R_inv(i), A[2] * R_inv(i), ptpl_list_[i].normal_[0] * R_inv(i),
          ptpl_list_[i].normal_[1] * R_inv(i), ptpl_list_[i].normal_[2] * R_inv(i);
      // 残差 z = -n^T p - d
      meas_vec(i) = -ptpl_list_[i].dis_to_plane_;
    }
    EKF_stop_flg = false;
    flg_EKF_converged = false;
    /*** Iterative Kalman Filter Update ***/
    MatrixXd K(DIM_STATE, effct_feat_num_);
    // auto &&Hsub_T = Hsub.transpose();
    // 信息形式：H^T R^-1 z
    auto &&HTz = Hsub_T_R_inv * meas_vec;
    // fout_dbg<<"HTz: "<<HTz<<endl;
    H_T_H.block<6, 6>(0, 0) = Hsub_T_R_inv * Hsub;
    // EigenSolver<Matrix<double, 6, 6>> es(H_T_H.block<6,6>(0,0));
    // 信息形式增益：(H^T R^-1 H + P^-1)^-1
    MD(DIM_STATE, DIM_STATE) &&K_1 = (H_T_H.block<DIM_STATE, DIM_STATE>(0, 0) + state_.cov.block<DIM_STATE, DIM_STATE>(0, 0).inverse()).inverse();
    // G = K_1 * H^T R^-1 H
    G.block<DIM_STATE, 6>(0, 0) = K_1.block<DIM_STATE, 6>(0, 0) * H_T_H.block<6, 6>(0, 0);
    // 当前迭代值与先验状态之差
    auto vec = state_propagat - state_;
    // 迭代 EKF 增量：K_1 H^T R^-1 z + (I - G)(先验 - 当前)
    VD(DIM_STATE)
    solution = K_1.block<DIM_STATE, 6>(0, 0) * HTz + vec.block<DIM_STATE, 1>(0, 0) - G.block<DIM_STATE, 6>(0, 0) * vec.block<6, 1>(0, 0);
    int minRow, minCol;
    // 更新状态
    state_ += solution;
    auto rot_add = solution.block<3, 1>(0, 0);
    auto t_add = solution.block<3, 1>(3, 0);
    // 旋转增量 < 0.01°、平移增量 < 0.015 cm 时认为收敛
    if ((rot_add.norm() * 57.3 < 0.01) && (t_add.norm() * 100 < 0.015)) { flg_EKF_converged = true; }
    // 转欧拉角，供输出四元数使用
    V3D euler_cur = state_.rot_end.eulerAngles(2, 1, 0);

    /*** Rematch Judgement ***/

    // 触发重匹配：已收敛或已到倒数第二轮
    if (flg_EKF_converged || ((rematch_num == 0) && (iterCount == (config_setting_.max_iterations_ - 2)))) { rematch_num++; }

    /*** Convergence Judgements and Covariance Update ***/
    // 满足重匹配次数或到达最后一轮：更新协方差并结束迭代
    if (!EKF_stop_flg && (rematch_num >= 2 || (iterCount == config_setting_.max_iterations_ - 1)))
    {
      /*** Covariance Update ***/
      // _state.cov = (I_STATE - G) * _state.cov;
      // P = (I - G) P
      state_.cov.block<DIM_STATE, DIM_STATE>(0, 0) =
          (I_STATE.block<DIM_STATE, DIM_STATE>(0, 0) - G.block<DIM_STATE, DIM_STATE>(0, 0)) * state_.cov.block<DIM_STATE, DIM_STATE>(0, 0);
      // total_distance += (_state.pos_end - position_last).norm();
      // 保存位置与姿态四元数
      position_last_ = state_.pos_end;
      geoQuat_ = tf::createQuaternionMsgFromRollPitchYaw(euler_cur(0), euler_cur(1), euler_cur(2));

      // VD(DIM_STATE) K_sum  = K.rowwise().sum();
      // VD(DIM_STATE) P_diag = _state.cov.diagonal();
      // 标记 EKF 结束
      EKF_stop_flg = true;
    }
    if (EKF_stop_flg) break;
  }

  // double t2 = omp_get_wtime();
  // scan_count++;
  // ekf_time = t2 - t0 - build_residual_time;

  // ave_build_residual_time = ave_build_residual_time * (scan_count - 1) / scan_count + build_residual_time / scan_count;
  // ave_ekf_time = ave_ekf_time * (scan_count - 1) / scan_count + ekf_time / scan_count;

  // cout << "[ Mapping ] ekf_time: " << ekf_time << "s, build_residual_time: " << build_residual_time << "s" << endl;
  // cout << "[ Mapping ] ave_ekf_time: " << ave_ekf_time << "s, ave_build_residual_time: " << ave_build_residual_time << "s" << endl;
}

// ---------------------------------------------------------------------------------------------
// 功能：把 LiDAR 机体系点云变换到世界系（含 LiDAR->IMU 外参与当前位姿）。
// 输入：rot/t       —— 世界系<-体系 的旋转与平移（当前状态估计）
//       input_cloud —— 机体系输入点云
// 输出：trans_cloud —— 世界系点云（保留 intensity，丢弃法向等字段）
// 逻辑：p_world = rot * (extR_ * p_lidar + extT_) + t。
// ---------------------------------------------------------------------------------------------
void VoxelMapManager::TransformLidar(const Eigen::Matrix3d rot, const Eigen::Vector3d t, const PointCloudXYZI::Ptr &input_cloud,
                                     pcl::PointCloud<pcl::PointXYZI>::Ptr &trans_cloud)
{
  // 清空输出并预留空间
  pcl::PointCloud<pcl::PointXYZI>().swap(*trans_cloud);
  trans_cloud->reserve(input_cloud->size());
  // 逐点施加外参与位姿变换
  for (size_t i = 0; i < input_cloud->size(); i++)
  {
    pcl::PointXYZINormal p_c = input_cloud->points[i];
    Eigen::Vector3d p(p_c.x, p_c.y, p_c.z);
    p = (rot * (extR_ * p + extT_) + t);
    pcl::PointXYZI pi;
    pi.x = p(0);
    pi.y = p(1);
    pi.z = p(2);
    // 保留反射强度，供后续使用
    pi.intensity = p_c.intensity;
    trans_cloud->points.push_back(pi);
  }
}

// ---------------------------------------------------------------------------------------------
// 功能：用当前帧降采样点云构建/扩充初始体素地图。
// 输入：无（使用 feats_down_world_、feats_down_body_、state_ 与配置）
// 输出：向 voxel_map_ 插入点，并调用各根节点的 init_octo_tree()
// 逻辑：1) 为每个点计算世界系协方差；
//       2) 按 max_voxel_size_ 计算根体素索引（负数向下取整）；
//       3) 根体素不存在则新建八叉树并设置中心/四分之一边长；
//       4) 所有点插入完成后，对每个根节点做首次平面拟合与细分。
// 注意：根体素索引使用 int64_t，避免大范围地图坐标溢出。
// ---------------------------------------------------------------------------------------------
void VoxelMapManager::BuildVoxelMap()
{
  // 缓存本帧使用的配置，避免循环内重复访问结构体
  float voxel_size = config_setting_.max_voxel_size_;
  float planer_threshold = config_setting_.planner_threshold_;
  int max_layer = config_setting_.max_layer_;
  int max_points_num = config_setting_.max_points_num_;
  std::vector<int> layer_init_num = config_setting_.layer_init_num_;

  std::vector<pointWithVar> input_points;

  // 为每个降采样点计算世界系坐标与协方差
  for (size_t i = 0; i < feats_down_world_->size(); i++)
  {
    pointWithVar pv;
    pv.point_w << feats_down_world_->points[i].x, feats_down_world_->points[i].y, feats_down_world_->points[i].z;
    V3D point_this(feats_down_body_->points[i].x, feats_down_body_->points[i].y, feats_down_body_->points[i].z);
    M3D var;
    calcBodyCov(point_this, config_setting_.dept_err_, config_setting_.beam_err_, var);
    M3D point_crossmat;
    point_crossmat << SKEW_SYM_MATRX(point_this);
    // 世界系协方差 = 旋转后的测量协方差 + 旋转不确定度 + 平移不确定度
    var = (state_.rot_end * extR_) * var * (state_.rot_end * extR_).transpose() +
          (-point_crossmat) * state_.cov.block<3, 3>(0, 0) * (-point_crossmat).transpose() + state_.cov.block<3, 3>(3, 3);
    pv.var = var;
    input_points.push_back(pv);
  }

  uint plsize = input_points.size();
  // 逐点放入对应的根体素
  for (uint i = 0; i < plsize; i++)
  {
    const pointWithVar p_v = input_points[i];
    float loc_xyz[3];
    // 世界坐标除以体素边长；负数减 1 再截断，等价于向下取整
    for (int j = 0; j < 3; j++)
    {
      loc_xyz[j] = p_v.point_w[j] / voxel_size;
      if (loc_xyz[j] < 0) { loc_xyz[j] -= 1.0; }
    }
    // 根体素键：整数坐标
    VOXEL_LOCATION position((int64_t)loc_xyz[0], (int64_t)loc_xyz[1], (int64_t)loc_xyz[2]);
    auto iter = voxel_map_.find(position);
    if (iter != voxel_map_.end())
    {
      // 根体素已存在：直接追加点
      voxel_map_[position]->temp_points_.push_back(p_v);
      voxel_map_[position]->new_points_++;
    }
    else
    {
      // 根体素不存在：新建八叉树根节点
      VoxelOctoTree *octo_tree = new VoxelOctoTree(max_layer, 0, layer_init_num[0], max_points_num, planer_threshold);
      voxel_map_[position] = octo_tree;
      // 根体素中心 = (索引 + 0.5) * 边长；四分之一边长 = 边长 / 4
      voxel_map_[position]->quater_length_ = voxel_size / 4;
      voxel_map_[position]->voxel_center_[0] = (0.5 + position.x) * voxel_size;
      voxel_map_[position]->voxel_center_[1] = (0.5 + position.y) * voxel_size;
      voxel_map_[position]->voxel_center_[2] = (0.5 + position.z) * voxel_size;
      voxel_map_[position]->temp_points_.push_back(p_v);
      voxel_map_[position]->new_points_++;
      voxel_map_[position]->layer_init_num_ = layer_init_num;
    }
  }
  // 所有点插入完成后，统一初始化各根体素的八叉树
  for (auto iter = voxel_map_.begin(); iter != voxel_map_.end(); ++iter)
  {
    iter->second->init_octo_tree();
  }
}

// ---------------------------------------------------------------------------------------------
// 功能：根据点所在根体素的整数坐标生成一个确定性的调试颜色。
// 输入：input_point —— 世界系点
// 输出：V3F RGB 颜色（仅有一个通道为 255，其余为 0）
// 逻辑：体素索引之和哈希后对 3 取模，轮流使用红/绿/蓝。
// 注意：仅用于可视化调试，不代表真实颜色。
// ---------------------------------------------------------------------------------------------
V3F VoxelMapManager::RGBFromVoxel(const V3D &input_point)
{
  // 计算根体素整数索引
  int64_t loc_xyz[3];
  for (int j = 0; j < 3; j++)
  {
    loc_xyz[j] = floor(input_point[j] / config_setting_.max_voxel_size_);
  }

  VOXEL_LOCATION position((int64_t)loc_xyz[0], (int64_t)loc_xyz[1], (int64_t)loc_xyz[2]);
  // 用索引和做简单哈希，映射到红/绿/蓝三种颜色
  int64_t ind = loc_xyz[0] + loc_xyz[1] + loc_xyz[2];
  uint k((ind + 100000) % 3);
  V3F RGB((k == 0) * 255.0, (k == 1) * 255.0, (k == 2) * 255.0);
  // cout<<"RGB: "<<RGB.transpose()<<endl;
  return RGB;
}

// ---------------------------------------------------------------------------------------------
// 功能：把当前帧的新点增量更新到体素地图。
// 输入：input_points —— 待插入的点（世界坐标 + 协方差）
// 输出：已有根体素调用 UpdateOctoTree()；不存在的根体素新建后插入
// 逻辑：与 BuildVoxelMap 相同的根体素定位方式，但走八叉树的增量更新路径。
// 注意：本函数不重新初始化整棵树，只更新点所在路径上的节点。
// ---------------------------------------------------------------------------------------------
void VoxelMapManager::UpdateVoxelMap(const std::vector<pointWithVar> &input_points)
{
  // 缓存本帧使用的配置
  float voxel_size = config_setting_.max_voxel_size_;
  float planer_threshold = config_setting_.planner_threshold_;
  int max_layer = config_setting_.max_layer_;
  int max_points_num = config_setting_.max_points_num_;
  std::vector<int> layer_init_num = config_setting_.layer_init_num_;
  uint plsize = input_points.size();
  // 逐点更新到对应的根体素/八叉树
  for (uint i = 0; i < plsize; i++)
  {
    const pointWithVar p_v = input_points[i];
    float loc_xyz[3];
    // 计算根体素索引（负数向下取整）
    for (int j = 0; j < 3; j++)
    {
      loc_xyz[j] = p_v.point_w[j] / voxel_size;
      if (loc_xyz[j] < 0) { loc_xyz[j] -= 1.0; }
    }
    VOXEL_LOCATION position((int64_t)loc_xyz[0], (int64_t)loc_xyz[1], (int64_t)loc_xyz[2]);
    auto iter = voxel_map_.find(position);
    // 根体素已存在：走八叉树增量更新；否则新建根节点后再插入
    if (iter != voxel_map_.end()) { voxel_map_[position]->UpdateOctoTree(p_v); }
    else
    {
      VoxelOctoTree *octo_tree = new VoxelOctoTree(max_layer, 0, layer_init_num[0], max_points_num, planer_threshold);
      voxel_map_[position] = octo_tree;
      voxel_map_[position]->layer_init_num_ = layer_init_num;
      voxel_map_[position]->quater_length_ = voxel_size / 4;
      voxel_map_[position]->voxel_center_[0] = (0.5 + position.x) * voxel_size;
      voxel_map_[position]->voxel_center_[1] = (0.5 + position.y) * voxel_size;
      voxel_map_[position]->voxel_center_[2] = (0.5 + position.z) * voxel_size;
      voxel_map_[position]->UpdateOctoTree(p_v);
    }
  }
}

// ---------------------------------------------------------------------------------------------
// 功能：并行地为当前帧每个点查找最佳平面，构建点到平面残差列表。
// 输入：pv_list —— 当前帧点及其世界坐标/协方差（会被写入 pv.normal）
// 输出：ptpl_list —— 成功匹配的 PointToPlane 残差集合
// 逻辑：1) 为每个点预分配结果槽位和有效标志；
//       2) OpenMP 并行遍历点：找点所在根体素并调用 build_single_residual()；
//       3) 若失败，尝试点越过体素边界方向上的相邻根体素；
//       4) 串行压缩有效结果到 ptpl_list。
// 注意：并行写的是互不重叠的下标，互斥锁主要用于保护共享容器写入；
//       最终 ptpl_list 的顺序与输入点顺序不一定一致。
// ---------------------------------------------------------------------------------------------
void VoxelMapManager::BuildResidualListOMP(std::vector<pointWithVar> &pv_list, std::vector<PointToPlane> &ptpl_list)
{
  // 缓存配置参数
  int max_layer = config_setting_.max_layer_;
  double voxel_size = config_setting_.max_voxel_size_;
  double sigma_num = config_setting_.sigma_num_;
  std::mutex mylock;
  // 结果按点下标存放，最后再压缩
  ptpl_list.clear();
  std::vector<PointToPlane> all_ptpl_list(pv_list.size());
  std::vector<bool> useful_ptpl(pv_list.size());
  std::vector<size_t> index(pv_list.size());
  // 初始化下标数组和有效标志
  for (size_t i = 0; i < index.size(); ++i)
  {
    index[i] = i;
    useful_ptpl[i] = false;
  }
  // 可选的 OpenMP 并行加速
  #ifdef MP_EN
    omp_set_num_threads(MP_PROC_NUM);
    #pragma omp parallel for
  #endif
  // 并行处理每个点
  for (int i = 0; i < index.size(); i++)
  {
    pointWithVar &pv = pv_list[i];
    float loc_xyz[3];
    // 定位点所在根体素
    for (int j = 0; j < 3; j++)
    {
      loc_xyz[j] = pv.point_w[j] / voxel_size;
      if (loc_xyz[j] < 0) { loc_xyz[j] -= 1.0; }
    }
    VOXEL_LOCATION position((int64_t)loc_xyz[0], (int64_t)loc_xyz[1], (int64_t)loc_xyz[2]);
    auto iter = voxel_map_.find(position);
    if (iter != voxel_map_.end())
    {
      // 根体素存在：先在当前体素内递归查找平面
      VoxelOctoTree *current_octo = iter->second;
      PointToPlane single_ptpl;
      bool is_sucess = false;
      double prob = 0;
      // 在八叉树中查找概率最高的有效平面
      build_single_residual(pv, current_octo, 0, is_sucess, prob, single_ptpl);
      if (!is_sucess)
      {
        // 当前体素内未找到，尝试跨边界到相邻体素
        VOXEL_LOCATION near_position = position;
        // 根据点相对体素中心/四分之一边长的位置，判断它越过的是哪个方向的边界
        if (loc_xyz[0] > (current_octo->voxel_center_[0] + current_octo->quater_length_)) { near_position.x = near_position.x + 1; }
        else if (loc_xyz[0] < (current_octo->voxel_center_[0] - current_octo->quater_length_)) { near_position.x = near_position.x - 1; }
        if (loc_xyz[1] > (current_octo->voxel_center_[1] + current_octo->quater_length_)) { near_position.y = near_position.y + 1; }
        else if (loc_xyz[1] < (current_octo->voxel_center_[1] - current_octo->quater_length_)) { near_position.y = near_position.y - 1; }
        if (loc_xyz[2] > (current_octo->voxel_center_[2] + current_octo->quater_length_)) { near_position.z = near_position.z + 1; }
        else if (loc_xyz[2] < (current_octo->voxel_center_[2] - current_octo->quater_length_)) { near_position.z = near_position.z - 1; }
        auto iter_near = voxel_map_.find(near_position);
        // 在相邻根体素中再次查找
        if (iter_near != voxel_map_.end()) { build_single_residual(pv, iter_near->second, 0, is_sucess, prob, single_ptpl); }
      }
      if (is_sucess)
      {
        // 找到有效残差：加锁写入对应下标
        mylock.lock();
        useful_ptpl[i] = true;
        all_ptpl_list[i] = single_ptpl;
        mylock.unlock();
      }
      else
      {
        // 未找到：标记为无效
        mylock.lock();
        useful_ptpl[i] = false;
        mylock.unlock();
      }
    }
  }
  // 串行压缩：只保留有效残差
  for (size_t i = 0; i < useful_ptpl.size(); i++)
  {
    if (useful_ptpl[i]) { ptpl_list.push_back(all_ptpl_list[i]); }
  }
}

// ---------------------------------------------------------------------------------------------
// 这个可能是定位用到的最核心函数 点查询平面协方差
// 功能：在一棵八叉树中递归查找与点最匹配的平面，并生成点到平面残差。
// 输入：pv            —— 当前点（世界坐标、协方差）
//       current_octo  —— 当前八叉树节点
//       current_layer —— 当前节点层数
//       prob          —— 当前已找到的最高匹配概率（递归中更新）
// 输出：is_sucess     —— 是否找到有效平面
//       single_ptpl   —— 概率最高的一组点到平面残差参数
// 逻辑：1) 节点是平面：检查点到平面距离、平面有效半径与统计门限，
//          用高斯概率衡量匹配质量，保留概率最高者；
//       2) 节点非平面：递归遍历 8 个子节点；
//       3) 到达最大层仍无线索则返回。
// 注意：递归会访问所有子节点，因此最终保留的是整棵树中概率最高的平面。
// ---------------------------------------------------------------------------------------------
void VoxelMapManager::build_single_residual(pointWithVar &pv, const VoxelOctoTree *current_octo, const int current_layer, bool &is_sucess,
                                            double &prob, PointToPlane &single_ptpl)
{
  // 缓存配置
  int max_layer = config_setting_.max_layer_;
  double sigma_num = config_setting_.sigma_num_;

  // 平面有效半径的放宽倍数
  double radius_k = 3;
  Eigen::Vector3d p_w = pv.point_w;
  if (current_octo->plane_ptr_->is_plane_)
  {
    // 当前节点是平面，计算点面几何关系
    VoxelPlane &plane = *current_octo->plane_ptr_;
    Eigen::Vector3d p_world_to_center = p_w - plane.center_;
    // 点到平面的有符号距离 n^T*p + d ，等价  n^T*p + n^T*c = n^T*(p - c) = n^T* p_world_to_center,由于减法有损失
    float dis_to_plane = fabs(plane.normal_(0) * p_w(0) + plane.normal_(1) * p_w(1) + plane.normal_(2) * p_w(2) + plane.d_);
    // 点到平面中心的平方距离
    float dis_to_center = (plane.center_(0) - p_w(0)) * (plane.center_(0) - p_w(0)) + (plane.center_(1) - p_w(1)) * (plane.center_(1) - p_w(1)) +
                          (plane.center_(2) - p_w(2)) * (plane.center_(2) - p_w(2));
    // 点在平面内的投影到平面中心的距离
    float range_dis = sqrt(dis_to_center - dis_to_plane * dis_to_plane);

    // 点必须落在平面有效范围内（半径的 radius_k 倍）
    if (range_dis <= radius_k * plane.radius_)
    {
      // 残差对平面参数 [n; c] 的 Jacobian
      Eigen::Matrix<double, 1, 6> J_nq;
      J_nq.block<1, 3>(0, 0) = p_w - plane.center_;
      J_nq.block<1, 3>(0, 3) = -plane.normal_;
      // 平面参数不确定性 + 点协方差沿法向的投影
      double sigma_l = J_nq * plane.plane_var_ * J_nq.transpose();
      sigma_l += plane.normal_.transpose() * pv.var * plane.normal_;
      // 统计门限：距离小于 sigma_num 倍标准差
      if (dis_to_plane < sigma_num * sqrt(sigma_l))
      {
        is_sucess = true;
        // 高斯匹配概率，用于在多平面候选中选最优
        double this_prob = 1.0 / (sqrt(sigma_l)) * exp(-0.5 * dis_to_plane * dis_to_plane / sigma_l);
        // 保留概率更高的候选，并填充残差参数
        if (this_prob > prob)
        {
          prob = this_prob;
          pv.normal = plane.normal_;
          single_ptpl.body_cov_ = pv.body_var;
          single_ptpl.point_b_ = pv.point_b;
          single_ptpl.point_w_ = pv.point_w;
          single_ptpl.plane_var_ = plane.plane_var_;
          single_ptpl.normal_ = plane.normal_;
          single_ptpl.center_ = plane.center_;
          single_ptpl.d_ = plane.d_;
          single_ptpl.layer_ = current_layer;
          single_ptpl.dis_to_plane_ = plane.normal_(0) * p_w(0) + plane.normal_(1) * p_w(1) + plane.normal_(2) * p_w(2) + plane.d_;
        }
        // 找到平面后不再继续本分支
        return;
      }
      else
      {
        // is_sucess = false;
        // 超出统计门限：该平面不可用
        return;
      }
    }
    else
    {
      // is_sucess = false;
      // 超出平面有效范围：该平面不可用
      return;
    }
  }
  else
  {
    // 当前节点不是平面：继续在子树中搜索
    if (current_layer < max_layer)
    {
      // 未到最大层：遍历 8 个子节点
      for (size_t leafnum = 0; leafnum < 8; leafnum++)
      {
        if (current_octo->leaves_[leafnum] != nullptr)
        {

          VoxelOctoTree *leaf_octo = current_octo->leaves_[leafnum];
          // 递归搜索子节点
          build_single_residual(pv, leaf_octo, current_layer + 1, is_sucess, prob, single_ptpl);
        }
      }
      return;
    }
    else { return; }
  }
}

// ---------------------------------------------------------------------------------------------
// 这个可以检验我们的体素地图构建是否正确
// 功能：把地图中最近更新的平面发布为 RViz MarkerArray，用于可视化。
// 输入：无（使用 voxel_map_ 与配置）
// 输出：发布到 voxel_map_pub_；平面的颜色由协方差大小决定，alpha 表示是否为平面
// 逻辑：1) 递归收集需要发布的平面；
//       2) 用法向量协方差迹归一化后映射 Jet 颜色；
//       3) 每个平面生成一个圆柱 Marker 发布。
// 注意：函数内部以 500Hz 的 ros::Rate 调用一次 sleep，会阻塞调用线程约 2ms。
// ---------------------------------------------------------------------------------------------
void VoxelMapManager::pubVoxelMap()
{
  // 颜色映射参数：协方差迹上限与幂次，用于增强对比度
  double max_trace = 0.25;
  double pow_num = 0.2;
  // 发布频率控制
  ros::Rate loop(500);
  float use_alpha = 0.8;
  visualization_msgs::MarkerArray voxel_plane;
  // 预留 Marker 数组空间
  voxel_plane.markers.reserve(1000000);
  std::vector<VoxelPlane> pub_plane_list;
  // 递归收集所有已更新的平面
  for (auto iter = voxel_map_.begin(); iter != voxel_map_.end(); iter++)
  {
    GetUpdatePlane(iter->second, config_setting_.max_layer_, pub_plane_list);
  }
  // 每个平面根据不确定性着色
  for (size_t i = 0; i < pub_plane_list.size(); i++)
  {
    // 取法向量协方差 3x3 块的迹并截断到 [0, max_trace]
    V3D plane_cov = pub_plane_list[i].plane_var_.block<3, 3>(0, 0).diagonal();
    double trace = plane_cov.sum();
    if (trace >= max_trace) { trace = max_trace; }
    trace = trace * (1.0 / max_trace);
    trace = pow(trace, pow_num);
    // 归一化后映射到 Jet 颜色表
    uint8_t r, g, b;
    mapJet(trace, 0, 1, r, g, b);
    Eigen::Vector3d plane_rgb(r / 256.0, g / 256.0, b / 256.0);
    // 平面越确定越不透明；非平面完全透明
    double alpha;
    if (pub_plane_list[i].is_plane_) { alpha = use_alpha; }
    else { alpha = 0; }
    // 生成并加入圆柱 Marker
    pubSinglePlane(voxel_plane, "plane", pub_plane_list[i], alpha, plane_rgb);
  }
  // 发布并限速
  voxel_map_pub_.publish(voxel_plane);
  loop.sleep();
}

// ---------------------------------------------------------------------------------------------
// 功能：递归收集八叉树中 is_update_ 为 true 的平面。
// 输入：current_octo        —— 当前节点
//       pub_max_voxel_layer —— 允许发布的最大层数
// 输出：plane_list —— 收集到的平面副本
// 逻辑：层数超限直接返回；节点平面已更新则加入列表；非平面节点继续递归子节点。
// 注意：平面节点不再向下递归（其子节点无意义）。
// ---------------------------------------------------------------------------------------------
void VoxelMapManager::GetUpdatePlane(const VoxelOctoTree *current_octo, const int pub_max_voxel_layer, std::vector<VoxelPlane> &plane_list)
{
  // 超过发布层数上限：不收集
  if (current_octo->layer_ > pub_max_voxel_layer) { return; }
  // 最近更新过的平面加入发布列表
  if (current_octo->plane_ptr_->is_update_) { plane_list.push_back(*current_octo->plane_ptr_); }
  if (current_octo->layer_ < current_octo->max_layer_)
  {
    // 非平面节点：继续遍历子节点
    if (!current_octo->plane_ptr_->is_plane_)
    {
      for (size_t i = 0; i < 8; i++)
      {
        if (current_octo->leaves_[i] != nullptr) { GetUpdatePlane(current_octo->leaves_[i], pub_max_voxel_layer, plane_list); }
      }
    }
  }
  return;
}

// ---------------------------------------------------------------------------------------------
// 功能：把单个平面转换为 CYLINDER 类型的 ROS Marker 并加入发布数组。
// 输入：plane_pub    —— 输出 MarkerArray
//       plane_ns     —— Marker 命名空间
//       single_plane —— 平面参数
//       alpha/rgb    —— 透明度与颜色
// 输出：plane_pub 追加一个 Marker
// 逻辑：位置取平面中心，姿态由三个主轴构成，尺寸由特征值开方得到。
// 注意：圆柱轴线对应平面法向（z 轴），半径由平面内两个主方向的展布决定。
// ---------------------------------------------------------------------------------------------
void VoxelMapManager::pubSinglePlane(visualization_msgs::MarkerArray &plane_pub, const std::string plane_ns, const VoxelPlane &single_plane,
                                     const float alpha, const Eigen::Vector3d rgb)
{
  // 初始化 Marker 的基本字段（坐标系、命名空间、ID、类型）
  visualization_msgs::Marker plane;
  plane.header.frame_id = "camera_init";
  plane.header.stamp = ros::Time();
  plane.ns = plane_ns;
  plane.id = single_plane.id_;
  plane.type = visualization_msgs::Marker::CYLINDER;
  plane.action = visualization_msgs::Marker::ADD;
  // 位置取平面中心
  plane.pose.position.x = single_plane.center_[0];
  plane.pose.position.y = single_plane.center_[1];
  plane.pose.position.z = single_plane.center_[2];
  // 姿态由平面三个主轴构造
  geometry_msgs::Quaternion q;
  CalcVectQuation(single_plane.x_normal_, single_plane.y_normal_, single_plane.normal_, q);
  plane.pose.orientation = q;
  // 尺寸由特征值开方：平面内两个方向取直径，法向取厚度
  plane.scale.x = 3 * sqrt(single_plane.max_eigen_value_);
  plane.scale.y = 3 * sqrt(single_plane.mid_eigen_value_);
  plane.scale.z = 2 * sqrt(single_plane.min_eigen_value_);
  // 颜色与透明度
  plane.color.a = alpha;
  plane.color.r = rgb(0);
  plane.color.g = rgb(1);
  plane.color.b = rgb(2);
  plane.lifetime = ros::Duration();
  plane_pub.markers.push_back(plane);
}

// ---------------------------------------------------------------------------------------------
// 功能：由三个正交轴向量构造旋转矩阵并转换为四元数。
// 输入：x_vec/y_vec/z_vec —— 平面局部坐标轴（世界系）
// 输出：q —— 对应的 ROS 四元数
// 逻辑：把三个轴作为矩阵行向量，转置后得到"列向量为轴"的旋转矩阵，再转四元数。
// ---------------------------------------------------------------------------------------------
void VoxelMapManager::CalcVectQuation(const Eigen::Vector3d &x_vec, const Eigen::Vector3d &y_vec, const Eigen::Vector3d &z_vec,
                                      geometry_msgs::Quaternion &q)
{
  // 三个轴按行排列，再转置成旋转矩阵（列 = 局部轴）
  Eigen::Matrix3d rot;
  rot << x_vec(0), x_vec(1), x_vec(2), y_vec(0), y_vec(1), y_vec(2), z_vec(0), z_vec(1), z_vec(2);
  Eigen::Matrix3d rotation = rot.transpose();
  // 旋转矩阵转四元数
  Eigen::Quaterniond eq(rotation);
  q.w = eq.w();
  q.x = eq.x();
  q.y = eq.y();
  q.z = eq.z();
}

// ---------------------------------------------------------------------------------------------
// 功能：把标量 v 映射为 Jet 颜色表的 RGB（0~255）。
// 输入：v         —— 待映射值
//       vmin/vmax —— 有效区间，超出区间会被截断
// 输出：r/g/b     —— 颜色分量
// 逻辑：分段线性插值，颜色依次为蓝 -> 青 -> 绿 -> 黄 -> 红。
// 注意：分段断点 0.1242/0.3747/0.6253/0.8758 为 Jet 色标的经验节点。
// ---------------------------------------------------------------------------------------------
void VoxelMapManager::mapJet(double v, double vmin, double vmax, uint8_t &r, uint8_t &g, uint8_t &b)
{
  r = 255;
  g = 255;
  b = 255;

  // 将输入截断到 [vmin, vmax]
  if (v < vmin) { v = vmin; }

  if (v > vmax) { v = vmax; }

  double dr, dg, db;

  // 蓝 -> 青
  if (v < 0.1242)
  {
    db = 0.504 + ((1. - 0.504) / 0.1242) * v;
    dg = dr = 0.;
  }
  // 青 -> 绿
  else if (v < 0.3747)
  {
    db = 1.;
    dr = 0.;
    dg = (v - 0.1242) * (1. / (0.3747 - 0.1242));
  }
  // 绿 -> 黄
  else if (v < 0.6253)
  {
    db = (0.6253 - v) * (1. / (0.6253 - 0.3747));
    dg = 1.;
    dr = (v - 0.3747) * (1. / (0.6253 - 0.3747));
  }
  // 黄 -> 红
  else if (v < 0.8758)
  {
    db = 0.;
    dr = 1.;
    dg = (0.8758 - v) * (1. / (0.8758 - 0.6253));
  }
  // 红 -> 暗红
  else
  {
    db = 0.;
    dg = 0.;
    dr = 1. - (v - 0.8758) * ((1. - 0.504) / (1. - 0.8758));
  }

  // 归一化颜色转 0~255
  r = (uint8_t)(255 * dr);
  g = (uint8_t)(255 * dg);
  b = (uint8_t)(255 * db);
}

// ---------------------------------------------------------------------------------------------
// 功能：局部地图滑动：当载体移动超过阈值时，删除远离当前位置的根体素。
// 输入：无（使用 position_last_、last_slide_position 与配置）
// 输出：voxel_map_ 中超出以当前位置为中心、半边长 half_map_size 的根体素被删除
// 逻辑：1) 位移小于 sliding_thresh 时直接返回，避免频繁清理；
//       2) 记录本次滑动位置，计算当前所在根体素索引；
//       3) 以 half_map_size 为半径调用 clearMemOutOfMap()。
// 注意：该清理以"当前位置的根体素索引"为中心，而不是以世界原点为中心。
// ---------------------------------------------------------------------------------------------
void VoxelMapManager::mapSliding()
{
  // 位移不足阈值：不触发滑动，打印调试信息后返回
  if((position_last_ - last_slide_position).norm() < config_setting_.sliding_thresh)
  {
    std::cout<<RED<<"[DEBUG]: Last sliding length "<<(position_last_ - last_slide_position).norm()<<RESET<<"\n";
    return;
  }

  //get global id now
  // 更新滑动参考位置并开始计时
  last_slide_position = position_last_;
  double t_sliding_start = omp_get_wtime();
  float loc_xyz[3];
  // 计算当前位置所在根体素索引（负数向下取整）
  for (int j = 0; j < 3; j++)
  {
    loc_xyz[j] = position_last_[j] / config_setting_.max_voxel_size_;
    if (loc_xyz[j] < 0) { loc_xyz[j] -= 1.0; }
  }
  // VOXEL_LOCATION position((int64_t)loc_xyz[0], (int64_t)loc_xyz[1], (int64_t)loc_xyz[2]);//discrete global
  // 删除 [中心 ± half_map_size] 范围之外的根体素
  clearMemOutOfMap((int64_t)loc_xyz[0] + config_setting_.half_map_size, (int64_t)loc_xyz[0] - config_setting_.half_map_size,
                    (int64_t)loc_xyz[1] + config_setting_.half_map_size, (int64_t)loc_xyz[1] - config_setting_.half_map_size,
                    (int64_t)loc_xyz[2] + config_setting_.half_map_size, (int64_t)loc_xyz[2] - config_setting_.half_map_size);
  double t_sliding_end = omp_get_wtime();
  // 打印滑动耗时
  std::cout<<RED<<"[DEBUG]: Map sliding using "<<t_sliding_end - t_sliding_start<<" secs"<<RESET<<"\n";
  return;
}

// ---------------------------------------------------------------------------------------------
// 功能：删除三维索引范围之外的根体素及其整棵八叉树，释放内存。
// 输入：x_max/x_min/y_max/y_min/z_max/z_min —— 各轴保留范围的上下界（体素索引）
// 输出：voxel_map_ 中范围外的条目被 delete 并 erase
// 逻辑：遍历哈希表，任一轴越界即删除对应八叉树根节点，然后擦除条目。
// 注意：erase(it) 返回下一个有效迭代器；删除的是整棵八叉树，包含所有子节点。
// ---------------------------------------------------------------------------------------------
void VoxelMapManager::clearMemOutOfMap(const int& x_max,const int& x_min,const int& y_max,const int& y_min,const int& z_max,const int& z_min )
{
  int delete_voxel_cout = 0;
  // double delete_time = 0;
  // double last_delete_time = 0;
  // 遍历所有根体素，越界条目需要删除
  for (auto it = voxel_map_.begin(); it != voxel_map_.end(); )
  {
    const VOXEL_LOCATION& loc = it->first;
    // 任一轴超出保留范围即删除
    bool should_remove = loc.x > x_max || loc.x < x_min || loc.y > y_max || loc.y < y_min || loc.z > z_max || loc.z < z_min;
    if (should_remove){
      // last_delete_time = omp_get_wtime();
      // 释放整棵八叉树并擦除哈希表条目
      delete it->second;
      it = voxel_map_.erase(it);
      // delete_time += omp_get_wtime() - last_delete_time;
      delete_voxel_cout++;
    } else {
      ++it;
    }
  }
  // 打印删除的根体素数
  std::cout<<RED<<"[DEBUG]: Delete "<<delete_voxel_cout<<" root voxels"<<RESET<<"\n";
  // std::cout<<RED<<"[DEBUG]: Delete "<<delete_voxel_cout<<" voxels using "<<delete_time<<" s"<<RESET<<"\n";
}