// Copyright 2026 BYU FROST Lab
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include <gtsam/base/Matrix.h>
#include <gtsam/base/Vector.h>
#include <gtsam/geometry/Point3.h>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/navigation/ImuBias.h>
#include <gtsam/nonlinear/Values.h>
#include <rcl/time.h>

#include <array>
#include <atomic>
#include <condition_variable>
#include <coug_interfaces/msg/agent_status.hpp>
#include <coug_interfaces/msg/dvl_beam_list.hpp>
#include <coug_interfaces/msg/graph_metrics.hpp>
#include <coug_interfaces/msg/imu_bias.hpp>
#include <cstddef>
#include <diagnostic_updater/diagnostic_status_wrapper.hpp>
#include <diagnostic_updater/diagnostic_updater.hpp>
#include <geometry_msgs/msg/twist_with_covariance_stamped.hpp>
#include <geometry_msgs/msg/wrench_stamped.hpp>
#include <memory>
#include <mutex>
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <optional>
#include <rclcpp/callback_group.hpp>
#include <rclcpp/node.hpp>
#include <rclcpp/node_options.hpp>
#include <rclcpp/publisher.hpp>
#include <rclcpp/service.hpp>
#include <rclcpp/subscription.hpp>
#include <rclcpp/time.hpp>
#include <rclcpp/timer.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/magnetic_field.hpp>
#include <shared_mutex>
#include <std_srvs/srv/trigger.hpp>
#include <string>
#include <tf2_ros/buffer.hpp>
#include <tf2_ros/transform_broadcaster.hpp>
#include <tf2_ros/transform_listener.hpp>
#include <thread>
#include <vector>

#include "beam_dio/factor_graph_core.hpp"
#include "beam_dio/factor_graph_parameters.hpp"
#include "beam_dio/utils/data_types.hpp"
#include "beam_dio/utils/param_enums.hpp"
#include "beam_dio/utils/thread_safe_queue.hpp"
#include "geometry_msgs/msg/transform_stamped.hpp"

namespace beam_dio {

class FactorGraphNode : public rclcpp::Node {
 public:
  explicit FactorGraphNode(const rclcpp::NodeOptions& options);

  ~FactorGraphNode() override;

  FactorGraphNode(const FactorGraphNode&) = delete;
  auto operator=(const FactorGraphNode&) -> FactorGraphNode& = delete;
  FactorGraphNode(FactorGraphNode&&) = delete;
  auto operator=(FactorGraphNode&&) -> FactorGraphNode& = delete;

 private:
  // --- Callbacks ---
  void imuCallback(const sensor_msgs::msg::Imu::ConstSharedPtr& msg);

  void gpsCallback(const nav_msgs::msg::Odometry::ConstSharedPtr& msg);

  void depthCallback(const nav_msgs::msg::Odometry::ConstSharedPtr& msg);

  void magCallback(const sensor_msgs::msg::MagneticField::ConstSharedPtr& msg);

  void ahrsCallback(const sensor_msgs::msg::Imu::ConstSharedPtr& msg);

  void dvlCallback(const geometry_msgs::msg::TwistWithCovarianceStamped::ConstSharedPtr& msg);

  void beamsCallback(const coug_interfaces::msg::DvlBeamList::ConstSharedPtr& msg);

  void wrenchCallback(const geometry_msgs::msg::WrenchStamped::ConstSharedPtr& msg);

  void multiAgentCallback(const coug_interfaces::msg::AgentStatus::ConstSharedPtr& msg,
                          size_t agent_queue_idx);

  void frontendThreadLoop();

  void backendThreadLoop();

  // --- Main Logic ---
  void initializeGraph();

  void updateGraph();

  void optimizeGraph();

  void resetGraph(const std_srvs::srv::Trigger::Request::SharedPtr& request,
                  const std::shared_ptr<std_srvs::srv::Trigger::Response>& response);

  // --- Helpers ---
  void notifyFrontend();

  void notifyBackend();

  auto checkAndUpdateRateLimit(rclcpp::Time& last_time, double max_rate_hz) -> bool;

  auto loadOrLookupTf(geometry_msgs::msg::TransformStamped& tf_out, const std::string& child_frame,
                      bool use_parameter_tf, const std::vector<double>& position,
                      const std::vector<double>& orientation) const -> bool;

  auto buildCurrentTfBundle() const -> utils::TfBundle;

  auto drainAllQueues() -> utils::QueueBundle;

  void restoreAllQueues(const utils::QueueBundle& queues);

  // --- Publishing ---
  void publishGlobalOdom(const gtsam::Pose3& curr_pose, const gtsam::Matrix& target_pose_cov,
                         const rclcpp::Time& timestamp);

  void publishNeighborGlobalOdom(size_t agent_queue_idx, const gtsam::Pose3& curr_pose,
                                 const gtsam::Matrix& base_pose_cov, const rclcpp::Time& timestamp);

  void broadcastGlobalTf(const gtsam::Pose3& curr_pose, const rclcpp::Time& timestamp);

  void broadcastNeighborGlobalTf(size_t agent_queue_idx, const gtsam::Pose3& curr_pose,
                                 const rclcpp::Time& timestamp);

  void publishSmoothedPath(const gtsam::Values& values, const rclcpp::Time& timestamp);

  void publishVelocity(const gtsam::Vector3& curr_vel, const gtsam::Matrix& vel_cov,
                       const rclcpp::Time& timestamp);

  void publishImuBias(const gtsam::imuBias::ConstantBias& curr_imu_bias,
                      const gtsam::Matrix& imu_bias_cov, const rclcpp::Time& timestamp);

  void publishMagBias(const gtsam::Point3& curr_mag_bias, const gtsam::Matrix& mag_bias_cov,
                      const rclcpp::Time& timestamp);

  void publishGraphMetrics(const rclcpp::Time& timestamp);

  // --- Diagnostics ---
  void checkSensorStatus(diagnostic_updater::DiagnosticStatusWrapper& stat);

  void checkGraphStatus(diagnostic_updater::DiagnosticStatusWrapper& stat);

  // --- ROS Interfaces ---
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr global_odom_pub_;
  rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr smoothed_path_pub_;
  rclcpp::Publisher<geometry_msgs::msg::TwistWithCovarianceStamped>::SharedPtr vel_pub_;
  rclcpp::Publisher<coug_interfaces::msg::ImuBias>::SharedPtr imu_bias_pub_;
  rclcpp::Publisher<sensor_msgs::msg::MagneticField>::SharedPtr mag_bias_pub_;
  rclcpp::Publisher<coug_interfaces::msg::GraphMetrics>::SharedPtr graph_metrics_pub_;
  std::vector<rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr> multiagent_pubs_;

  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr gps_sub_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr depth_sub_;
  rclcpp::Subscription<sensor_msgs::msg::MagneticField>::SharedPtr mag_sub_;
  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr ahrs_sub_;
  rclcpp::Subscription<geometry_msgs::msg::TwistWithCovarianceStamped>::SharedPtr dvl_sub_;
  rclcpp::Subscription<coug_interfaces::msg::DvlBeamList>::SharedPtr beams_sub_;
  rclcpp::Subscription<geometry_msgs::msg::WrenchStamped>::SharedPtr wrench_sub_;
  std::vector<rclcpp::Subscription<coug_interfaces::msg::AgentStatus>::SharedPtr> multiagent_subs_;
  rclcpp::TimerBase::SharedPtr keyframe_timer_;

  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr reset_srv_;

  std::unique_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_;
  std::unique_ptr<tf2_ros::Buffer> tf_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> tf_listener_;
  diagnostic_updater::Updater diagnostic_updater_;

  // --- Parameters ---
  std::shared_ptr<factor_graph_node::ParamListener> param_listener_;
  factor_graph_node::Params params_;
  utils::KeyframeSource keyframe_source_{utils::KeyframeSource::kNone};
  utils::KeyframeSource backup_keyframe_source_{utils::KeyframeSource::kNone};

  // --- Core ---
  std::unique_ptr<FactorGraphCore> core_;

  // --- Node State ---
  std::atomic<bool> is_initialized_{false};
  std::atomic<bool> has_crashed_{false};
  rclcpp::Time last_update_time_{0, 0, RCL_ROS_TIME};
  rclcpp::Time last_opt_time_{0, 0, RCL_ROS_TIME};
  std::optional<double> last_target_time_;

  // --- Diagnostics State ---
  std::atomic<double> last_total_duration_{0.0};
  std::atomic<double> last_smoother_duration_{0.0};
  std::atomic<double> last_cov_duration_{0.0};
  std::atomic<bool> processing_overflow_{false};
  std::atomic<size_t> new_factors_{0};
  std::atomic<size_t> total_factors_{0};
  std::atomic<size_t> total_variables_{0};

  // --- Message Queues ---
  utils::ThreadSafeQueue<std::shared_ptr<utils::ImuData>> imu_queue_;
  utils::ThreadSafeQueue<std::shared_ptr<utils::OdometryData>> gps_queue_;
  utils::ThreadSafeQueue<std::shared_ptr<utils::OdometryData>> depth_queue_;
  utils::ThreadSafeQueue<std::shared_ptr<utils::MagneticFieldData>> mag_queue_;
  utils::ThreadSafeQueue<std::shared_ptr<utils::AhrsData>> ahrs_queue_;
  utils::ThreadSafeQueue<std::shared_ptr<utils::TwistData>> dvl_queue_;
  utils::ThreadSafeQueue<std::shared_ptr<utils::DvlBeamListData>> beams_queue_;
  utils::ThreadSafeQueue<std::shared_ptr<utils::WrenchData>> wrench_queue_;
  std::vector<std::unique_ptr<utils::ThreadSafeQueue<std::shared_ptr<utils::AgentStatusData>>>>
      multiagent_queues_;

  // --- Multithreading ---
  std::thread frontend_thread_;
  std::thread backend_thread_;
  std::condition_variable frontend_cv_;
  std::condition_variable backend_cv_;
  std::mutex frontend_trigger_mutex_;
  std::mutex backend_trigger_mutex_;
  std::shared_mutex reset_mutex_;
  bool frontend_trigger_{false};
  bool backend_trigger_{false};
  std::atomic<bool> is_running_{true};

  rclcpp::CallbackGroup::SharedPtr sensor_cb_group_;
  rclcpp::CallbackGroup::SharedPtr reset_cb_group_;

  // --- Transformations ---
  mutable std::mutex tf_mutex_;
  geometry_msgs::msg::TransformStamped target_T_base_tf_;
  geometry_msgs::msg::TransformStamped target_T_dvl_tf_;
  std::array<geometry_msgs::msg::TransformStamped, utils::kNumDvlBeams> target_T_beam_tfs_;
  geometry_msgs::msg::TransformStamped target_T_imu_tf_;
  geometry_msgs::msg::TransformStamped target_T_gps_tf_;
  geometry_msgs::msg::TransformStamped target_T_depth_tf_;
  geometry_msgs::msg::TransformStamped target_T_mag_tf_;
  geometry_msgs::msg::TransformStamped target_T_ahrs_tf_;
  geometry_msgs::msg::TransformStamped target_T_wrench_tf_;
  geometry_msgs::msg::TransformStamped target_T_modem_tf_;
};

}  // namespace beam_dio
