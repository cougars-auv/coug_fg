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

#include <GeographicLib/LocalCartesian.hpp>
#include <diagnostic_updater/diagnostic_status_wrapper.hpp>
#include <diagnostic_updater/diagnostic_updater.hpp>
#include <geometry_msgs/msg/quaternion.hpp>
#include <memory>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/node.hpp>
#include <rclcpp/node_options.hpp>
#include <rclcpp/publisher.hpp>
#include <rclcpp/subscription.hpp>
#include <rclcpp/timer.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/nav_sat_fix.hpp>
#include <string>
#include <tf2_ros/buffer.hpp>
#include <tf2_ros/transform_listener.hpp>

#include "beam_dio/navsat_odom_parameters.hpp"

namespace beam_dio {

class NavsatOdomNode : public rclcpp::Node {
 public:
  explicit NavsatOdomNode(const rclcpp::NodeOptions& options);

 private:
  // --- Callbacks ---
  void originCallback(const sensor_msgs::msg::NavSatFix::ConstSharedPtr& msg);

  void navsatCallback(const sensor_msgs::msg::NavSatFix::ConstSharedPtr& msg);

  void ahrsCallback(const sensor_msgs::msg::Imu::ConstSharedPtr& msg);

  // --- Helpers ---
  void setOrigin(const sensor_msgs::msg::NavSatFix& msg);

  auto resolveOrientation(const std::string& gps_frame) const -> geometry_msgs::msg::Quaternion;

  auto convertToOdom(const sensor_msgs::msg::NavSatFix::ConstSharedPtr& msg,
                     const std::string& gps_frame,
                     const geometry_msgs::msg::Quaternion& map_R_gps) const
      -> nav_msgs::msg::Odometry;

  // --- Diagnostics ---
  void checkOriginStatus(diagnostic_updater::DiagnosticStatusWrapper& stat) const;

  // --- ROS Interfaces ---
  rclcpp::Subscription<sensor_msgs::msg::NavSatFix>::SharedPtr navsat_sub_;
  rclcpp::Subscription<sensor_msgs::msg::NavSatFix>::SharedPtr origin_sub_;
  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr ahrs_sub_;
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odom_pub_;
  rclcpp::Publisher<sensor_msgs::msg::NavSatFix>::SharedPtr origin_pub_;
  rclcpp::TimerBase::SharedPtr origin_timer_;
  diagnostic_updater::Updater diagnostic_updater_;

  std::unique_ptr<tf2_ros::Buffer> tf_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> tf_listener_;

  // --- Parameters ---
  std::shared_ptr<navsat_odom_node::ParamListener> param_listener_;
  navsat_odom_node::Params params_;

  // --- State ---
  GeographicLib::LocalCartesian local_cartesian_;
  sensor_msgs::msg::NavSatFix origin_navsat_;
  bool origin_set_{false};
  sensor_msgs::msg::Imu::ConstSharedPtr last_ahrs_;
};

}  // namespace beam_dio
