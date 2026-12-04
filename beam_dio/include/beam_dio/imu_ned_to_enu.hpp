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

#include <memory>
#include <rclcpp/node.hpp>
#include <rclcpp/node_options.hpp>
#include <rclcpp/publisher.hpp>
#include <rclcpp/subscription.hpp>
#include <sensor_msgs/msg/imu.hpp>

#include "beam_dio/imu_ned_to_enu_parameters.hpp"

namespace beam_dio {

class ImuNedToEnuNode : public rclcpp::Node {
 public:
  explicit ImuNedToEnuNode(const rclcpp::NodeOptions& options);

 private:
  // --- Callbacks ---
  void imuCallback(const sensor_msgs::msg::Imu::ConstSharedPtr& msg);

  // --- Helpers ---
  static auto convertToEnu(const sensor_msgs::msg::Imu::ConstSharedPtr& msg)
      -> sensor_msgs::msg::Imu;

  // --- ROS Interfaces ---
  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;
  rclcpp::Publisher<sensor_msgs::msg::Imu>::SharedPtr imu_pub_;

  // --- Parameters ---
  std::shared_ptr<imu_ned_to_enu_node::ParamListener> param_listener_;
  imu_ned_to_enu_node::Params params_;
};

}  // namespace beam_dio
