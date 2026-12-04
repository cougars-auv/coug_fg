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

#include "beam_dio/sbg_imu_mag.hpp"

#include <memory>
#include <rclcpp/duration.hpp>
#include <rclcpp/logging.hpp>
#include <rclcpp/node.hpp>
#include <rclcpp/node_options.hpp>
#include <rclcpp_components/register_node_macro.hpp>

#include "beam_dio/sbg_imu_mag_parameters.hpp"
#include "sensor_msgs/msg/magnetic_field.hpp"

namespace beam_dio {

SbgImuMagNode::SbgImuMagNode(const rclcpp::NodeOptions& options)
    : Node("sbg_imu_mag_node", options) {
  param_listener_ =
      std::make_shared<sbg_imu_mag_node::ParamListener>(get_node_parameters_interface());
  params_ = param_listener_->get_params();

  mag_sub_ = create_subscription<sensor_msgs::msg::MagneticField>(
      params_.input_topic, rclcpp::SensorDataQoS(),
      [this](const sensor_msgs::msg::MagneticField::ConstSharedPtr& msg) { magCallback(msg); });

  mag_pub_ = create_publisher<sensor_msgs::msg::MagneticField>(params_.output_topic,
                                                               rclcpp::SystemDefaultsQoS());

  RCLCPP_INFO(get_logger(), "Initialization complete.");
}

void SbgImuMagNode::magCallback(const sensor_msgs::msg::MagneticField::ConstSharedPtr& msg) {
  sensor_msgs::msg::MagneticField mag_msg = convertToTesla(msg);
  mag_msg.header.stamp =
      rclcpp::Time(msg->header.stamp) - rclcpp::Duration::from_seconds(params_.stamp_offset_sec);
  mag_pub_->publish(mag_msg);
}

auto SbgImuMagNode::convertToTesla(const sensor_msgs::msg::MagneticField::ConstSharedPtr& msg) const
    -> sensor_msgs::msg::MagneticField {
  sensor_msgs::msg::MagneticField mag_msg = *msg;
  if (params_.use_parameter_frame) {
    mag_msg.header.frame_id = params_.parameter_frame;
  }

  const double scale = params_.au_to_tesla;

  mag_msg.magnetic_field.x = msg->magnetic_field.x * scale;
  mag_msg.magnetic_field.y = msg->magnetic_field.y * scale;
  mag_msg.magnetic_field.z = msg->magnetic_field.z * scale;

  if (mag_msg.magnetic_field_covariance[0] >= 0.0) {
    for (auto& element : mag_msg.magnetic_field_covariance) {
      element *= scale * scale;
    }
  }

  return mag_msg;
}

}  // namespace beam_dio

RCLCPP_COMPONENTS_REGISTER_NODE(beam_dio::SbgImuMagNode)
