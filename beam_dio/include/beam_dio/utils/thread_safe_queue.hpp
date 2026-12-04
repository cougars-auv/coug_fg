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

#include <chrono>
#include <cstddef>
#include <deque>
#include <mutex>
#include <optional>
#include <utility>

namespace beam_dio::utils {

template <typename T>
class ThreadSafeQueue {
 public:
  void push(const T& value, std::optional<double> arrival_time = std::nullopt) {
    const std::scoped_lock lock(mutex_);
    queue_.push_back(value);
    last_msg_time_ = value->timestamp;
    last_arrival_time_ = std::chrono::steady_clock::now();
    if (arrival_time.has_value()) {
      last_ros_arrival_time_ = arrival_time;
    }
  }

  auto drain() -> std::deque<T> {
    const std::scoped_lock lock(mutex_);
    return std::exchange(queue_, {});
  }

  auto empty() const -> bool {
    const std::scoped_lock lock(mutex_);
    return queue_.empty();
  }

  auto size() const -> size_t {
    const std::scoped_lock lock(mutex_);
    return queue_.size();
  }

  auto getLastTime() const -> std::optional<double> {
    const std::scoped_lock lock(mutex_);
    return last_msg_time_;
  }

  auto getLastRosArrivalTime() const -> std::optional<double> {
    const std::scoped_lock lock(mutex_);
    return last_ros_arrival_time_;
  }

  auto secondsSinceLastArrival() const -> std::optional<double> {
    const std::scoped_lock lock(mutex_);
    if (!last_arrival_time_.has_value()) {
      return std::nullopt;
    }
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - *last_arrival_time_)
        .count();
  }

  void restore(const std::deque<T>& items) {
    const std::scoped_lock lock(mutex_);
    queue_.insert(queue_.begin(), items.begin(), items.end());
  }

 private:
  mutable std::mutex mutex_;
  std::deque<T> queue_;
  std::optional<double> last_msg_time_;
  std::optional<double> last_ros_arrival_time_;
  std::optional<std::chrono::steady_clock::time_point> last_arrival_time_;
};

}  // namespace beam_dio::utils
