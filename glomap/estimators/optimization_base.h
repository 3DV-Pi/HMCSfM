
#pragma once

#include <thread>

#include <Eigen/Core>
#include <ceres/ceres.h>

namespace glomap {

struct OptimizationBaseOptions {
  // The threshold for the loss function
  double thres_loss_function = 1e-1;

  // The options for the solver
  ceres::Solver::Options solver_options;

  OptimizationBaseOptions() {
    solver_options.num_threads = std::thread::hardware_concurrency();
    solver_options.max_num_iterations = 100;
    solver_options.minimizer_progress_to_stdout = false;
    solver_options.function_tolerance = 1e-5;
  }
};

}  // namespace glomap

#include "glomap/scene/types_sfm.h"

namespace MGSfM {
using namespace glomap;
class PoseTerminationChecker : public ceres::IterationCallback {
 public:
  PoseTerminationChecker(const ViewGraph& view_graph,
                         const std::unordered_map<image_t, Image>& images,
                         std::unordered_map<frame_t, Frame>& frames,
                         std::unordered_map<rig_t, Rig>& rigs)
      : image_pairs_(view_graph.image_pairs),
        images_(images),
        frames_(frames),
        rigs_(rigs) {}

  void UpdatePoses() {
    for (const auto& [frame_id, frame] : frames_) {
      if (!frame.is_registered) continue;
      frame_positions_[frame_id] = frame.rig_from_world.translation;
      frame_rotations_[frame_id] = frame.rig_from_world.rotation;
    }
    for (const auto& [rig_id, rig] : rigs_) {
      for (const auto& [camera_id, cam_from_rig] : rig.cam_from_rigs) {
        if (camera_id == rig.ref_camera_id) continue;
        camera_positions_[camera_id] = cam_from_rig.translation;
        camera_rotations_[camera_id] = cam_from_rig.rotation;
      }
    }
  }
  bool CheckPureRotation(const frame_t frame_id1, const frame_t frame_id2) {
    const auto& images_ids1 = frames_.at(frame_id1).image_ids;
    const auto& images_ids2 = frames_.at(frame_id2).image_ids;
    bool is_matched = false;
    for (const auto& image_id1 : images_ids1) {
      for (const auto& image_id2 : images_ids2) {
        if (images_.at(image_id1).camera_id != images_.at(image_id2).camera_id)
          continue;
        const image_pair_t pair_id =
            ImagePair::ImagePairToPairId(image_id1, image_id2);
        auto it = image_pairs_.find(pair_id);
        if (it == image_pairs_.end()) continue;
        is_matched = true;
        if (it->second.is_valid) return false;
      }
    }
    return is_matched;
  }
  ceres::CallbackReturnType operator()(
      const ceres::IterationSummary& summary) override {
    static int num_inner_iterations = 0;
    if (summary.iteration == 0) {
      UpdatePoses();
      num_inner_iterations = 0;
      return ceres::CallbackReturnType::SOLVER_CONTINUE;
    }
    if (!(summary.step_is_valid && summary.step_is_successful))
      return ceres::CallbackReturnType::SOLVER_CONTINUE;

    auto ComputeScore = [](const Eigen::Vector3d& vec1,
                           const Eigen::Vector3d& vec2) {
      const double norm1 = vec1.norm(), norm2 = vec2.norm();
      const double multiply_norm = norm1 * norm2 + 1e-6;
      // return std::make_pair((norm1 - norm2) * (norm1 - norm2) /
      // multiply_norm,
      //                       1 - vec1.dot(vec2) / multiply_norm);
      return std::make_pair(
          (norm1 - norm2) * (norm1 - norm2) / multiply_norm,
          (norm1 * vec2 - norm2 * vec1).norm() / multiply_norm);
    };

    int outlier_num = 0;

    for (const auto& [rig_id, rig] : rigs_) {
      for (const auto& [camera_id, cam_from_rig] : rig.cam_from_rigs) {
        if (camera_id == rig.ref_camera_id) continue;
        auto score = ComputeScore(camera_positions_.at(camera_id),
                                  cam_from_rig.translation);
        Eigen::AngleAxisd rel_angleAxis(
            camera_rotations_.at(camera_id).conjugate() *
            cam_from_rig.rotation);
        if (!(score.first < SCALE_THRESHOLD && score.second < ANGLE_THRESHOLD &&
              rel_angleAxis.angle() < ROTA_THRESHOLD))
          outlier_num++;
      }
    }
    for (auto it1 = frame_positions_.begin(); it1 != frame_positions_.end();
         ++it1) {
      for (auto it2 = std::next(it1); it2 != frame_positions_.end(); ++it2) {
        auto score =
            ComputeScore(it1->second - it2->second,
                         frames_.at(it1->first).rig_from_world.translation -
                             frames_.at(it2->first).rig_from_world.translation);
        if ((score.first < SCALE_THRESHOLD && score.second < ANGLE_THRESHOLD))
          continue;
        if (!CheckPureRotation(it1->first, it2->first)) {
          // VLOG(2) << "outlier edge: " << it1->first << " " << it2->first
          //         << std::endl;
          outlier_num++;
        }
      }
    }
    // std::cout << " outlier num: " << outlier_num;
    for (const auto& [frame_id, rotation] : frame_rotations_) {
      Eigen::AngleAxisd rel_angleAxis(
          rotation.conjugate() * frames_.at(frame_id).rig_from_world.rotation);
      if (rel_angleAxis.angle() > ROTA_THRESHOLD) outlier_num++;
    }
    // std::cout << " " << outlier_num
    //           << " num inner iterations: " << num_inner_iterations <<
    //           std::endl;

    UpdatePoses();
    num_inner_iterations = (outlier_num == 0) ? (num_inner_iterations + 1) : 0;

    if (num_inner_iterations > 5)
      return ceres::CallbackReturnType::SOLVER_TERMINATE_SUCCESSFULLY;
    return ceres::CallbackReturnType::SOLVER_CONTINUE;
  }

 private:
  const std::unordered_map<image_pair_t, ImagePair>& image_pairs_;
  const std::unordered_map<image_t, Image>& images_;
  std::unordered_map<frame_t, Frame>& frames_;
  std::unordered_map<rig_t, Rig>& rigs_;
  std::unordered_map<frame_t, Eigen::Vector3d> frame_positions_;
  std::unordered_map<frame_t, Eigen::Quaterniond> frame_rotations_;
  std::unordered_map<camera_t, Eigen::Vector3d> camera_positions_;
  std::unordered_map<camera_t, Eigen::Quaterniond> camera_rotations_;
  static constexpr double SCALE_THRESHOLD = 1e-3;
  static constexpr double ANGLE_THRESHOLD = 2 * std::sin(EIGEN_PI / 360);
  static constexpr double ROTA_THRESHOLD = 1e-3;
};
}  // namespace MGSfM
