#pragma once

#include "glomap/estimators/cost_function.h"
#include "glomap/estimators/optimization_base.h"
#include "glomap/math/rigid3d.h"
#include "glomap/scene/types_sfm.h"
#include "glomap/types.h"

namespace MGSfM {
using namespace glomap;

struct MultiPositionEstimatorOptions : public OptimizationBaseOptions {
  // Flags for which parameters to optimize
  bool optimize_internal_translation = true;
  bool regularize_trajectory = true;

  bool skip_angle_refinement = true;

  double regularize_weight = 1e-2;
  double angle_thresh = 0.5;
  double distance_thresh = 1e-1;

  bool use_gpu = true;
  std::string gpu_index = "-1";
  int min_num_images_gpu_solver = 50;

  // Constrain the minimum number of views per track
  int min_num_view_per_track = 3;

  MultiPositionEstimatorOptions() : OptimizationBaseOptions() {
    solver_options.max_num_iterations = 200;
    solver_options.max_num_consecutive_invalid_steps = 10;
  }

  std::shared_ptr<ceres::LossFunction> CreateLossFunction(double threshold) {
    return std::make_shared<ceres::CauchyLoss>(threshold);
  }
};

class MultiPositionEstimator {
 public:
  MultiPositionEstimator(const MultiPositionEstimatorOptions& options);

  // Returns true if the optimization was a success, false if there was a
  // failure.
  // Assume tracks here are already filtered
  bool Initialize(const ViewGraph& view_graph,
                  std::unordered_map<image_t, Image>& images,
                  std::unordered_map<frame_t, Frame>& frames,
                  std::unordered_map<rig_t, Rig>& rigs);

  bool Refine(const ViewGraph& view_graph,
              std::unordered_map<image_t, Image>& images,
              std::unordered_map<frame_t, Frame>& frames,
              std::unordered_map<rig_t, Rig>& rigs);

  MultiPositionEstimatorOptions& GetOptions() { return options_; }

 protected:
  // Creates camera to camera constraints from relative translations. (3D)
  void AddCameraToCameraDistanceConstraints(
      const ViewGraph& view_graph,
      std::unordered_map<image_t, Image>& images,
      std::unordered_map<frame_t, Frame>& frames,
      std::unordered_map<rig_t, Rig>& rigs);

  void AddCameraToCameraAngleConstraints(
      const ViewGraph& view_graph,
      std::unordered_map<image_t, Image>& images,
      std::unordered_map<frame_t, Frame>& frames,
      std::unordered_map<rig_t, Rig>& rigs);

  void AddTrajectoryDistanceRegularization(
      const ViewGraph& view_graph,
      std::unordered_map<image_t, Image>& images,
      std::unordered_map<frame_t, Frame>& frames);

  void AddTrajectoryAngleRegularization(
      const ViewGraph& view_graph,
      std::unordered_map<image_t, Image>& images,
      std::unordered_map<frame_t, Frame>& frames);

  // Parameterize the variables, set image rig poses to be constant if desired
  void ParameterizeVariables(const std::unordered_map<frame_t, Frame>& frames,
                             const std::unordered_map<rig_t, Rig>& rigs);

  // Data members
  MultiPositionEstimatorOptions options_;

  std::unique_ptr<ceres::Problem> problem_;

  std::shared_ptr<ceres::LossFunction> loss_function_;
};

}  // namespace MGSfM
