#pragma once

#include "glomap/estimators/cost_function.h"
#include "glomap/estimators/optimization_base.h"
#include "glomap/math/rigid3d.h"
#include "glomap/scene/types_sfm.h"
#include "glomap/types.h"

namespace MGSfM {
using namespace glomap;

struct MultiPositionRefinerOptions : public OptimizationBaseOptions {
  // Flags for which parameters to optimize
  bool optimize_positions = true;
  bool optimize_points = true;
  bool optimize_internal_translation = true;
  bool regularize_trajectory = true;
  bool adaptive_termination = true;

  double regularize_weight = 1e-2;
  double angle_thresh = 0.5;

  bool use_gpu = true;
  std::string gpu_index = "-1";
  int min_num_images_gpu_solver = 50;

  // Constrain the minimum number of views per track
  int min_num_view_per_track = 3;

  MultiPositionRefinerOptions() : OptimizationBaseOptions() {
    solver_options.max_num_iterations = 300;
    solver_options.max_num_consecutive_invalid_steps = 10;
  }

  std::shared_ptr<ceres::LossFunction> CreateLossFunction(double threshold) {
    return std::make_shared<ceres::CauchyLoss>(threshold);
  }
};

class MultiPositionRefiner {
 public:
  MultiPositionRefiner(const MultiPositionRefinerOptions& options);

  // Returns true if the optimization was a success, false if there was a
  // failure.
  // Assume tracks here are already filtered
  bool Solve(const ViewGraph& view_graph,
             std::unordered_map<camera_t, Camera>& cameras,
             std::unordered_map<image_t, Image>& images,
             std::unordered_map<track_t, Track>& tracks,
             std::unordered_map<frame_t, Frame>& frames,
             std::unordered_map<rig_t, Rig>& rigs);

  MultiPositionRefinerOptions& GetOptions() { return options_; }

 protected:
  void AddTrajectoryRegularizationConstraints(
      const ViewGraph& view_graph,
      std::unordered_map<image_t, Image>& images,
      std::unordered_map<frame_t, Frame>& frames);

  // Add tracks to the problem
  void AddPointToCameraConstraints(
      std::unordered_map<camera_t, Camera>& cameras,
      std::unordered_map<image_t, Image>& images,
      std::unordered_map<track_t, Track>& tracks,
      std::unordered_map<frame_t, Frame>& frames,
      std::unordered_map<rig_t, Rig>& rigs);

  // Add a single track to the problem
  void AddTrackToProblem(std::unordered_map<camera_t, Camera>& cameras,
                         std::unordered_map<image_t, Image>& images,
                         Track& track,
                         std::unordered_map<frame_t, Frame>& frames,
                         std::unordered_map<rig_t, Rig>& rigs);

  // Set the parameter groups
  void AddCamerasAndPointsToParameterGroups(
      std::unordered_map<track_t, Track>& tracks,
      std::unordered_map<frame_t, Frame>& frames,
      std::unordered_map<rig_t, Rig>& rigs);

  // Parameterize the variables, set some variables to be constant if desired
  void ParameterizeVariables(std::unordered_map<track_t, Track>& tracks,
                             std::unordered_map<frame_t, Frame>& frames,
                             std::unordered_map<rig_t, Rig>& rigs);

  // Data members
  MultiPositionRefinerOptions options_;

  std::unique_ptr<ceres::Problem> problem_;

  // loss functions for reweighted terms
  std::shared_ptr<ceres::LossFunction> loss_function_;
  std::shared_ptr<ceres::LossFunction> loss_function_ptcam_uncalibrated_;
  std::shared_ptr<ceres::LossFunction> loss_function_ptcam_calibrated_;
};

}  // namespace MGSfM
