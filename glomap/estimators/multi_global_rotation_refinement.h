#pragma once

#include "glomap/estimators/optimization_base.h"
#include "glomap/math/rigid3d.h"
#include "glomap/scene/types_sfm.h"
#include "glomap/types.h"

#include <ceres/ceres.h>

namespace MGSfM {
using namespace glomap;
class SmoothPowerLoss : public ceres::LossFunction {
 public:
  explicit SmoothPowerLoss(double index) : index_(index) {}
  // s is the squared residual, for L_0.5, index should be 0.25
  void Evaluate(double s, double rho[3]) const override {
    const double d = s + EPS;
    const double error = std::pow(d, index_);
    rho[0] = error;
    rho[1] = index_ * error / d;
    rho[2] = rho[1] * (index_ - 1) / d;
  }

 private:
  const double index_;
};
struct MultiRotationRefinerOptions : public OptimizationBaseOptions {
 public:
  bool optimize_internal_rotations = true;
  bool regularize_rotation = true;
  double regularize_weight = 1e-2;
  double power_index = 0.5; // 0.25

  bool use_gpu = true;
  std::string gpu_index = "-1";
  int min_num_images_gpu_solver = 50;
  std::shared_ptr<ceres::LossFunction> CreateLossFunction(double power_index)
  {
    return std::make_shared<SmoothPowerLoss>(power_index);
  }
  // std::shared_ptr<ceres::LossFunction> CreateLossFunction(double threshold) {
  //   return std::make_shared<ceres::CauchyLoss>(threshold);
  // }
};

class MultiRotationRefiner {
 public:
  MultiRotationRefiner(const MultiRotationRefinerOptions& options)
      : options_(options) {}

  // Returns true if the optimization was a success, false if there was a
  // failure.
  // Assume tracks here are already filtered
  bool Solve(const ViewGraph& view_graph,
             std::unordered_map<image_t, Image>& images,
             std::unordered_map<frame_t, Frame>& frames,
             std::unordered_map<rig_t, Rig>& rigs);

  MultiRotationRefinerOptions& GetOptions() { return options_; }

 private:
  // Reset the problem
  void Reset();

  void AddCameraToCameraConstraints(
      const ViewGraph& view_graph,
      const std::unordered_map<image_t, Image>& images,
      std::unordered_map<frame_t, Frame>& frames,
      std::unordered_map<rig_t, Rig>& rigs);

  void AddRotationRegularizationConstraints(
      const ViewGraph& view_graph,
      const std::unordered_map<image_t, Image>& images,
      std::unordered_map<frame_t, Frame>& frames);

  // Parameterize the variables, set some variables to be constant if
  // desired
  void ParameterizeVariables(std::unordered_map<frame_t, Frame>& frames,
                             std::unordered_map<rig_t, Rig>& rigs);

  MultiRotationRefinerOptions options_;

  std::unique_ptr<ceres::Problem> problem_;
  std::shared_ptr<ceres::LossFunction> loss_function_;
};

}  // namespace MGSfM
