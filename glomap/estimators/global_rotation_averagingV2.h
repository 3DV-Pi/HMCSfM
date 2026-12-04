#pragma once

#include "glomap/estimators/optimization_base.h"
#include "glomap/scene/types_sfm.h"
#include "glomap/types.h"

#include <string>
#include <vector>

#include <ceres/ceres.h>

namespace MGSfM {
using namespace glomap;
class HalfNormLoss : public ceres::LossFunction {
 public:
  explicit HalfNormLoss() {}  // s is the squared residual
  void Evaluate(double s, double* rho) const override {
    const double d = s + EPS;
    const double error = std::sqrt(std::sqrt(d));
    rho[0] = error;
    rho[1] = 0.25 * error / d;
    rho[2] = rho[1] * (-0.75) / d;
  }
};
class L1NormLoss : public ceres::LossFunction {
 public:
  explicit L1NormLoss() {}  // s is the squared residual
  void Evaluate(double s, double* rho) const override {
    const double d = s + EPS;
    const double error = std::sqrt(d);
    rho[0] = error;
    rho[1] = 0.5 / error;
    rho[2] = rho[1] * (-0.5) / d;
  }
};
class GemanMcClureLoss : public ceres::LossFunction {
 public:
  explicit GemanMcClureLoss(double a) : a2_(a * a) {}
  virtual void Evaluate(double s, double* rho) const override {
    const double d = s + a2_;
    rho[0] = s / d;
    rho[1] = a2_ / (d * d);
    rho[2] = -2.0 * a2_ / (d * d * d);
  }

 private:
  const double a2_;
};
struct RotationEstimatorOptionsV2 : public OptimizationBaseOptions {
  // Average step size threshold to terminate the L1 minimization
  bool use_gpu = true;
  std::string gpu_index = "-1";
  int min_num_images_gpu_solver = 50;

  int max_num_iterations = 10;
  double mean_convergence_threshold = 1e-3;
  std::shared_ptr<ceres::LossFunction> CreateL1NormLoss() {
    return std::make_shared<L1NormLoss>();
  }
  std::shared_ptr<ceres::LossFunction> CreateHalfNormLoss() {
    return std::make_shared<HalfNormLoss>();
  }
};

class RotationEstimatorV2 {
 public:
  explicit RotationEstimatorV2(const RotationEstimatorOptionsV2& options)
      : options_(options) {}

  // Estimates the global orientations of all views based on an initial
  // guess. Returns true on successful estimation and false otherwise.
  bool EstimateRotations(const ViewGraph& view_graph,
                         std::unordered_map<image_t, Image>& images);

  bool EstimateRotations(
      std::vector<std::tuple<image_t, image_t, Eigen::Quaterniond>>&
          relative_rotations,
      std::unordered_map<image_t, Eigen::Quaterniond*>& global_rotations);

 protected:
  void SetSolverOptions();
  void Reset();
  bool Solve();

  void AddCameraToCameraConstraints();

  void InitializeFromMaximumSpanningTree(
      const ViewGraph& view_graph, std::unordered_map<image_t, Image>& images);

  // Updates the global rotations based on the current rotation change.
  void UpdateGlobalRotations();

  // Computes the relative rotation (tangent space) residuals based on the
  // current global orientation estimates.
  void ComputeResiduals();

  // Computes the average size of the most recent step of the algorithm.
  // The is the average over all non-fixed global_orientations_ of their
  // rotation magnitudes.
  double ComputeAverageStepSize();

  // Options for the solver.
  RotationEstimatorOptionsV2 options_;

  std::unique_ptr<ceres::Problem> problem_;
  std::shared_ptr<ceres::LossFunction> loss_function_;

  // Varaibles for intermidiate results
  std::vector<std::tuple<image_t, image_t, Eigen::Quaterniond>>
      relative_rotations_;
  std::unordered_map<image_t, Eigen::Quaterniond*> global_rotations_;
  std::vector<Eigen::Vector3d> delta_relative_rotations_;
  std::unordered_map<image_t, Eigen::Vector3d> delta_global_rotations_;
};

}  // namespace MGSfM
