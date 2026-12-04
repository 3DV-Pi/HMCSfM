#include "global_rotation_averagingV2.h"

#include "glomap/estimators/cost_function.h"
#include "glomap/math/rigid3d.h"
#include "glomap/math/tree.h"

#include <colmap/estimators/manifold.h>
#include <colmap/util/cuda.h>
#include <colmap/util/misc.h>

#include <iostream>
#include <queue>

namespace MGSfM {
struct LinearRotationError {
  explicit LinearRotationError(const Eigen::Vector3d& aa_obs)
      : aa_obs_(aa_obs) {}

  template <typename T>
  bool operator()(const T* const aa1, const T* const aa2, T* residuals) const {
    Eigen::Map<Eigen::Matrix<T, 3, 1>> res(residuals);
    res = Eigen::Map<const Eigen::Matrix<T, 3, 1>>(aa1) -
          Eigen::Map<const Eigen::Matrix<T, 3, 1>>(aa2) + aa_obs_.cast<T>();
    return true;
  }

  static ceres::CostFunction* Create(const Eigen::Vector3d& aa_obs) {
    return new ceres::AutoDiffCostFunction<LinearRotationError, 3, 3, 3>(
        new LinearRotationError(aa_obs));
  }

 private:
  Eigen::Vector3d aa_obs_;
};
void RotationEstimatorV2::SetSolverOptions() {
  int num_images = delta_global_rotations_.size();
#ifdef GLOMAP_CUDA_ENABLED
  bool cuda_solver_enabled = false;

#if (CERES_VERSION_MAJOR >= 3 ||                                \
     (CERES_VERSION_MAJOR == 2 && CERES_VERSION_MINOR >= 2)) && \
    !defined(CERES_NO_CUDA)
  if (options_.use_gpu && num_images >= options_.min_num_images_gpu_solver) {
    cuda_solver_enabled = true;
    options_.solver_options.dense_linear_algebra_library_type = ceres::CUDA;
  }
#else
  if (options_.use_gpu) {
    LOG_FIRST_N(WARNING, 1)
        << "Requested to use GPU for bundle adjustment, but Ceres was "
           "compiled without CUDA support. Falling back to CPU-based dense "
           "solvers.";
  }
#endif

#if (CERES_VERSION_MAJOR >= 3 ||                                \
     (CERES_VERSION_MAJOR == 2 && CERES_VERSION_MINOR >= 3)) && \
    !defined(CERES_NO_CUDSS)
  if (options_.use_gpu && num_images >= options_.min_num_images_gpu_solver) {
    cuda_solver_enabled = true;
    options_.solver_options.sparse_linear_algebra_library_type =
        ceres::CUDA_SPARSE;
  }
#else
  if (options_.use_gpu) {
    LOG_FIRST_N(WARNING, 1)
        << "Requested to use GPU for bundle adjustment, but Ceres was "
           "compiled without cuDSS support. Falling back to CPU-based sparse "
           "solvers.";
  }
#endif

  if (cuda_solver_enabled) {
    const std::vector<int> gpu_indices =
        colmap::CSVToVector<int>(options_.gpu_index);
    THROW_CHECK_GT(gpu_indices.size(), 0);
    colmap::SetBestCudaDevice(gpu_indices[0]);
  }
#else
  if (options_.use_gpu) {
    LOG_FIRST_N(WARNING, 1)
        << "Requested to use GPU for bundle adjustment, but COLMAP was "
           "compiled without CUDA support. Falling back to CPU-based "
           "solvers.";
  }
#endif  // GLOMAP_CUDA_ENABLED

  // Do not use the iterative solver, as it does not seem to be helpful
  options_.solver_options.linear_solver_type = ceres::SPARSE_NORMAL_CHOLESKY;
  options_.solver_options.preconditioner_type = ceres::JACOBI;
}
void RotationEstimatorV2::Reset() {
  ceres::Problem::Options problem_options;
  problem_options.loss_function_ownership = ceres::DO_NOT_TAKE_OWNERSHIP;
  problem_ = std::make_unique<ceres::Problem>(problem_options);
}

void RotationEstimatorV2::InitializeFromMaximumSpanningTree(
    const ViewGraph& view_graph, std::unordered_map<image_t, Image>& images) {
  // Here, we assume that largest connected component is already retrieved, so
  // we do not need to do that again compute maximum spanning tree.
  std::unordered_map<image_t, image_t> parents;
  image_t root = MaximumSpanningTree(view_graph, images, parents, INLIER_NUM);

  // Iterate through the tree to initialize the rotation
  // Establish child info
  std::unordered_map<image_t, std::vector<image_t>> children;
  for (const auto& [image_id, image] : images) {
    if (!image.is_registered) continue;
    children.insert(std::make_pair(image_id, std::vector<image_t>()));
  }
  for (auto& [child, parent] : parents) {
    if (root == child) continue;
    children[parent].emplace_back(child);
  }

  std::queue<image_t> indexes;
  indexes.push(root);

  while (!indexes.empty()) {
    image_t curr = indexes.front();
    indexes.pop();

    // Add all children into the tree
    for (auto& child : children[curr]) indexes.push(child);
    // If it is root, then fix it to be the original estimation
    if (curr == root) continue;

    // Directly use the relative pose for estimation rotation
    const ImagePair& image_pair = view_graph.image_pairs.at(
        ImagePair::ImagePairToPairId(curr, parents[curr]));
    if (image_pair.image_id1 == curr) {
      // 1_R_w = 2_R_1^T * 2_R_w
      images[curr].cam_from_world.rotation =
          (Inverse(image_pair.cam2_from_cam1) *
           images[parents[curr]].cam_from_world)
              .rotation;
    } else {
      // 2_R_w = 2_R_1 * 1_R_w
      images[curr].cam_from_world.rotation =
          (image_pair.cam2_from_cam1 * images[parents[curr]].cam_from_world)
              .rotation;
    }
  }
}
void RotationEstimatorV2::AddCameraToCameraConstraints() {
  int i = 0;
  for (const auto& [image_id1, image_id2, qvec] : relative_rotations_) {
    ceres::CostFunction* cost_function =
        LinearRotationError::Create(delta_relative_rotations_.at(i));
    problem_->AddResidualBlock(cost_function,
                               loss_function_.get(),
                               delta_global_rotations_.at(image_id1).data(),
                               delta_global_rotations_.at(image_id2).data());
    ++i;
  }
}

bool RotationEstimatorV2::Solve() {
  Reset();
  AddCameraToCameraConstraints();
  ceres::Solver::Summary summary;
  ceres::Solve(options_.solver_options, problem_.get(), &summary);
  VLOG(2) << summary.BriefReport();
  return summary.IsSolutionUsable();
}

void RotationEstimatorV2::UpdateGlobalRotations() {
  for (auto& [image_id, rotation_ptr] : global_rotations_) {
    *rotation_ptr = (*rotation_ptr * Eigen::Quaterniond(AngleAxisToRotation(
                                         delta_global_rotations_.at(image_id))))
                        .normalized();
  }
}

void RotationEstimatorV2::ComputeResiduals() {
  int i = 0;
  for (const auto& [image_id1, image_id2, qvec] : relative_rotations_) {
    const Eigen::Quaterniond relative_rotation_qvec =
        (global_rotations_.at(image_id2)->conjugate() * qvec *
         *global_rotations_.at(image_id1))
            .normalized();
    const Eigen::AngleAxisd relative_rotation_aa(relative_rotation_qvec);
    delta_relative_rotations_.at(i) =
        relative_rotation_aa.axis() * relative_rotation_aa.angle();
    ++i;
  }
}

double RotationEstimatorV2::ComputeAverageStepSize() {
  double mean_angle = 0.0;
  for (const auto& [image_id, rotation] : delta_global_rotations_) {
    const double angle = rotation.norm();
    mean_angle += angle;
  }
  return mean_angle / delta_global_rotations_.size();
}

bool RotationEstimatorV2::EstimateRotations(
    std::vector<std::tuple<image_t, image_t, Eigen::Quaterniond>>&
        relative_rotations,
    std::unordered_map<image_t, Eigen::Quaterniond*>& global_rotations) {
  relative_rotations_.swap(relative_rotations);
  global_rotations_.swap(global_rotations);
  delta_global_rotations_.clear();
  delta_global_rotations_.reserve(global_rotations_.size());
  for (auto& [image_id, rotation_ptr] : global_rotations_) {
    delta_global_rotations_[image_id] = Eigen::Vector3d::Zero();
  }

  delta_relative_rotations_.clear();
  delta_relative_rotations_.reserve(relative_rotations_.size());
  for (const auto& [image_id1, image_id2, qvec] : relative_rotations_) {
    delta_relative_rotations_.emplace_back(Eigen::Vector3d::Zero());
  }
  SetSolverOptions();
  loss_function_ = std::make_shared<L1NormLoss>();
  for (int it = 0; it < 5; it++) {
    ComputeResiduals();
    if (!Solve()) return false;
    UpdateGlobalRotations();
    double mean_angle = ComputeAverageStepSize();
    VLOG(2) << "Iteration: " << it << " mean angle: " << mean_angle;
    if (mean_angle < options_.mean_convergence_threshold) break;
  }
  SetSolverOptions();
  loss_function_ = std::make_shared<ceres::CauchyLoss>(1e-3);
  for (int it = 0; it < options_.max_num_iterations; it++) {
    ComputeResiduals();
    if (!Solve()) return false;
    UpdateGlobalRotations();
    double mean_angle = ComputeAverageStepSize();
    VLOG(2) << "Iteration: " << it << " mean angle: " << mean_angle;
    if (mean_angle < options_.mean_convergence_threshold) break;
  }
  return true;
}

bool RotationEstimatorV2::EstimateRotations(
    const ViewGraph& view_graph, std::unordered_map<image_t, Image>& images) {
  InitializeFromMaximumSpanningTree(view_graph, images);
  // Initialize delta rotation
  std::vector<std::tuple<image_t, image_t, Eigen::Quaterniond>>
      relative_rotations;
  relative_rotations.reserve(view_graph.num_pairs);
  for (const auto& [pair_id, image_pair] : view_graph.image_pairs) {
    if (!image_pair.is_valid) continue;
    relative_rotations.emplace_back(image_pair.image_id1,
                                    image_pair.image_id2,
                                    image_pair.cam2_from_cam1.rotation);
  }

  std::unordered_map<image_t, Eigen::Quaterniond*> global_rotations;
  global_rotations.reserve(images.size());
  for (auto& [image_id, image] : images) {
    if (!image.is_registered) continue;
    global_rotations.emplace(image_id, &image.cam_from_world.rotation);
  }

  return EstimateRotations(relative_rotations, global_rotations);
}

}  // namespace MGSfM