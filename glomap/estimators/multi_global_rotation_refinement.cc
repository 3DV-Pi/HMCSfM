#include "multi_global_rotation_refinement.h"

#include "glomap/estimators/cost_function.h"

#include <colmap/estimators/manifold.h>
#include <colmap/util/cuda.h>
#include <colmap/util/misc.h>

namespace MGSfM {
using namespace glomap;
bool MultiRotationRefiner::Solve(const ViewGraph& view_graph,
                                 std::unordered_map<image_t, Image>& images,
                                 std::unordered_map<frame_t, Frame>& frames,
                                 std::unordered_map<rig_t, Rig>& rigs) {
  // Check if the input data is valid
  if (images.empty()) {
    LOG(ERROR) << "Number of images = " << images.size();
    return false;
  }
  LOG(INFO) << "Setting up the Global Rotation Refinement Problem";
  // Reset the problem
  Reset();

  // Add the constraints that the point tracks impose on the problem
  AddCameraToCameraConstraints(view_graph, images, frames, rigs);

  if (options_.regularize_rotation)
    AddRotationRegularizationConstraints(view_graph, images, frames);

  // Parameterize the variables
  ParameterizeVariables(frames, rigs);

  // Set the solver options.
  ceres::Solver::Summary summary;

  int num_images = images.size();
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

  options_.solver_options.minimizer_progress_to_stdout = VLOG_IS_ON(2);
  ceres::Solve(options_.solver_options, problem_.get(), &summary);
  if (VLOG_IS_ON(2))
    LOG(INFO) << summary.FullReport();
  else
    LOG(INFO) << summary.BriefReport();

  for (auto& [frame_id, frame] : frames) {
    if (!frame.is_registered) continue;
    for (const auto image_id : frame.image_ids) {
      auto& image = images.at(image_id);
      image.cam_from_world.rotation =
          rigs.at(frame.rig_id).cam_from_rigs.at(image.camera_id).rotation *
          frame.rig_from_world.rotation;
    }
  }
  return summary.IsSolutionUsable();
}

void MultiRotationRefiner::Reset() {
  ceres::Problem::Options problem_options;
  problem_options.loss_function_ownership = ceres::DO_NOT_TAKE_OWNERSHIP;
  problem_ = std::make_unique<ceres::Problem>(problem_options);
  // loss_function_ = options_.CreateLossFunction(1e-3); // cauchy loss with threshold 1e-3
  loss_function_ = options_.CreateLossFunction(0.25);
}

void MultiRotationRefiner::AddCameraToCameraConstraints(
    const ViewGraph& view_graph,
    const std::unordered_map<image_t, Image>& images,
    std::unordered_map<frame_t, Frame>& frames,
    std::unordered_map<rig_t, Rig>& rigs) {
  for (const auto& [pair_id, image_pair] : view_graph.image_pairs) {
    if (image_pair.is_valid == false) continue;

    const auto& image1 = images.at(image_pair.image_id1);
    const auto& image2 = images.at(image_pair.image_id2);
    frame_t frame_id1 = image1.frame_id, frame_id2 = image2.frame_id;
    rig_t rig_id1 = image1.rig_id, rig_id2 = image2.rig_id;
    camera_t camera_id1 = image1.camera_id, camera_id2 = image2.camera_id;

    const Eigen::Quaterniond& rotation_obs = image_pair.cam2_from_cam1.rotation;

    ceres::CostFunction* cost_function;

    if (frame_id1 == frame_id2) {
      cost_function = InternalRotationError::Create(rotation_obs);
      problem_->AddResidualBlock(cost_function,
                                 loss_function_.get(),
                                 rigs.at(rig_id1)
                                     .cam_from_rigs.at(camera_id1)
                                     .rotation.coeffs()
                                     .data(),
                                 rigs.at(rig_id2)
                                     .cam_from_rigs.at(camera_id2)
                                     .rotation.coeffs()
                                     .data());
    } else if (camera_id1 == camera_id2) {
      cost_function = SingleRotationError::Create(rotation_obs);
      problem_->AddResidualBlock(
          cost_function,
          loss_function_.get(),
          frames.at(frame_id1).rig_from_world.rotation.coeffs().data(),
          frames.at(frame_id2).rig_from_world.rotation.coeffs().data(),
          rigs.at(rig_id1)
              .cam_from_rigs.at(camera_id1)
              .rotation.coeffs()
              .data());
    } else {
      cost_function = MultipleRotationError::Create(rotation_obs);
      problem_->AddResidualBlock(
          cost_function,
          loss_function_.get(),
          frames.at(frame_id1).rig_from_world.rotation.coeffs().data(),
          frames.at(frame_id2).rig_from_world.rotation.coeffs().data(),
          rigs.at(rig_id1)
              .cam_from_rigs.at(camera_id1)
              .rotation.coeffs()
              .data(),
          rigs.at(rig_id2)
              .cam_from_rigs.at(camera_id2)
              .rotation.coeffs()
              .data());
    }
  }
}

void MultiRotationRefiner::AddRotationRegularizationConstraints(
    const ViewGraph& view_graph,
    const std::unordered_map<image_t, Image>& images,
    std::unordered_map<frame_t, Frame>& frames) {
  std::unordered_set<std::pair<frame_t, frame_t>> frame_pairs;
  for (const auto& [pair_id, image_pair] : view_graph.image_pairs) {
    frame_t frame_id1 = images.at(image_pair.image_id1).frame_id;
    frame_t frame_id2 = images.at(image_pair.image_id2).frame_id;

    if (frame_id1 == frame_id2) continue;
    const auto& frame1 = frames.at(frame_id1);
    const auto& frame2 = frames.at(frame_id2);
    if (!(frame1.is_registered && frame2.is_registered) ||
        frame1.rig_id != frame2.rig_id)
      continue;
    if (frame_id1 > frame_id2) std::swap(frame_id1, frame_id2);
    if (frame_id2 - frame_id1 > 3) continue;
    frame_pairs.emplace(frame_id1, frame_id2);
  }
  ceres::CostFunction* reg_cost_function =
      RotationRegularization::Create(options_.regularize_weight);
  for (const auto& [frame_id, frame] : frames) {
    if (!(frames.count(frame_id - 1) && frames.count(frame_id + 1))) continue;
    int all_count = frame_pairs.count({frame_id - 1, frame_id}) +
                    frame_pairs.count({frame_id, frame_id + 1}) +
                    frame_pairs.count({frame_id - 1, frame_id + 1});
    if (all_count < 2) continue;
    problem_->AddResidualBlock(
        reg_cost_function,
        nullptr,
        frames.at(frame_id - 1).rig_from_world.rotation.coeffs().data(),
        frames.at(frame_id).rig_from_world.rotation.coeffs().data(),
        frames.at(frame_id + 1).rig_from_world.rotation.coeffs().data());
  }
}

void MultiRotationRefiner::ParameterizeVariables(
    std::unordered_map<frame_t, Frame>& frames,
    std::unordered_map<rig_t, Rig>& rigs) {
  // image_t center;

  // Parameterize rotations, and set rotations and translations to be constant
  int counter = 0;
  for (auto& [frame_id, frame] : frames) {
    if (problem_->HasParameterBlock(
            frame.rig_from_world.rotation.coeffs().data())) {
      colmap::SetQuaternionManifold(
          problem_.get(), frame.rig_from_world.rotation.coeffs().data());
      if (counter == 0) {
        // center = frame_id;
        counter++;
      }
    }
  }
  // if (counter > 0) {
  //   // Set the first image to be fixed to remove the gauge ambiguity.
  //   problem_->SetParameterBlockConstant(
  //       frames.at(center).rig_from_world.rotation.coeffs().data());
  // }

  for (auto& [rig_id, rig] : rigs) {
    for (auto& [camera_id, cam_from_rig] : rig.cam_from_rigs) {
      if (problem_->HasParameterBlock(cam_from_rig.rotation.coeffs().data())) {
        colmap::SetQuaternionManifold(problem_.get(),
                                      cam_from_rig.rotation.coeffs().data());
        // Set ref camera in rig to be fixed to remove the gauge ambiguity.
        if (camera_id == rig.ref_camera_id ||
            !options_.optimize_internal_rotations)
          problem_->SetParameterBlockConstant(
              cam_from_rig.rotation.coeffs().data());
      }
    }
  }
}

}  // namespace MGSfM
