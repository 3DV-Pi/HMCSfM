#include "glomap/estimators/multi_global_position_averaging.h"

#include "glomap/scene/evaluation.h"

#include "colmap/estimators/cost_functions.h"
#include "colmap/estimators/manifold.h"
#include "colmap/util/cuda.h"
#include "colmap/util/misc.h"
#include "colmap/util/types.h"

namespace MGSfM {
using namespace glomap;
MultiPositionEstimator::MultiPositionEstimator(
    const MultiPositionEstimatorOptions& options)
    : options_(options) {}

bool MultiPositionEstimator::Initialize(
    const ViewGraph& view_graph,
    std::unordered_map<image_t, Image>& images,
    std::unordered_map<frame_t, Frame>& frames,
    std::unordered_map<rig_t, Rig>& rigs) {
  if (images.empty()) {
    LOG(ERROR) << "Number of images = " << images.size();
    return false;
  }
  if (view_graph.image_pairs.empty()) {
    LOG(ERROR) << "Number of image_pairs = " << view_graph.image_pairs.size();
    return false;
  }

  // LOG(INFO) << "Setting up the Camera-to-Camera Initialization Problem";

  ceres::Problem::Options problem_options;
  problem_options.loss_function_ownership = ceres::DO_NOT_TAKE_OWNERSHIP;
  problem_ = std::make_unique<ceres::Problem>(problem_options);
  loss_function_ = options_.CreateLossFunction(options_.distance_thresh);

  for (auto& [frame_id, frame] : frames) {
    frame.rig_from_world.translation = frame.Center();
  }

  AddCameraToCameraDistanceConstraints(view_graph, images, frames, rigs);

  // if (options_.regularize_trajectory) {
  //   AddTrajectoryDistanceRegularization(view_graph, images, frames);
  // }

  // Parameterize the variables, set image rig poses to be constant if desired
  ParameterizeVariables(frames, rigs);

  // LOG(INFO) << "Solving the Distance Refinement problem";

  ceres::Solver::Summary summary;
  options_.solver_options.minimizer_progress_to_stdout = VLOG_IS_ON(2);
  ceres::Solve(options_.solver_options, problem_.get(), &summary);

  // if (VLOG_IS_ON(2)) {
  //   LOG(INFO) << summary.FullReport();
  // } else {
  //   LOG(INFO) << summary.BriefReport();
  // }

  for (auto& [frame_id, frame] : frames) {
    if (!frame.is_registered) continue;
    frame.rig_from_world.translation =
        frame.rig_from_world.rotation * -frame.rig_from_world.translation;
    for (auto& image_id : frame.image_ids) {
      auto& image = images.at(image_id);
      const auto& cam_from_rig =
          rigs.at(frame.rig_id).cam_from_rigs.at(image.camera_id);
      image.cam_from_world.translation =
          cam_from_rig.rotation * frame.rig_from_world.translation +
          cam_from_rig.translation;
    }
  }

  return summary.IsSolutionUsable();
}

bool MultiPositionEstimator::Refine(const ViewGraph& view_graph,
                                    std::unordered_map<image_t, Image>& images,
                                    std::unordered_map<frame_t, Frame>& frames,
                                    std::unordered_map<rig_t, Rig>& rigs) {
  if (images.empty()) {
    LOG(ERROR) << "Number of images = " << images.size();
    return false;
  }
  if (view_graph.image_pairs.empty()) {
    LOG(ERROR) << "Number of image_pairs = " << view_graph.image_pairs.size();
    return false;
  }

  LOG(INFO) << "Setting up the Camera-to-Camera Refinement Problem";
 
  ceres::Problem::Options problem_options;
  problem_options.loss_function_ownership = ceres::DO_NOT_TAKE_OWNERSHIP;
  problem_ = std::make_unique<ceres::Problem>(problem_options);
  loss_function_ =
      options_.CreateLossFunction(std::sin(DegToRad(options_.angle_thresh)));

  for (auto& [frame_id, frame] : frames) {
    frame.rig_from_world.translation = frame.Center();
  }

  AddCameraToCameraAngleConstraints(view_graph, images, frames, rigs);
  if (options_.regularize_trajectory) {
    AddTrajectoryAngleRegularization(view_graph, images, frames);
  }

  ParameterizeVariables(frames, rigs);

  LOG(INFO) << "Solving the Angle Refinement Problem ...";

  ceres::Solver::Summary summary;
  options_.solver_options.minimizer_progress_to_stdout = VLOG_IS_ON(2);
  ceres::Solve(options_.solver_options, problem_.get(), &summary);

  // if (VLOG_IS_ON(2)) {
  //   LOG(INFO) << summary.FullReport();
  // } else {
  //   LOG(INFO) << summary.BriefReport();
  // }

  for (auto& [frame_id, frame] : frames) {
    if (!frame.is_registered) continue;
    frame.rig_from_world.translation =
        frame.rig_from_world.rotation * -frame.rig_from_world.translation;
    for (auto& image_id : frame.image_ids) {
      auto& image = images.at(image_id);
      const auto& cam_from_rig =
          rigs.at(frame.rig_id).cam_from_rigs.at(image.camera_id);
      image.cam_from_world.translation =
          cam_from_rig.rotation * frame.rig_from_world.translation +
          cam_from_rig.translation;
    }
  }
  return summary.IsSolutionUsable();
}

void MultiPositionEstimator::AddCameraToCameraDistanceConstraints(
    const ViewGraph& view_graph,
    std::unordered_map<image_t, Image>& images,
    std::unordered_map<frame_t, Frame>& frames,
    std::unordered_map<rig_t, Rig>& rigs) {
  for (const auto& [pair_id, image_pair] : view_graph.image_pairs) {
    if (image_pair.is_valid == false) continue;

    const auto& image1 = images.at(image_pair.image_id1);
    const auto& image2 = images.at(image_pair.image_id2);
    frame_t frame_id1 = image1.frame_id, frame_id2 = image2.frame_id;
    rig_t rig_id1 = image1.rig_id, rig_id2 = image2.rig_id;
    camera_t camera_id1 = image1.camera_id, camera_id2 = image2.camera_id;

    Eigen::Vector3d translation_obs =
        -(image2.cam_from_world.rotation.inverse() *
          image_pair.cam2_from_cam1.translation)
             .normalized();

    ceres::CostFunction* cost_function;

    if (frame_id1 == frame_id2) {
      cost_function =
          IC2CDistanceError::Create(translation_obs,
                                    image1.cam_from_world.rotation.inverse(),
                                    image2.cam_from_world.rotation.inverse());
      problem_->AddResidualBlock(
          cost_function,
          loss_function_.get(),
          rigs.at(rig_id1).cam_from_rigs.at(camera_id1).translation.data(),
          rigs.at(rig_id2).cam_from_rigs.at(camera_id2).translation.data());
    } else if (camera_id1 == camera_id2) {
      cost_function =
          ESC2CDistanceError::Create(translation_obs,
                                     image1.cam_from_world.rotation.inverse(),
                                     image2.cam_from_world.rotation.inverse());
      problem_->AddResidualBlock(
          cost_function,
          loss_function_.get(),
          frames.at(frame_id1).rig_from_world.translation.data(),
          frames.at(frame_id2).rig_from_world.translation.data(),
          rigs.at(rig_id1).cam_from_rigs.at(camera_id1).translation.data());
    } else {
      cost_function =
          EMC2CDistanceError::Create(translation_obs,
                                     image1.cam_from_world.rotation.inverse(),
                                     image2.cam_from_world.rotation.inverse());
      problem_->AddResidualBlock(
          cost_function,
          loss_function_.get(),
          frames.at(frame_id1).rig_from_world.translation.data(),
          frames.at(frame_id2).rig_from_world.translation.data(),
          rigs.at(rig_id1).cam_from_rigs.at(camera_id1).translation.data(),
          rigs.at(rig_id2).cam_from_rigs.at(camera_id2).translation.data());
    }
  }

  VLOG(2) << problem_->NumResidualBlocks()
          << " camera to camera constraints were added to the position "
             "estimation problem.";
}

void MultiPositionEstimator::AddCameraToCameraAngleConstraints(
    const ViewGraph& view_graph,
    std::unordered_map<image_t, Image>& images,
    std::unordered_map<frame_t, Frame>& frames,
    std::unordered_map<rig_t, Rig>& rigs) {
  for (const auto& [pair_id, image_pair] : view_graph.image_pairs) {
    if (image_pair.is_valid == false) continue;

    const auto& image1 = images.at(image_pair.image_id1);
    const auto& image2 = images.at(image_pair.image_id2);
    frame_t frame_id1 = image1.frame_id, frame_id2 = image2.frame_id;
    rig_t rig_id1 = image1.rig_id, rig_id2 = image2.rig_id;
    camera_t camera_id1 = image1.camera_id, camera_id2 = image2.camera_id;

    Eigen::Vector3d translation_obs =
        -(image2.cam_from_world.rotation.inverse() *
          image_pair.cam2_from_cam1.translation)
             .normalized();

    ceres::CostFunction* cost_function;

    if (frame_id1 == frame_id2) {
      cost_function =
          IC2CAngleError::Create(translation_obs,
                                 image1.cam_from_world.rotation.inverse(),
                                 image2.cam_from_world.rotation.inverse());
      problem_->AddResidualBlock(
          cost_function,
          loss_function_.get(),
          rigs.at(rig_id1).cam_from_rigs.at(camera_id1).translation.data(),
          rigs.at(rig_id2).cam_from_rigs.at(camera_id2).translation.data());
    } else if (camera_id1 == camera_id2) {
      cost_function =
          ESC2CAngleError::Create(translation_obs,
                                  image1.cam_from_world.rotation.inverse(),
                                  image2.cam_from_world.rotation.inverse());
      problem_->AddResidualBlock(
          cost_function,
          loss_function_.get(),
          frames.at(frame_id1).rig_from_world.translation.data(),
          frames.at(frame_id2).rig_from_world.translation.data(),
          rigs.at(rig_id1).cam_from_rigs.at(camera_id1).translation.data());
    } else {
      cost_function =
          EMC2CAngleError::Create(translation_obs,
                                  image1.cam_from_world.rotation.inverse(),
                                  image2.cam_from_world.rotation.inverse());
      problem_->AddResidualBlock(
          cost_function,
          loss_function_.get(),
          frames.at(frame_id1).rig_from_world.translation.data(),
          frames.at(frame_id2).rig_from_world.translation.data(),
          rigs.at(rig_id1).cam_from_rigs.at(camera_id1).translation.data(),
          rigs.at(rig_id2).cam_from_rigs.at(camera_id2).translation.data());
    }
  }

  VLOG(2) << problem_->NumResidualBlocks()
          << " camera to camera constraints were added to the position "
             "estimation problem.";
}

void MultiPositionEstimator::AddTrajectoryAngleRegularization(
    const ViewGraph& view_graph,
    std::unordered_map<image_t, Image>& images,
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
      TransRegularization::Create(options_.regularize_weight);
  for (const auto& [frame_id, frame] : frames) {
    if (!(frames.count(frame_id - 1) && frames.count(frame_id + 1))) continue;
    int all_count = frame_pairs.count({frame_id - 1, frame_id}) +
                    frame_pairs.count({frame_id, frame_id + 1}) +
                    frame_pairs.count({frame_id - 1, frame_id + 1});
    if (all_count < 2) continue;
    problem_->AddResidualBlock(
        reg_cost_function,
        nullptr,
        frames.at(frame_id - 1).rig_from_world.translation.data(),
        frames.at(frame_id).rig_from_world.translation.data(),
        frames.at(frame_id + 1).rig_from_world.translation.data());
  }
}

void MultiPositionEstimator::AddTrajectoryDistanceRegularization(
    const ViewGraph& view_graph,
    std::unordered_map<image_t, Image>& images,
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
      TransDistanceRegularization::Create(options_.regularize_weight);
  for (const auto& [frame_id, frame] : frames) {
    if (!(frames.count(frame_id - 1) && frames.count(frame_id + 1))) continue;
    int all_count = frame_pairs.count({frame_id - 1, frame_id}) +
                    frame_pairs.count({frame_id, frame_id + 1}) +
                    frame_pairs.count({frame_id - 1, frame_id + 1});
    if (all_count < 2) continue;
    problem_->AddResidualBlock(
        reg_cost_function,
        nullptr,
        frames.at(frame_id - 1).rig_from_world.translation.data(),
        frames.at(frame_id).rig_from_world.translation.data(),
        frames.at(frame_id + 1).rig_from_world.translation.data());
  }
}

void MultiPositionEstimator::ParameterizeVariables(
    const std::unordered_map<frame_t, Frame>& frames,
    const std::unordered_map<rig_t, Rig>& rigs) {
  // For the global positioning, do not set any camera to be constant for
  // easier convergence

  // fix the translation of ref camera in rigs to be constant
  for (auto& [rig_id, rig] : rigs) {
    for (auto& [camera_id, cam_from_rig] : rig.cam_from_rigs) {
      if (problem_->HasParameterBlock(cam_from_rig.translation.data())) {
        if (camera_id == rig.ref_camera_id ||
            !options_.optimize_internal_translation)
          problem_->SetParameterBlockConstant(cam_from_rig.translation.data());
      }
    }
  }

  int num_images = frames.size();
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

  // Set up the options for the solver
  // Do not use iterative solvers, for its suboptimal performance.
  options_.solver_options.linear_solver_type = ceres::SPARSE_NORMAL_CHOLESKY;
  options_.solver_options.preconditioner_type = ceres::JACOBI;
}

}  // namespace MGSfM