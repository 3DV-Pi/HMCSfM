#include "glomap/estimators/multi_global_position_refinement.h"

#include "glomap/scene/evaluation.h"

#include "colmap/estimators/cost_functions.h"
#include "colmap/estimators/manifold.h"
#include "colmap/util/cuda.h"
#include "colmap/util/misc.h"
#include "colmap/util/types.h"

namespace MGSfM {
using namespace glomap;
MultiPositionRefiner::MultiPositionRefiner(
    const MultiPositionRefinerOptions& options)
    : options_(options) {}

bool MultiPositionRefiner::Solve(const ViewGraph& view_graph,
                                 std::unordered_map<camera_t, Camera>& cameras,
                                 std::unordered_map<image_t, Image>& images,
                                 std::unordered_map<track_t, Track>& tracks,
                                 std::unordered_map<frame_t, Frame>& frames,
                                 std::unordered_map<rig_t, Rig>& rigs) {
  if (frames.empty()) {
    LOG(ERROR) << "Number of images = " << frames.size();
    return false;
  }
  if (view_graph.image_pairs.empty()) {
    LOG(ERROR) << "Number of image_pairs = " << view_graph.image_pairs.size();
    return false;
  }
  if (tracks.empty()) {
    LOG(ERROR) << "Number of tracks = " << tracks.size();
    return false;
  }

  // LOG(INFO) << "Setting up the Camera-to-Point Angle Refinement Problem";

  ceres::Problem::Options problem_options;
  problem_options.loss_function_ownership = ceres::DO_NOT_TAKE_OWNERSHIP;
  problem_ = std::make_unique<ceres::Problem>(problem_options);
  loss_function_ =
      options_.CreateLossFunction(std::sin(DegToRad(options_.angle_thresh)));

  for (auto& [frame_id, frame] : frames) {
    frame.rig_from_world.translation = frame.Center();
  }

  // Add the point to camera constraints to the problem.
  AddPointToCameraConstraints(cameras, images, tracks, frames, rigs);

  if (options_.regularize_trajectory) {
    AddTrajectoryRegularizationConstraints(view_graph, images, frames);
  }

  AddCamerasAndPointsToParameterGroups(tracks, frames, rigs);

  // Parameterize the variables, set image poses / tracks / scales to be
  // constant if desired
  ParameterizeVariables(tracks, frames, rigs);

  // LOG(INFO) << "Solving the Angle Refinement Problem";

  ceres::Solver::Summary summary;
  options_.solver_options.minimizer_progress_to_stdout = VLOG_IS_ON(2);
  if (options_.adaptive_termination) {
    options_.solver_options.callbacks.emplace_back(
        new PoseTerminationChecker(view_graph, images, frames, rigs));
    options_.solver_options.update_state_every_iteration = true;
  }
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

void MultiPositionRefiner::AddTrajectoryRegularizationConstraints(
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

void MultiPositionRefiner::AddPointToCameraConstraints(
    std::unordered_map<camera_t, Camera>& cameras,
    std::unordered_map<image_t, Image>& images,
    std::unordered_map<track_t, Track>& tracks,
    std::unordered_map<frame_t, Frame>& frames,
    std::unordered_map<rig_t, Rig>& rigs) {
  // Find the tracks that are relevant to the current set of cameras
  if (loss_function_ptcam_uncalibrated_ == nullptr) {
    loss_function_ptcam_uncalibrated_ = std::make_shared<ceres::ScaledLoss>(
        loss_function_.get(), 0.5, ceres::DO_NOT_TAKE_OWNERSHIP);
  }

  loss_function_ptcam_calibrated_ = loss_function_;

  for (auto& [track_id, track] : tracks) {
    if (track.observations.size() < options_.min_num_view_per_track) continue;
    std::vector<Observation> observation_new;
    observation_new.reserve(track.observations.size());
    for (const auto& observation : track.observations) {
      auto it = images.find(observation.first);
      if (it == images.end()) continue;
      const Image& image = it->second;
      if (!image.is_registered || (image.cam_from_world * track.xyz)(2) < 1e-3)
        continue;
      if (image.features_undist[observation.second].array().isNaN().any())
        continue;
      observation_new.emplace_back(observation);
    }
    if (observation_new.size() != track.observations.size()) {
      track.observations.swap(observation_new);
    }
    if (track.observations.size() < options_.min_num_view_per_track) continue;
    AddTrackToProblem(cameras, images, track, frames, rigs);
  }
}

void MultiPositionRefiner::AddTrackToProblem(
    std::unordered_map<camera_t, Camera>& cameras,
    std::unordered_map<image_t, Image>& images,
    Track& track,
    std::unordered_map<frame_t, Frame>& frames,
    std::unordered_map<rig_t, Rig>& rigs) {
  // For each view in the track add the point to camera correspondences.
  for (const auto& [image_id, feature_id] : track.observations) {
    Image& image = images.at(image_id);
    frame_t frame_id = image.frame_id;
    rig_t rig_id = image.rig_id;
    camera_t camera_id = image.camera_id;

    const Eigen::Vector3d translation_obs =
        (image.cam_from_world.rotation.inverse() *
         image.features_undist.at(feature_id))
            .normalized();

    ceres::CostFunction* cost_function = C2PMulti1DSfMError::Create(
        translation_obs, image.cam_from_world.rotation.inverse());

    // For calibrated and uncalibrated cameras, use different loss functions
    // Down weight the uncalibrated cameras
    (cameras[camera_id].has_prior_focal_length)
        ? problem_->AddResidualBlock(
              cost_function,
              loss_function_ptcam_calibrated_.get(),
              frames.at(frame_id).rig_from_world.translation.data(),
              track.xyz.data(),
              rigs.at(rig_id).cam_from_rigs.at(camera_id).translation.data())
        : problem_->AddResidualBlock(
              cost_function,
              loss_function_ptcam_uncalibrated_.get(),
              frames.at(frame_id).rig_from_world.translation.data(),
              track.xyz.data(),
              rigs.at(rig_id).cam_from_rigs.at(camera_id).translation.data());
  }
}

void MultiPositionRefiner::AddCamerasAndPointsToParameterGroups(
    std::unordered_map<track_t, Track>& tracks,
    std::unordered_map<frame_t, Frame>& frames,
    std::unordered_map<rig_t, Rig>& rigs) {
  // Create a custom ordering for Schur-based problems.
  options_.solver_options.linear_solver_ordering.reset(
      new ceres::ParameterBlockOrdering);
  ceres::ParameterBlockOrdering* parameter_ordering =
      options_.solver_options.linear_solver_ordering.get();

  for (auto& [track_id, track] : tracks) {
    if (problem_->HasParameterBlock(track.xyz.data()))
      parameter_ordering->AddElementToGroup(track.xyz.data(), 0);
  }

  for (auto& [frame_id, frame] : frames) {
    if (problem_->HasParameterBlock(frame.rig_from_world.translation.data())) {
      parameter_ordering->AddElementToGroup(
          frame.rig_from_world.translation.data(), 1);
    }
  }

  for (auto& [rig_id, rig] : rigs) {
    for (auto& [camera_id, cam_from_rig] : rig.cam_from_rigs) {
      if (problem_->HasParameterBlock(cam_from_rig.translation.data())) {
        parameter_ordering->AddElementToGroup(cam_from_rig.translation.data(),
                                              1);
      }
    }
  }
}

void MultiPositionRefiner::ParameterizeVariables(
    std::unordered_map<track_t, Track>& tracks,
    std::unordered_map<frame_t, Frame>& frames,
    std::unordered_map<rig_t, Rig>& rigs) {
  // For the global positioning, do not set any camera to be constant for
  // easier convergence

  // If do not optimize the positions, set the camera positions to be constant
  if (!options_.optimize_positions) {
    for (auto& [frame_id, frame] : frames)
      if (problem_->HasParameterBlock(frame.rig_from_world.translation.data()))
        problem_->SetParameterBlockConstant(
            frame.rig_from_world.translation.data());
  }

  // If do not optimize the 3D points, set the 3D points to be constant
  if (!options_.optimize_points) {
    for (auto& [track_id, track] : tracks) {
      if (problem_->HasParameterBlock(track.xyz.data())) {
        problem_->SetParameterBlockConstant(track.xyz.data());
      }
    }
  }

  // fix the translation of reference camera in rig to be constant
  for (auto& [rig_id, rig] : rigs) {
    for (auto& [camera_id, cam_from_rig] : rig.cam_from_rigs) {
      if (problem_->HasParameterBlock(cam_from_rig.translation.data())) {
        if (camera_id == rig.ref_camera_id || !options_.optimize_positions ||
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
  options_.solver_options.linear_solver_type = ceres::SPARSE_SCHUR;
  options_.solver_options.preconditioner_type = ceres::CLUSTER_TRIDIAGONAL;
}

}  // namespace MGSfM