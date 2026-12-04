#include "multi_global_rotation_averaging.h"

#include "glomap/estimators/global_rotation_averagingV2.h"
#include "glomap/math/l1_solver.h"
#include "glomap/math/rigid3d.h"
#include "glomap/math/tree.h"

#include <iostream>
#include <queue>

#include "colmap/math/math.h"

namespace MGSfM {
using namespace glomap;
void MultiRotationEstimator::InitializeFrameRotations(
    const ViewGraph& view_graph,
    std::unordered_map<image_t, Image>& images,
    std::unordered_map<frame_t, Frame>& frames,
    const std::unordered_map<rig_t, Rig>& rigs) {
  std::vector<FramePairInfo> all_frame_pairs;
  all_frame_pairs.reserve(view_graph.image_pairs.size());

  // collect all frame pairs
  for (const auto& [pair_id, image_pair] : view_graph.image_pairs) {
    if (!image_pair.is_valid) continue;
    const auto& image1 = images.at(image_pair.image_id1);
    const auto& image2 = images.at(image_pair.image_id2);

    frame_t frame_id1 = image1.frame_id, frame_id2 = image2.frame_id;
    if (frame_id1 == frame_id2) continue;

    rig_t rig_id1 = image1.rig_id, rig_id2 = image2.rig_id;
    camera_t camera_id1 = image1.camera_id, camera_id2 = image2.camera_id;

    Eigen::Quaterniond rel_rig_rotation =
        (rigs.at(rig_id2).cam_from_rigs.at(camera_id2).rotation.conjugate() *
         image_pair.cam2_from_cam1.rotation *
         rigs.at(rig_id1).cam_from_rigs.at(camera_id1).rotation)
            .normalized();

    all_frame_pairs.emplace_back(FramePairInfo(pair_id,
                                               frame_id1,
                                               frame_id2,
                                               image_pair.inliers.size(),
                                               rel_rig_rotation));
  }
  // keep the frame pairs with the largest number of inliers
  {
    std::unordered_map<FrameIdPair, std::vector<FramePairInfo>> frame_pairs_map;

    for (const auto& pair : all_frame_pairs) {
      FrameIdPair frame_id_pair;
      if (pair.frame_id1 < pair.frame_id2) {
        frame_id_pair = std::make_pair(pair.frame_id1, pair.frame_id2);
        frame_pairs_map[frame_id_pair].emplace_back(pair);
      } else {
        frame_id_pair = std::make_pair(pair.frame_id2, pair.frame_id1);
        auto new_pair = pair;
        new_pair.frame_id1 = pair.frame_id2;
        new_pair.frame_id2 = pair.frame_id1;
        new_pair.rel_rig_rotation = pair.rel_rig_rotation.conjugate();
        frame_pairs_map[frame_id_pair].emplace_back(new_pair);
      }
    }

    // Compute the median relative rotation and the number of inlier matches
    // by considering relative rotations with angular errors less than 5
    // degrees.
    std::vector<FramePairInfo> median_frame_pairs;
    median_frame_pairs.reserve(frame_pairs_map.size());

    for (const auto& [frame_id_pair, pair_infos] : frame_pairs_map) {
      const size_t pair_infos_num = pair_infos.size();
      std::vector<Eigen::Quaterniond> rotations;
      rotations.reserve(pair_infos_num);
      int max_index = 0;
      int max_num_inliers = pair_infos.at(0).num_inliers;
      for (int i = 0; i < pair_infos_num; ++i) {
        auto& pair_info = pair_infos.at(i);
        rotations.emplace_back(pair_info.rel_rig_rotation);
        if (pair_info.num_inliers > max_num_inliers) {
          max_index = i;
          max_num_inliers = pair_info.num_inliers;
        }
      }
      std::vector<double> angle_errors;
      Eigen::Quaterniond median_rotation =
          MedianRotations(rotations, angle_errors);
      uint32_t all_inlier_number = 0;
      if (angle_errors.size() == pair_infos_num)
        for (int i = 0; i < pair_infos_num; i++) {
          if (angle_errors.at(i) < DegToRad(5.0))
            all_inlier_number += pair_infos.at(i).num_inliers;
        }
      else
        median_rotation = pair_infos.at(max_index).rel_rig_rotation;
      auto frame_pair_info = pair_infos.front();
      frame_pair_info.pair_id = -1;
      frame_pair_info.rel_rig_rotation = median_rotation;
      frame_pair_info.num_inliers = all_inlier_number;
      median_frame_pairs.emplace_back(frame_pair_info);
    }
    all_frame_pairs.swap(median_frame_pairs);
  }
  {
    std::unordered_map<FrameIdPair, uint32_t> frame_pair_indices;
    uint32_t frame_pair_size = all_frame_pairs.size();
    for (int i = 0; i < frame_pair_size; i++) {
      const auto& frame_pair = all_frame_pairs.at(i);
      CHECK_LT(frame_pair.frame_id1, frame_pair.frame_id2);
      const FrameIdPair frame_id_pair =
          std::make_pair(frame_pair.frame_id1, frame_pair.frame_id2);
      frame_pair_indices[frame_id_pair] = i;
    }

    // Here, we assume that largest connected component is already retrieved,
    // so we do not need to do that again compute maximum spanning tree.
    std::unordered_map<frame_t, frame_t> parents;
    frame_t root = FrameMaximumSpanningTree(frames, parents, all_frame_pairs);

    // Iterate through the tree to initialize the rotation
    // Establish child info
    std::unordered_map<frame_t, std::vector<frame_t>> children;
    for (const auto& [frame_id, frame] : frames) {
      if (!frame.is_registered) continue;
      children.insert(std::make_pair(frame_id, std::vector<frame_t>()));
    }
    for (auto& [child, parent] : parents) {
      if (root == child) continue;
      children[parent].emplace_back(child);
    }

    std::queue<frame_t> indexes;
    indexes.push(root);

    while (!indexes.empty()) {
      frame_t curr = indexes.front();
      indexes.pop();

      // Add all children into the tree
      for (auto& child : children[curr]) indexes.push(child);
      // If it is root, then fix it to be the original estimation
      if (curr == root) continue;
      FrameIdPair frame_id_pair = curr < parents[curr]
                                      ? std::make_pair(curr, parents[curr])
                                      : std::make_pair(parents[curr], curr);
      const auto& frame_pair =
          all_frame_pairs.at(frame_pair_indices.at(frame_id_pair));
      // Directly use the relative pose for estimation rotation
      if (frame_pair.frame_id1 == curr) {
        // 1_R_w = 2_R_1^T * 2_R_w
        frames.at(curr).rig_from_world.rotation =
            (frame_pair.rel_rig_rotation.conjugate() *
             frames.at(parents[curr]).rig_from_world.rotation)
                .normalized();
      } else {
        // 2_R_w = 2_R_1 * 1_R_w
        frames.at(curr).rig_from_world.rotation =
            (frame_pair.rel_rig_rotation *
             frames.at(parents[curr]).rig_from_world.rotation)
                .normalized();
      }
    }
  }
}
bool MultiRotationEstimator::EstimateRotations(
    const ViewGraph& view_graph,
    std::unordered_map<image_t, Image>& images,
    std::unordered_map<frame_t, Frame>& frames,
    const std::unordered_map<rig_t, Rig>& rigs) {
  std::vector<FramePairInfo> all_frame_pairs;
  all_frame_pairs.reserve(view_graph.image_pairs.size());

  for (const auto& [pair_id, image_pair] : view_graph.image_pairs) {
    if (!image_pair.is_valid) continue;
    const auto& image1 = images.at(image_pair.image_id1);
    const auto& image2 = images.at(image_pair.image_id2);

    frame_t frame_id1 = image1.frame_id, frame_id2 = image2.frame_id;
    if (frame_id1 == frame_id2) continue;

    rig_t rig_id1 = image1.rig_id, rig_id2 = image2.rig_id;
    camera_t camera_id1 = image1.camera_id, camera_id2 = image2.camera_id;

    Eigen::Quaterniond rel_rig_rotation =
        (rigs.at(rig_id2).cam_from_rigs.at(camera_id2).rotation.conjugate() *
         image_pair.cam2_from_cam1.rotation *
         rigs.at(rig_id1).cam_from_rigs.at(camera_id1).rotation)
            .normalized();

    all_frame_pairs.emplace_back(FramePairInfo(pair_id,
                                               frame_id1,
                                               frame_id2,
                                               image_pair.inliers.size(),
                                               rel_rig_rotation));
  }

  // Initialize the rotation from maximum spanning tree
  if (!options_.skip_initialization) {
    // Cauculate all relative rotations between reference cameras
    std::unordered_map<FrameIdPair, std::vector<FramePairInfo>> frame_pairs_map;

    for (const auto& pair : all_frame_pairs) {
      FrameIdPair frame_id_pair;
      if (pair.frame_id1 < pair.frame_id2) {
        frame_id_pair = std::make_pair(pair.frame_id1, pair.frame_id2);
        frame_pairs_map[frame_id_pair].emplace_back(pair);
      } else {
        frame_id_pair = std::make_pair(pair.frame_id2, pair.frame_id1);
        auto new_pair = pair;
        new_pair.frame_id1 = pair.frame_id2;
        new_pair.frame_id2 = pair.frame_id1;
        new_pair.rel_rig_rotation = pair.rel_rig_rotation.conjugate();
        frame_pairs_map[frame_id_pair].emplace_back(new_pair);
      }
    }

    // Compute the median relative rotation and the number of inlier matches by
    // considering relative rotations with angular errors less than 5 degrees.
    std::vector<FramePairInfo> median_frame_pairs;
    median_frame_pairs.reserve(frame_pairs_map.size());

    for (const auto& [frame_id_pair, pair_infos] : frame_pairs_map) {
      const size_t pair_infos_num = pair_infos.size();
      std::vector<Eigen::Quaterniond> rotations;
      rotations.reserve(pair_infos_num);
      int max_index = 0;
      int max_num_inliers = pair_infos.at(0).num_inliers;
      for (int i = 0; i < pair_infos_num; ++i) {
        auto& pair_info = pair_infos.at(i);
        rotations.emplace_back(pair_info.rel_rig_rotation);
        if (pair_info.num_inliers > max_num_inliers) {
          max_index = i;
          max_num_inliers = pair_info.num_inliers;
        }
      }
      std::vector<double> angle_errors;
      Eigen::Quaterniond median_rotation =
          MedianRotations(rotations, angle_errors);
      uint32_t all_inlier_number = 0;
      if (angle_errors.size() == pair_infos_num)
        for (int i = 0; i < pair_infos_num; i++) {
          if (angle_errors.at(i) < DegToRad(5.0))
            all_inlier_number += pair_infos.at(i).num_inliers;
        }
      else
        median_rotation = pair_infos.at(max_index).rel_rig_rotation;
      auto frame_pair_info = pair_infos.front();
      frame_pair_info.pair_id = -1;
      frame_pair_info.rel_rig_rotation = median_rotation;
      frame_pair_info.num_inliers = all_inlier_number;
      median_frame_pairs.emplace_back(frame_pair_info);
    }

    // Initialize the global rotations of reference images
    InitializeFromFrameMaximumSpanningTree(frames, median_frame_pairs);

    // Filter relative rotations with angular error larger than 15 degrees
    std::vector<FramePairInfo> new_frame_pairs;
    new_frame_pairs.reserve(all_frame_pairs.size());
    for (const auto& frame_pair : all_frame_pairs) {
      Eigen::Quaterniond residual_rotation =
          frame_pair.rel_rig_rotation *
          frames.at(frame_pair.frame_id1).rig_from_world.rotation *
          frames.at(frame_pair.frame_id2).rig_from_world.rotation.conjugate();

      double cos_r = (residual_rotation.toRotationMatrix().trace() - 1) / 2;
      double angle = RadToDeg(std::acos(std::min(std::max(cos_r, -1.), 1.)));
      if (angle > 15.0) continue;
      new_frame_pairs.emplace_back(frame_pair);
    }
    all_frame_pairs.swap(new_frame_pairs);
  }

  if (false) {
    std::vector<std::tuple<image_t, image_t, Eigen::Quaterniond>>
        relative_rotations;
    relative_rotations.reserve(view_graph.num_pairs);
    for (const auto& frame_pair : all_frame_pairs) {
      relative_rotations.emplace_back(frame_pair.frame_id1,
                                      frame_pair.frame_id2,
                                      frame_pair.rel_rig_rotation);
    }

    std::unordered_map<image_t, Eigen::Quaterniond*> global_rotations;
    global_rotations.reserve(images.size());
    for (auto& [frame_id, frame] : frames) {
      if (!frame.is_registered) continue;
      global_rotations.emplace(frame_id, &frame.rig_from_world.rotation);
    }
    RotationEstimatorV2 ra_engine2(RotationEstimatorOptionsV2{});

    if (!ra_engine2.EstimateRotations(relative_rotations, global_rotations)) {
      return false;
    }
    // Convert the final results
    for (auto& [frame_id, frame] : frames) {
      if (!frame.is_registered) continue;
      for (const auto image_id : frame.image_ids) {
        auto& image = images.at(image_id);
        image.cam_from_world.rotation =
            (rigs.at(frame.rig_id).cam_from_rigs.at(image.camera_id).rotation *
             frame.rig_from_world.rotation)
                .normalized();
      }
    }
  } else {
    // Set up the linear system
    SetupLinearSystem(frames, all_frame_pairs);

    // Solve the linear system for L1 norm optimization
    if (options_.max_num_l1_iterations > 0) {
      if (!SolveL1Regression(frames, all_frame_pairs)) {
        return false;
      }
    }

    // Solve the linear system for IRLS optimization
    if (options_.max_num_irls_iterations > 0) {
      if (!SolveIRLS(frames, all_frame_pairs)) {
        return false;
      }
    }
    // Convert the final results
    for (auto& [frame_id, frame] : frames) {
      if (!frame.is_registered) continue;
      frame.rig_from_world.rotation =
          Eigen::Quaterniond(AngleAxisToRotation(rotation_estimated_.segment(
                                 frame_id_to_idx_.at(frame_id), 3)))
              .normalized();
      for (const auto image_id : frame.image_ids) {
        auto& image = images.at(image_id);
        image.cam_from_world.rotation =
            (rigs.at(frame.rig_id).cam_from_rigs.at(image.camera_id).rotation *
             frame.rig_from_world.rotation)
                .normalized();
      }
    }
  }

  return true;
}

void MultiRotationEstimator::InitializeFromFrameMaximumSpanningTree(
    std::unordered_map<frame_t, Frame>& frames,
    const std::vector<FramePairInfo>& median_frame_pairs) {
  std::unordered_map<FrameIdPair, uint32_t> frame_pair_indices;
  uint32_t frame_pair_size = median_frame_pairs.size();
  for (int i = 0; i < frame_pair_size; i++) {
    const auto& frame_pair = median_frame_pairs.at(i);
    CHECK_LT(frame_pair.frame_id1, frame_pair.frame_id2);
    const FrameIdPair frame_id_pair =
        std::make_pair(frame_pair.frame_id1, frame_pair.frame_id2);
    frame_pair_indices[frame_id_pair] = i;
  }

  // Here, we assume that largest connected component is already retrieved, so
  // we do not need to do that again compute maximum spanning tree.
  std::unordered_map<frame_t, frame_t> parents;
  frame_t root = FrameMaximumSpanningTree(frames, parents, median_frame_pairs);

  // Iterate through the tree to initialize the rotation
  // Establish child info
  std::unordered_map<frame_t, std::vector<frame_t>> children;
  for (const auto& [frame_id, frame] : frames) {
    if (!frame.is_registered) continue;
    children.insert(std::make_pair(frame_id, std::vector<frame_t>()));
  }
  for (auto& [child, parent] : parents) {
    if (root == child) continue;
    children[parent].emplace_back(child);
  }

  std::queue<frame_t> indexes;
  indexes.push(root);

  while (!indexes.empty()) {
    frame_t curr = indexes.front();
    indexes.pop();

    // Add all children into the tree
    for (auto& child : children[curr]) indexes.push(child);
    // If it is root, then fix it to be the original estimation
    if (curr == root) continue;
    FrameIdPair frame_id_pair = curr < parents[curr]
                                    ? std::make_pair(curr, parents[curr])
                                    : std::make_pair(parents[curr], curr);
    const auto& frame_pair =
        median_frame_pairs.at(frame_pair_indices.at(frame_id_pair));
    // Directly use the relative pose for estimation rotation
    if (frame_pair.frame_id1 == curr) {
      // 1_R_w = 2_R_1^T * 2_R_w
      frames.at(curr).rig_from_world.rotation =
          (frame_pair.rel_rig_rotation.conjugate() *
           frames.at(parents[curr]).rig_from_world.rotation)
              .normalized();
    } else {
      // 2_R_w = 2_R_1 * 1_R_w
      frames.at(curr).rig_from_world.rotation =
          (frame_pair.rel_rig_rotation *
           frames.at(parents[curr]).rig_from_world.rotation)
              .normalized();
    }
  }
}

void MultiRotationEstimator::SetupLinearSystem(
    const std::unordered_map<frame_t, Frame>& frames,
    const std::vector<FramePairInfo>& all_frame_pairs) {
  // Clear all the structures
  sparse_matrix_.resize(0, 0);
  tangent_space_step_.resize(0);
  tangent_space_residual_.resize(0);
  rotation_estimated_.resize(0);
  frame_id_to_idx_.clear();

  // Initialize the structures for estimated rotation
  frame_id_to_idx_.reserve(frames.size());
  // allocate more memory than needed
  rotation_estimated_.resize(3 * frames.size());
  frame_t num_dof = 0;
  for (const auto& [frame_id, frame] : frames) {
    if (!frame.is_registered) continue;
    frame_id_to_idx_[frame_id] = num_dof;

    rotation_estimated_.segment(num_dof, 3) =
        Rigid3dToAngleAxis(frame.rig_from_world);
    num_dof += 3;
  }

  // If no cameras are set to be fixed, then take the first camera
  if (fixed_camera_id_ == -1) {
    for (const auto& [frame_id, frame] : frames) {
      if (!frame.is_registered) continue;
      fixed_camera_id_ = frame_id;
      fixed_camera_rotation_ = Rigid3dToAngleAxis(frame.rig_from_world);
      break;
    }
  } else
    fixed_camera_rotation_ =
        Rigid3dToAngleAxis(frames.at(fixed_camera_id_).rig_from_world);

  rotation_estimated_.conservativeResize(num_dof);

  std::vector<Eigen::Triplet<double>> coeffs;
  coeffs.reserve(all_frame_pairs.size() * 6 + 3);

  // Establish linear systems
  size_t curr_pos = 0;
  for (const auto& frame_pair : all_frame_pairs) {
    int vector_idx1 = frame_id_to_idx_.at(frame_pair.frame_id1);
    int vector_idx2 = frame_id_to_idx_.at(frame_pair.frame_id2);

    for (int i = 0; i < 3; i++) {
      coeffs.emplace_back(
          Eigen::Triplet<double>(curr_pos + i, vector_idx1 + i, -1));
      coeffs.emplace_back(
          Eigen::Triplet<double>(curr_pos + i, vector_idx2 + i, 1));
    }
    curr_pos += 3;
  }

  // Set some cameras to be fixed
  for (int i = 0; i < 3; i++) {
    coeffs.emplace_back(Eigen::Triplet<double>(
        curr_pos + i, frame_id_to_idx_.at(fixed_camera_id_) + i, 1));
  }
  curr_pos += 3;

  sparse_matrix_.resize(curr_pos, num_dof);
  sparse_matrix_.setFromTriplets(coeffs.begin(), coeffs.end());

  // Initialize x and b
  tangent_space_step_.resize(num_dof);
  tangent_space_residual_.resize(curr_pos);
}

bool MultiRotationEstimator::SolveL1Regression(
    std::unordered_map<frame_t, Frame>& frames,
    const std::vector<FramePairInfo>& all_frame_pairs) {
  L1SolverOptions opt_l1_solver;
  opt_l1_solver.max_num_iterations = 10;

  L1Solver<Eigen::SparseMatrix<double>> l1_solver(opt_l1_solver,
                                                  sparse_matrix_);
  double last_norm = 0;
  double curr_norm = 0;

  ComputeResiduals(all_frame_pairs);
  VLOG(2) << "ComputeResiduals done";

  int iteration = 0;
  for (iteration = 0; iteration < options_.max_num_l1_iterations; iteration++) {
    VLOG(2) << "L1 ADMM iteration: " << iteration;

    last_norm = curr_norm;
    // use the current residual as b (Ax - b)

    tangent_space_step_.setZero();
    l1_solver.Solve(tangent_space_residual_, &tangent_space_step_);
    if (tangent_space_step_.array().isNaN().any()) {
      LOG(ERROR) << "nan error";
      iteration++;
      return false;
    }

    if (VLOG_IS_ON(2))
      LOG(INFO) << "residual:"
                << (sparse_matrix_ * tangent_space_step_ -
                    tangent_space_residual_)
                       .array()
                       .abs()
                       .sum();

    curr_norm = tangent_space_step_.norm();
    UpdateGlobalRotations(frames);
    ComputeResiduals(all_frame_pairs);

    // Check the residual. If it is small, stop
    // TODO: strange bug for the L1 solver: update norm state constant
    if (ComputeAverageStepSize(frames) <
            options_.l1_step_convergence_threshold ||
        std::abs(last_norm - curr_norm) < EPS) {
      if (std::abs(last_norm - curr_norm) < EPS)
        LOG(INFO) << "std::abs(last_norm - curr_norm) < EPS";
      iteration++;
      break;
    }
    opt_l1_solver.max_num_iterations =
        std::min(opt_l1_solver.max_num_iterations * 2, 100);
  }
  VLOG(2) << "L1 ADMM total iteration: " << iteration;
  return true;
}

bool MultiRotationEstimator::SolveIRLS(
    std::unordered_map<frame_t, Frame>& frames,
    const std::vector<FramePairInfo>& all_frame_pairs) {
  // TODO: Determine what is the best solver for this part
  Eigen::CholmodSupernodalLLT<Eigen::SparseMatrix<double>> llt;

  // weight_matrix.setIdentity();
  // sparse_matrix_ = A_ori;

  llt.analyzePattern(sparse_matrix_.transpose() * sparse_matrix_);

  const double sigma = DegToRad(options_.irls_loss_parameter_sigma);
  VLOG(2) << "sigma: " << options_.irls_loss_parameter_sigma;

  Eigen::ArrayXd weights_irls(sparse_matrix_.rows());
  Eigen::SparseMatrix<double> at_weight;

  weights_irls.segment(sparse_matrix_.rows() - 3, 3).setConstant(1);

  ComputeResiduals(all_frame_pairs);
  int iteration = 0;
  for (iteration = 0; iteration < options_.max_num_irls_iterations;
       iteration++) {
    VLOG(2) << "IRLS iteration: " << iteration;

    // Compute the weights for IRLS
    int curr_pos = 0;
    for (const auto& frame_pair : all_frame_pairs) {
      double err_squared = 0;
      double w = 0;
      err_squared = tangent_space_residual_.segment(curr_pos, 3).squaredNorm();

      // Compute the weight
      if (options_.weight_type ==
          MultiRotationEstimatorOptions::GEMAN_MCCLURE) {
        double tmp = err_squared + sigma * sigma;
        w = sigma * sigma / (tmp * tmp);
      } else if (options_.weight_type ==
                 MultiRotationEstimatorOptions::HALF_NORM) {
        w = std::min(std::pow(err_squared, (0.5 - 2) / 2), 1e8);
      }

      if (std::isnan(w)) {
        LOG(ERROR) << "nan weight!";
        return false;
      }

      weights_irls.segment(curr_pos, 3).setConstant(w);
      curr_pos += 3;
    }

    // Update the factorization for the weighted values.
    at_weight = sparse_matrix_.transpose() * weights_irls.matrix().asDiagonal();

    llt.factorize(at_weight * sparse_matrix_);

    // Solve the least squares problem..
    tangent_space_step_.setZero();
    tangent_space_step_ = llt.solve(at_weight * tangent_space_residual_);
    UpdateGlobalRotations(frames);
    ComputeResiduals(all_frame_pairs);

    // Check the residual. If it is small, stop
    if (ComputeAverageStepSize(frames) <
        options_.irls_step_convergence_threshold) {
      iteration++;
      break;
    }
  }
  VLOG(2) << "IRLS total iteration: " << iteration;

  return true;
}

void MultiRotationEstimator::UpdateGlobalRotations(
    std::unordered_map<frame_t, Frame>& frames) {
  for (const auto& [frame_id, frame] : frames) {
    if (!frame.is_registered) continue;
    frame_t vector_idx = frame_id_to_idx_.at(frame_id);

    Eigen::Matrix3d R_ori =
        AngleAxisToRotation(rotation_estimated_.segment(vector_idx, 3));

    rotation_estimated_.segment(vector_idx, 3) = RotationToAngleAxis(
        R_ori *
        AngleAxisToRotation(-tangent_space_step_.segment(vector_idx, 3)));
  }
}

void MultiRotationEstimator::ComputeResiduals(
    const std::vector<FramePairInfo>& all_frame_pairs) {
  int curr_pos = 0;
  for (const auto& frame_pair : all_frame_pairs) {
    frame_t idx1 = frame_id_to_idx_.at(frame_pair.frame_id1);
    frame_t idx2 = frame_id_to_idx_.at(frame_pair.frame_id2);

    Eigen::Matrix3d R_1 =
        AngleAxisToRotation(rotation_estimated_.segment(idx1, 3));

    Eigen::Matrix3d R_2 =
        AngleAxisToRotation(rotation_estimated_.segment(idx2, 3));

    tangent_space_residual_.segment(curr_pos, 3) = -RotationToAngleAxis(
        R_2.transpose() * frame_pair.rel_rig_rotation.toRotationMatrix() * R_1);

    curr_pos += 3;
  }

  tangent_space_residual_.segment(tangent_space_residual_.size() - 3, 3) =
      RotationToAngleAxis(
          AngleAxisToRotation(fixed_camera_rotation_).transpose() *
          AngleAxisToRotation(rotation_estimated_.segment(
              frame_id_to_idx_.at(fixed_camera_id_), 3)));
}

double MultiRotationEstimator::ComputeAverageStepSize(
    const std::unordered_map<frame_t, Frame>& frames) {
  double total_update = 0;
  for (const auto& [frame_id, frame] : frames) {
    if (!frame.is_registered) continue;
    total_update +=
        tangent_space_step_.segment(frame_id_to_idx_.at(frame_id), 3).norm();
  }
  return total_update / frame_id_to_idx_.size();
}

}  // namespace MGSfM