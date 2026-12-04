#include "multi_global_rotation_averagingV2.h"

#include "glomap/math/l1_solver.h"
#include "glomap/math/rigid3d.h"
#include "glomap/math/tree.h"

#include <iostream>
#include <queue>

#include "colmap/math/math.h"
#include "multi_global_rotation_averaging.h"

namespace MGSfM {
using namespace glomap;
bool MultiRotationEstimatorV2::EstimateRotations(
    ViewGraph& view_graph,
    std::unordered_map<image_t, Image>& images,
    std::unordered_map<frame_t, Frame>& frames,
    std::unordered_map<rig_t, Rig>& rigs) {
  // Initialize internal camera rotations
  if (!options_.skip_internal_initialization) {
    auto single_view_graph = view_graph;
    single_view_graph.KeepLargestConnectedComponents(images);
    InitializeFromMaximumSpanningTree(single_view_graph, images);
    std::unordered_map<frame_t,
                       std::unordered_map<camera_t, Eigen::Quaterniond>>
        frame_rotations;
    for (const auto& [frame_id, frame] : frames) {
      for (const auto image_id : frame.image_ids) {
        const auto& image = images.at(image_id);
        if (!image.is_registered) continue;
        frame_rotations[frame_id][image.camera_id] =
            image.cam_from_world.rotation;
      }
    }
    // @todo If not all images are available for most timestamps, multiple
    // rotation averaging is necessary.
    std::unordered_map<camera_t, std::vector<Eigen::Quaterniond>> rig_rotations;
    std::unordered_map<camera_t, rig_t> camera_rig_map;
    for (const auto& [frame_id, rotations] : frame_rotations) {
      const auto& frame = frames.at(frame_id);
      const auto& rig = rigs.at(frame.rig_id);
      const auto it = rotations.find(rig.ref_camera_id);
      if (it == rotations.end()) continue;
      const auto& base_rotation = it->second;
      for (const auto& [camera_id, rotation] : rotations) {
        if (camera_id == rig.ref_camera_id) continue;
        rig_rotations[camera_id].emplace_back(
            (rotation * base_rotation.conjugate()).normalized());
        camera_rig_map[camera_id] = frame.rig_id;
      }
    }
    std::vector<double> angle_errors;
    for (const auto& [camera_id, rotations] : rig_rotations) {
      auto& rig = rigs.at(camera_rig_map.at(camera_id));
      if (camera_id == rig.ref_camera_id) continue;
      rig.cam_from_rigs.at(camera_id).rotation =
          MultiRotationEstimator::MedianRotations(rotations, angle_errors) *
          rig.cam_from_rigs.at(rig.ref_camera_id).rotation;
      int all_rotations_num = rotations.size();
      CHECK_EQ(angle_errors.size(), all_rotations_num)
          << "Median internal camera rotation estimation failed !";
    }
    // update connectivity
    view_graph.MultiKeepLargestConnectedComponents(frames, images, rigs);
  }
  // Initialize frame rotations
  {
    MultiRotationEstimator::InitializeFrameRotations(
        view_graph, images, frames, rigs);

    // Update the poses of images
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

    valid_image_pair_ids_.clear();
    valid_image_pair_ids_.reserve(view_graph.image_pairs.size());

    for (auto& [pair_id, image_pair] : view_graph.image_pairs) {
      if (image_pair.is_valid == false) continue;

      const Image& image1 = images.at(image_pair.image_id1);
      const Image& image2 = images.at(image_pair.image_id2);

      if (image1.is_registered == false || image2.is_registered == false) {
        continue;
      }

      Rigid3d pose_calc =
          image2.cam_from_world * Inverse(image1.cam_from_world);

      double angle = CalcAngle(pose_calc, image_pair.cam2_from_cam1);
      if (angle < 50.0) valid_image_pair_ids_.emplace_back(pair_id);
    }
  }

  // Set up the linear system
  Reset(view_graph, images, frames, rigs);

  // Solve the linear system for L1 norm optimization
  if (options_.max_num_l1_iterations > 0) {
    if (!SolveL1Regression(view_graph, images, frames, rigs)) {
      return false;
    }
  }

  // Solve the linear system for IRLS optimization
  if (options_.max_num_irls_iterations > 0) {
    if (!SolveIRLS(view_graph, images, frames, rigs)) {
      return false;
    }
  }
  // Convert the final results
  for (auto& [rig_id, rig] : rigs) {
    for (auto& [camera_id, cam_from_rig] : rig.cam_from_rigs) {
      if (camera_id != rig.ref_camera_id)
        cam_from_rig.rotation =
            Eigen::Quaterniond(AngleAxisToRotation(rotation_estimated_.segment(
                                   camera_id_to_idx_.at(camera_id), 3)))
                .normalized();
    }
  }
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

  return true;
}

void MultiRotationEstimatorV2::InitializeFromMaximumSpanningTree(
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

void MultiRotationEstimatorV2::Reset(
    const ViewGraph& view_graph,
    const std::unordered_map<image_t, Image>& images,
    const std::unordered_map<frame_t, Frame>& frames,
    const std::unordered_map<rig_t, Rig>& rigs) {
  rotation_estimated_.resize(0);
  frame_id_to_idx_.clear();
  camera_id_to_idx_.clear();

  // Initialize the structures for estimated rotation
  frame_id_to_idx_.reserve(frames.size());
  // allocate more memory than needed
  std::vector<Eigen::Vector3d> rotations_tmp;
  rotations_tmp.reserve(frames.size() * 2);

  frame_t num_dof = 0;
  for (const auto& [frame_id, frame] : frames) {
    if (!frame.is_registered) continue;
    frame_id_to_idx_[frame_id] = num_dof;
    rotations_tmp.emplace_back(Rigid3dToAngleAxis(frame.rig_from_world));
    num_dof += 3;
  }

  // If no cameras are set to be fixed, then take the first camera
  if (fixed_frame_id_ == 0) {
    for (const auto& [frame_id, frame] : frames) {
      if (!frame.is_registered) continue;
      fixed_frame_id_ = frame_id;
      fixed_camera_rotation_ = Rigid3dToAngleAxis(frame.rig_from_world);
      break;
    }
  } else {
    fixed_camera_rotation_ =
        Rigid3dToAngleAxis(frames.at(fixed_frame_id_).rig_from_world);
  }

  for (const auto& [rig_id, rig] : rigs) {
    for (const auto& [camera_id, cam_from_rig] : rig.cam_from_rigs) {
      if (camera_id == rig.ref_camera_id) continue;
      camera_id_to_idx_[camera_id] = num_dof;

      rotations_tmp.emplace_back(Rigid3dToAngleAxis(cam_from_rig));
      num_dof += 3;
    }
  }

  CHECK_EQ(num_dof, rotations_tmp.size() * 3);
  rotation_estimated_.resize(num_dof);
  for (size_t i = 0; i < rotations_tmp.size(); ++i) {
    rotation_estimated_.segment<3>(i * 3) = rotations_tmp[i];
  }
}

void MultiRotationEstimatorV2::SetupLinearSystem(
    const ViewGraph& view_graph,
    const std::unordered_map<image_t, Image>& images,
    const std::unordered_map<frame_t, Frame>& frames,
    const std::unordered_map<rig_t, Rig>& rigs) {
  // Clear all the structures
  sparse_matrix_.resize(0, 0);
  tangent_space_step_.resize(0);
  tangent_space_residual_.resize(0);

  std::vector<Eigen::Triplet<double>> coeffs;
  coeffs.reserve(view_graph.num_pairs * 24 + 3);

  // Establish linear systems
  size_t curr_pos = 0;
  for (auto pair_id : valid_image_pair_ids_) {
    const auto& image_pair = view_graph.image_pairs.at(pair_id);
    const auto& image1 = images.at(image_pair.image_id1);
    const auto& image2 = images.at(image_pair.image_id2);
    int frame_idx1 = frame_id_to_idx_.at(image1.frame_id);
    int frame_idx2 = frame_id_to_idx_.at(image2.frame_id);
    for (int i = 0; i < 3; i++) {
      coeffs.emplace_back(
          Eigen::Triplet<double>(curr_pos + i, frame_idx1 + i, -1));
      coeffs.emplace_back(
          Eigen::Triplet<double>(curr_pos + i, frame_idx2 + i, 1));
    }
    auto cam_it1 = camera_id_to_idx_.find(image1.camera_id);
    if (cam_it1 != camera_id_to_idx_.end()) {
      const auto rotation = frames.at(image1.frame_id)
                                .rig_from_world.rotation.conjugate()
                                .toRotationMatrix();

      for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
          coeffs.emplace_back(Eigen::Triplet<double>(
              curr_pos + i, cam_it1->second + j, -rotation(i, j)));
        }
      }
    }

    auto cam_it2 = camera_id_to_idx_.find(image2.camera_id);
    if (cam_it2 != camera_id_to_idx_.end()) {
      const auto rotation = frames.at(image2.frame_id)
                                .rig_from_world.rotation.conjugate()
                                .toRotationMatrix();

      for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
          coeffs.emplace_back(Eigen::Triplet<double>(
              curr_pos + i, cam_it2->second + j, rotation(i, j)));
        }
      }
    }
    curr_pos += 3;
  }

  // Set some cameras to be fixed
  for (int i = 0; i < 3; i++) {
    coeffs.emplace_back(Eigen::Triplet<double>(
        curr_pos + i, frame_id_to_idx_.at(fixed_frame_id_) + i, 1));
  }

  curr_pos += 3;

  frame_t num_dof = rotation_estimated_.size();

  sparse_matrix_.resize(curr_pos, num_dof);
  sparse_matrix_.setFromTriplets(coeffs.begin(), coeffs.end());

  // Initialize x and b
  tangent_space_step_.resize(num_dof);
  tangent_space_residual_.resize(curr_pos);

  ComputeResiduals(view_graph, images, rigs);
}

bool MultiRotationEstimatorV2::SolveL1Regression(
    const ViewGraph& view_graph,
    const std::unordered_map<image_t, Image>& images,
    const std::unordered_map<frame_t, Frame>& frames,
    const std::unordered_map<rig_t, Rig>& rigs) {
  L1SolverOptions opt_l1_solver;
  opt_l1_solver.max_num_iterations = 10;
  double last_norm = 0;
  double curr_norm = 0;

  VLOG(2) << "ComputeResiduals done";

  int iteration = 0;
  for (iteration = 0; iteration < options_.max_num_l1_iterations; iteration++) {
    SetupLinearSystem(view_graph, images, frames, rigs);

    L1Solver<Eigen::SparseMatrix<double>> l1_solver(opt_l1_solver,
                                                    sparse_matrix_);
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
    UpdateGlobalRotations(frames, rigs);

    // Check the residual. If it is small, stop
    // TODO: strange bug for the L1 solver: update norm state constant
    if (ComputeAverageStepSize(frames, rigs) <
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

bool MultiRotationEstimatorV2::SolveIRLS(
    const ViewGraph& view_graph,
    const std::unordered_map<image_t, Image>& images,
    const std::unordered_map<frame_t, Frame>& frames,
    const std::unordered_map<rig_t, Rig>& rigs) {
  // TODO: Determine what is the best solver for this part
  Eigen::CholmodSupernodalLLT<Eigen::SparseMatrix<double>> llt;

  SetupLinearSystem(view_graph, images, frames, rigs);
  llt.analyzePattern(sparse_matrix_.transpose() * sparse_matrix_);

  const double sigma = DegToRad(options_.irls_loss_parameter_sigma);
  VLOG(2) << "sigma: " << options_.irls_loss_parameter_sigma;

  Eigen::ArrayXd weights_irls(sparse_matrix_.rows());
  Eigen::SparseMatrix<double> at_weight;

  weights_irls.segment(sparse_matrix_.rows() - 3, 3).setConstant(1);

  int iteration = 0;
  for (iteration = 0; iteration < options_.max_num_irls_iterations;
       iteration++) {
    if (iteration != 0) SetupLinearSystem(view_graph, images, frames, rigs);
    VLOG(2) << "IRLS iteration: " << iteration;

    // Compute the weights for IRLS
    for (int curr_pos = 0; curr_pos < valid_image_pair_ids_.size() * 3;
         curr_pos += 3) {
      double err_squared = 0;
      double w = 0;
      err_squared = tangent_space_residual_.segment(curr_pos, 3).squaredNorm();

      // Compute the weight
      if (options_.weight_type ==
          MultiRotationEstimatorOptionsV2::GEMAN_MCCLURE) {
        double tmp = err_squared + sigma * sigma;
        w = sigma * sigma / (tmp * tmp);
      } else if (options_.weight_type ==
                 MultiRotationEstimatorOptionsV2::HALF_NORM) {
        w = std::min(std::pow(err_squared, (0.5 - 2) / 2), 1e8);
      }

      if (std::isnan(w)) {
        LOG(ERROR) << "nan weight!";
        return false;
      }

      weights_irls.segment(curr_pos, 3).setConstant(w);
    }

    // Update the factorization for the weighted values.
    at_weight = sparse_matrix_.transpose() * weights_irls.matrix().asDiagonal();

    llt.factorize(at_weight * sparse_matrix_);

    // Solve the least squares problem..
    tangent_space_step_.setZero();
    tangent_space_step_ = llt.solve(at_weight * tangent_space_residual_);
    UpdateGlobalRotations(frames, rigs);

    // Check the residual. If it is small, stop
    if (ComputeAverageStepSize(frames, rigs) <
        options_.irls_step_convergence_threshold) {
      iteration++;
      break;
    }
  }
  VLOG(2) << "IRLS total iteration: " << iteration;

  return true;
}

void MultiRotationEstimatorV2::UpdateGlobalRotations(
    const std::unordered_map<frame_t, Frame>& frames,
    const std::unordered_map<rig_t, Rig>& rigs) {
  for (const auto& [frame_id, frame] : frames) {
    if (!frame.is_registered) continue;
    frame_t frame_idx = frame_id_to_idx_.at(frame_id);

    Eigen::Matrix3d R_ori =
        AngleAxisToRotation(rotation_estimated_.segment(frame_idx, 3));

    rotation_estimated_.segment(frame_idx, 3) = RotationToAngleAxis(
        R_ori * AngleAxisToRotation(tangent_space_step_.segment(frame_idx, 3)));
  }
  for (const auto& [rig_id, rig] : rigs) {
    for (const auto& [camera_id, cam_from_rig] : rig.cam_from_rigs) {
      if (camera_id == rig.ref_camera_id) continue;
      frame_t camera_idx = camera_id_to_idx_.at(camera_id);

      Eigen::Matrix3d R_ori =
          AngleAxisToRotation(rotation_estimated_.segment(camera_idx, 3));

      rotation_estimated_.segment(camera_idx, 3) = RotationToAngleAxis(
          R_ori *
          AngleAxisToRotation(tangent_space_step_.segment(camera_idx, 3)));
    }
  }
}

void MultiRotationEstimatorV2::ComputeResiduals(
    const ViewGraph& view_graph,
    const std::unordered_map<image_t, Image>& images,
    const std::unordered_map<rig_t, Rig>& rigs) {
  int curr_pos = 0;
  for (auto pair_id : valid_image_pair_ids_) {
    const auto& image_pair = view_graph.image_pairs.at(pair_id);
    const auto& image1 = images.at(image_pair.image_id1);
    const auto& image2 = images.at(image_pair.image_id2);
    int frame_idx1 = frame_id_to_idx_.at(image1.frame_id);
    int frame_idx2 = frame_id_to_idx_.at(image2.frame_id);

    Eigen::Matrix3d Rg_1 =
        AngleAxisToRotation(rotation_estimated_.segment(frame_idx1, 3));

    Eigen::Matrix3d Rg_2 =
        AngleAxisToRotation(rotation_estimated_.segment(frame_idx2, 3));

    Eigen::Matrix3d Rr_1, Rr_2;
    auto cam_it1 = camera_id_to_idx_.find(image1.camera_id);
    if (cam_it1 != camera_id_to_idx_.end()) {
      Rr_1 =
          AngleAxisToRotation(rotation_estimated_.segment(cam_it1->second, 3));
    } else {
      Rr_1 = rigs.at(image1.rig_id)
                 .cam_from_rigs.at(image1.camera_id)
                 .rotation.toRotationMatrix();
    }

    auto cam_it2 = camera_id_to_idx_.find(image2.camera_id);
    if (cam_it2 != camera_id_to_idx_.end()) {
      Rr_2 =
          AngleAxisToRotation(rotation_estimated_.segment(cam_it2->second, 3));
    } else {
      Rr_2 = rigs.at(image2.rig_id)
                 .cam_from_rigs.at(image2.camera_id)
                 .rotation.toRotationMatrix();
    }

    tangent_space_residual_.segment(curr_pos, 3) = RotationToAngleAxis(
        Rg_2.transpose() * Rr_2.transpose() *
        image_pair.cam2_from_cam1.rotation.toRotationMatrix() * Rr_1 * Rg_1);

    curr_pos += 3;
  }

  tangent_space_residual_.segment(tangent_space_residual_.size() - 3, 3) =
      RotationToAngleAxis(
          AngleAxisToRotation(rotation_estimated_.segment(
                                  frame_id_to_idx_.at(fixed_frame_id_), 3))
              .transpose() *
          AngleAxisToRotation(fixed_camera_rotation_));
}

double MultiRotationEstimatorV2::ComputeAverageStepSize(
    const std::unordered_map<frame_t, Frame>& frames,
    const std::unordered_map<rig_t, Rig>& rigs) {
  double total_update = 0;
  for (const auto& [frame_id, frame] : frames) {
    if (!frame.is_registered) continue;
    total_update +=
        tangent_space_step_.segment(frame_id_to_idx_.at(frame_id), 3).norm();
  }
  for (const auto& [rig_id, rig] : rigs) {
    for (const auto& [camera_id, cam_from_rig] : rig.cam_from_rigs) {
      if (camera_id == rig.ref_camera_id) continue;
      total_update +=
          tangent_space_step_.segment(camera_id_to_idx_.at(camera_id), 3)
              .norm();
    }
  }
  return total_update / tangent_space_step_.size() * 3;
}

}  // namespace MGSfM