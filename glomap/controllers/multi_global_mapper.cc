#include "glomap/controllers/multi_global_mapper.h"

#include "glomap/estimators/bundle_adjustment.h"
#include "glomap/estimators/multi_L1_translation_averaging.h"
#include "glomap/estimators/multi_global_positioning.h"
#include "glomap/estimators/triangulation.h"
#include "glomap/processors/image_pair_inliers.h"
#include "glomap/processors/image_undistorter.h"
#include "glomap/processors/reconstruction_normalizer.h"
#include "glomap/processors/reconstruction_pruning.h"
#include "glomap/processors/relpose_filter.h"
#include "glomap/processors/track_filter.h"
#include "glomap/processors/view_graph_manipulation.h"
#include "glomap/scene/evaluation.h"

#include <colmap/util/file.h>
#include <colmap/util/string.h>
#include <colmap/util/timer.h>

#include <filesystem>

namespace MGSfM {
using namespace glomap;
namespace {
void getResidentMemoryUsage() {
#ifdef __linux__
  std::ifstream statusFile("/proc/self/status");
  std::string line;
  size_t vmRSS = 0;
  size_t vmHWM = 0;

  while (std::getline(statusFile, line)) {
    if (line.find("VmRSS:") == 0) {
      sscanf(line.c_str(), "VmRSS: %zu kB", &vmRSS);
    }
    if (line.find("VmHWM:") == 0) {
      sscanf(line.c_str(), "VmHWM: %zu kB", &vmHWM);
    }
  }

  // Output current resident memory and peak resident memory
  LOG(INFO) << "Current resident memory: "
            << static_cast<double>(vmRSS) / (1024 * 1024) << " GB"
            << " Peak resident memory: "
            << static_cast<double>(vmHWM) / (1024 * 1024) << " GB";
#else
  LOG(INFO) << "Memory usage tracking is only supported on Linux.";
#endif
}

void SaveEstimateRelativePoses(ViewGraph& view_graph,
                               std::unordered_map<camera_t, Camera>& cameras,
                               std::unordered_map<image_t, Image>& images,
                               const RelativePoseEstimationOptions& options,
                               const std::string& path,
                               bool is_load) {
  if (std::filesystem::exists(path) && is_load) {
    std::ifstream dataFile_read;
    dataFile_read.open(path, std::ios::in);
    CHECK(dataFile_read.is_open()) << path;
    image_pair_t image_pair_id;
    Eigen::Quaterniond qvec;
    Eigen::Vector3d tvec;

    std::string line;

    while (std::getline(dataFile_read, line)) {
      if (line.at(0) == '#')
        continue;
      else {
        std::stringstream ss(line);
        ss >> image_pair_id >> qvec.w() >> qvec.x() >> qvec.y() >> qvec.z() >>
            tvec(0) >> tvec(1) >> tvec(2);
        auto image_pair = view_graph.image_pairs.find(image_pair_id);
        if (image_pair == view_graph.image_pairs.end() ||
            !image_pair->second.is_valid)
          continue;
        image_pair->second.cam2_from_cam1 = Rigid3d(qvec, tvec);
      }
    }
    dataFile_read.close();
    LOG(INFO) << "Load estimated relative poses done";
    return;
  }

  EstimateRelativePosesV2(view_graph, cameras, images, options);

  std::ofstream file(path, std::ios::trunc);
  CHECK(file.is_open()) << path;
  file.precision(17);
  for (auto& [image_pair_id, image_pair] : view_graph.image_pairs) {
    if (!image_pair.is_valid) continue;

    file << image_pair_id << " " << image_pair.cam2_from_cam1.rotation.w()
         << " " << image_pair.cam2_from_cam1.rotation.x() << " "
         << image_pair.cam2_from_cam1.rotation.y() << " "
         << image_pair.cam2_from_cam1.rotation.z() << " "
         << image_pair.cam2_from_cam1.translation(0) << " "
         << image_pair.cam2_from_cam1.translation(1) << " "
         << image_pair.cam2_from_cam1.translation(2) << std::endl;
  }
}
void SpatialSelectTracks(std::unordered_map<camera_t, Camera>& cameras,
                         std::unordered_map<image_t, Image>& images,
                         std::unordered_map<track_t, Track>& tracks,
                         const int spatial_select_num,
                         const int length_select_num) {
  LOG(INFO) << "Spatial select num: " << spatial_select_num
            << ", length select num: " << length_select_num;
  using GridIndex = std::pair<uint32_t, uint32_t>;
  using ImageGrid = std::map<GridIndex, std::unordered_set<track_t>>;

  std::unordered_map<image_t, ImageGrid> images_grids;

  std::vector<image_t> image_ids;
  image_ids.reserve(images.size());
  for (const auto& [image_id, image] : images) {
    if (image.is_registered) image_ids.emplace_back(image_id);
  }

  std::vector<std::pair<track_t, double>> tracks_length;
  tracks_length.reserve(tracks.size());

  // Generate statistics
  for (auto& [track_id, track] : tracks) {
    const int track_length = track.observations.size();
    tracks_length.emplace_back(track_id, track_length);
    for (const auto& [image_id, feature_id] : track.observations) {
      const auto& image = images.at(image_id);
      if (!image.is_registered) continue;

      const Camera& camera = cameras.at(image.camera_id);
      const double inv_grid_cell_size =
          std::sqrt(static_cast<double>(spatial_select_num) / camera.width /
                    camera.height);

      const Eigen::Vector2d grid_index =
          image.features.at(feature_id) * inv_grid_cell_size;

      GridIndex grid_cell(static_cast<uint32_t>(grid_index(0)),
                          static_cast<uint32_t>(grid_index(1)));

      images_grids[image_id][grid_cell].emplace(track_id);
    }
  }

  std::unordered_set<track_t> selected_track_ids;
  if (!spatial_select_num == 0) {
#pragma omp parallel for
    for (auto& image_id : image_ids) {
      auto it = images_grids.find(image_id);
      if (it == images_grids.end()) continue;
      auto& image = images.at(image_id);
      auto& image_grids = it->second;
      uint32_t selected_tracks_num = 0;
      uint32_t all_possible_tracks_num = 0;
      // Pick one track for each grid cell
      for (auto& [grid_index, track_ids] : image_grids) {
        if (track_ids.size() == 0) continue;
        all_possible_tracks_num += track_ids.size();
        track_t best_track_id = *track_ids.begin();
        int max_length = tracks.at(best_track_id).observations.size();
        for (auto& track_id : track_ids) {
          int length = tracks.at(track_id).observations.size();
          if (length > max_length) {
            max_length = length;
            best_track_id = track_id;
          }
        }
        track_ids.erase(best_track_id);
        selected_tracks_num++;
#pragma omp critical
        {
          selected_track_ids.emplace(best_track_id);
        }
      }

      if (selected_tracks_num >= spatial_select_num) continue;
      if (all_possible_tracks_num <= spatial_select_num) {
        // Directly select all tracks
#pragma omp critical
        {
          for (auto& [grid_index, track_ids] : image_grids) {
            for (const auto& track_id : track_ids) {
              selected_track_ids.emplace(track_id);
            }
          }
        }
      } else {
        int remain_tracks_num = spatial_select_num - selected_tracks_num;
        while (remain_tracks_num != 0) {
          for (auto& [grid_index, track_ids] : image_grids) {
            if (track_ids.size() == 0) continue;
            track_t best_track_id = *track_ids.begin();
            int max_length = tracks.at(best_track_id).observations.size();
            for (const auto& track_id : track_ids) {
              int length = tracks.at(track_id).observations.size();
              if (length > max_length) {
                max_length = length;
                best_track_id = track_id;
              }
            }
#pragma omp critical
            {
              selected_track_ids.emplace(best_track_id);
            }
            track_ids.erase(best_track_id);
            remain_tracks_num--;
            if (remain_tracks_num == 0) break;
          }
        }
      }
    }
  }

  if (length_select_num != 0) {
    std::sort(tracks_length.begin(), tracks_length.end(), [](auto& x, auto& y) {
      return x.second > y.second;
    });
    // Store the number of selected tracks for each image and delete them if
    // they meet the requirements
    std::unordered_map<image_t, uint32_t> images_track(images.size());
    for (const auto& [image_id, image] : images) {
      if (image.is_registered) images_track.emplace(image_id, 0);
    }
    for (const auto& [track_id, length] : tracks_length) {
      auto& track = tracks.at(track_id).observations;
      bool intersection_flag = false;
      for (const auto& element : track) {
        if (images_track.count(element.first) > 0) {
          intersection_flag = true;
          break;
        }
      }
      if (!intersection_flag) continue;
      selected_track_ids.emplace(track_id);
      for (const auto& view_point : track) {
        auto it = images_track.find(view_point.first);
        if (it != images_track.end()) {
          it->second++;
          if (it->second >= length_select_num) images_track.erase(it);
        }
      }
      if (images_track.empty()) break;
    }
  }

  for (auto it = tracks.begin(); it != tracks.end();) {
    if (selected_track_ids.find(it->first) == selected_track_ids.end()) {
      it = tracks.erase(it);
    } else {
      ++it;
    }
  }
  CHECK_EQ(selected_track_ids.size(), tracks.size());
}
bool ReadRigsText(
    const std::string& path,
    std::unordered_map<rig_t, Rig>& rigs,
    const std::unordered_map<camera_t, std::pair<std::string, std::string>>&
        rig_cameras) {
  if (!std::filesystem::exists(path)) return false;

  std::unordered_map<std::string, std::unordered_map<std::string, camera_t>>
      inv_rig_cameras;
  for (const auto& [camera_id, pair_name] : rig_cameras) {
    inv_rig_cameras[pair_name.first][pair_name.second] = camera_id;
  }
  std::unordered_map<std::string, rig_t> inv_rigs;
  for (const auto& [rig_id, rig] : rigs) {
    inv_rigs[rig.rig_name] = rig_id;
  }
  std::ifstream file(path);

  std::string line;
  std::string item;

  std::unordered_set<camera_t> camera_ids;

  while (std::getline(file, line)) {
    colmap::StringTrim(&line);

    if (line.empty() || line[0] == '#') {
      continue;
    }

    std::stringstream line_stream(line);
    std::vector<std::string> items;
    while (std::getline(line_stream, item, ' ')) items.emplace_back(item);
    CHECK(items.size() >= 8 && items.size() <= 9);
    auto item_iter = items.begin();
    // rig name
    std::string rig_name;
    if (items.size() == 9)
      rig_name = *item_iter++;
    else
      rig_name = "";
    auto it_rig_camera = inv_rig_cameras.find(rig_name);
    auto it_rig = inv_rigs.find(rig_name);
    if (it_rig_camera == inv_rig_cameras.end() || it_rig == inv_rigs.end()) {
      LOG(WARNING) << "can not find rig name: " << rig_name;
      return false;
    }

    // camera name
    const std::string camera_name = *item_iter++;
    auto it_camera = it_rig_camera->second.find(camera_name);
    if (it_camera == it_rig_camera->second.end()) {
      LOG(WARNING) << "can not find camera name: " << camera_name;
      return false;
    }
    const camera_t camera_id = it_camera->second;
    camera_ids.emplace(camera_id);
    auto& cam_from_rig = rigs.at(it_rig->second).cam_from_rigs.at(camera_id);

    cam_from_rig.rotation.w() = std::stold(*item_iter++);
    cam_from_rig.rotation.x() = std::stold(*item_iter++);
    cam_from_rig.rotation.y() = std::stold(*item_iter++);
    cam_from_rig.rotation.z() = std::stold(*item_iter++);

    cam_from_rig.translation.x() = std::stold(*item_iter++);
    cam_from_rig.translation.y() = std::stold(*item_iter++);
    cam_from_rig.translation.z() = std::stold(*item_iter++);
  }
  if (camera_ids.size() != rig_cameras.size()) return false;

  // @Todo: the scale of transalation in multi-rig is different
  // if (rel_from_refs.size() == camera_ids.size() && read_success) {
  //   Rigid3d ref_pose = rel_from_refs.at(1);
  //   double max_norm = 0.0;
  //   for (auto& [camera_id, rel_from_ref] : rel_from_refs) {
  //     if (camera_id == 1) {
  //       rel_from_ref = Rigid3d();
  //       continue;
  //     }
  //     rel_from_ref = rel_from_ref * Inverse(ref_pose);
  //     max_norm = std::max(max_norm, rel_from_ref.translation.norm());
  //   }
  //   if (max_norm > 1e-6)
  //     for (auto& [camera_id, rel_from_ref] : rel_from_refs) {
  //       rel_from_ref.translation = rel_from_ref.translation / max_norm;
  //     }

  //   return true;
  // }
  return true;
}
void WriteRigsText(
    const std::string& path,
    std::unordered_map<rig_t, Rig>& rigs,
    std::unordered_map<camera_t, std::pair<std::string, std::string>>
        rig_cameras) {
  const std::filesystem::path output_path(path);
  const auto parent_path = output_path.parent_path();
  if (!parent_path.empty()) {
    std::error_code ec;
    std::filesystem::create_directories(parent_path, ec);
    THROW_CHECK(!ec) << "Could not create directory " << parent_path.string()
                     << ": " << ec.message();
  }

  std::ofstream file(path, std::ios::trunc);
  THROW_CHECK_FILE_OPEN(file, path);

  // Ensure that we don't loose any precision by storing in text.
  file.precision(17);

  file << "# Camera list with one line of data per camera in rig:" << std::endl;
  file << "# RIG_NAME CAMERA_NAME, cam_from_rig_rotation(QW, QX, QY, QZ), "
          "cam_from_rig_translation(TX, TY, TZ)"
       << std::endl;
  file << "# Number of cameras in rig: " << rig_cameras.size() << std::endl;

  for (const auto& [rig_id, rig] : rigs) {
    for (const auto& [camera_id, cam_from_rig] : rig.cam_from_rigs) {
      std::ostringstream line;
      line.precision(17);
      auto pair_name = rig_cameras.at(camera_id);
      line << pair_name.first << " ";
      line << pair_name.second << " ";
      line << cam_from_rig.rotation.w() << " ";
      line << cam_from_rig.rotation.x() << " ";
      line << cam_from_rig.rotation.y() << " ";
      line << cam_from_rig.rotation.z() << " ";
      line << cam_from_rig.translation.x() << " ";
      line << cam_from_rig.translation.y() << " ";
      line << cam_from_rig.translation.z();
      file << line.str() << std::endl;
    }
  }
}
}  // namespace

bool MultiGlobalMapper::SolveRA(const colmap::Database& database,
                              ViewGraph& view_graph,
                              std::unordered_map<camera_t, Camera>& cameras,
                              std::unordered_map<image_t, Image>& images,
                              std::unordered_map<track_t, Track>& tracks,
                              std::string& rig_path) {
  const std::string& gt_path = options_.gt_path;
  const std::string poselib_result_path =
      options_.write_path + "/master_view_graph.txt";

  std::unordered_map<track_t, Track> tracks_full;

  std::unordered_map<frame_t, Frame> frames;
  std::unordered_map<rig_t, Rig> rigs;
  // map camera_id to rig_name and map camera_name
  std::unordered_map<camera_t, std::pair<std::string, std::string>> rig_cameras;
  bool is_load_rig = false;
  {
    // map rig_name to map timestamp to image_id
    std::map<std::string, std::map<std::string, std::vector<image_t>>>
        rig_frames;
    // check the validation of input cameras
    for (const auto& [image_id, image] : images) {
      std::filesystem::path file_name(image.file_name);
      std::string timestamp = file_name.filename().string();
      std::string camera_name = file_name.parent_path().filename().string();
      std::string rig_name =
          file_name.parent_path().parent_path().filename().string();
      const size_t file_name_size =
          rig_name.size() > 0
              ? rig_name.size() + camera_name.size() + timestamp.size() + 2
              : camera_name.size() + timestamp.size() + 1;

      CHECK_EQ(file_name_size, image.file_name.size())
          << "Wrong Directory Structure";

      auto it = rig_cameras.find(image.camera_id);
      if (it != rig_cameras.end()) {
        CHECK_EQ(it->second.first, rig_name) << "Not single camera per folder!";
        CHECK_EQ(it->second.second, camera_name)
            << "Not single camera per folder!";
      } else
        rig_cameras[image.camera_id] = std::make_pair(rig_name, camera_name);
      
      {
         size_t pos_underline = timestamp.find_last_of('_');
         size_t pos_dot = timestamp.find_last_of('.');
          if (pos_underline != std::string::npos && pos_dot != std::string::npos && pos_underline < pos_dot) {
            timestamp = timestamp.erase(pos_underline, pos_dot - pos_underline);
          }
      }
      timestamp.erase(
          std::remove_if(timestamp.begin(), timestamp.end(),
                         [](unsigned char c) { return !std::isdigit(c); }),
          timestamp.end());
      rig_frames[rig_name][timestamp].emplace_back(image_id);
    }
    CHECK_EQ(cameras.size(), rig_cameras.size())
        << "Redundant or invalid cameras in database!";

    rig_t rig_id = 1;
    frame_t frame_id = 1;
    for (const auto& [rig_name, time_frames] : rig_frames) {
      auto it_rig = rigs.emplace(rig_id, Rig(rig_id, rig_name)).first;
      std::set<camera_t> rig_camera_ids;
      for (const auto& [timestamp, rig_image_ids] : time_frames) {
        auto it_frame =
            frames
                .emplace(frame_id,
                         Frame(frame_id, rig_id, rig_name + timestamp))
                .first;
        for (const auto& image_id : rig_image_ids) {
          auto& image = images.at(image_id);
          image.frame_id = frame_id;
          image.rig_id = rig_id;
          rig_camera_ids.emplace(image.camera_id);
        }
        it_frame->second.image_ids = rig_image_ids;
        it_frame->second.rig_from_world = Rigid3d();
        ++frame_id;
      }
      it_rig->second.ref_camera_id = *rig_camera_ids.begin();
      for (const auto camera_id : rig_camera_ids) {
        it_rig->second.cam_from_rigs.emplace(camera_id, Rigid3d());
      }
      ++rig_id;
    }

    LOG(INFO) << "rig numbers: " << rigs.size()
              << " frame numbers: " << frames.size();
    // if (ReadRigsText(rig_path, rigs, rig_cameras)) {
    //   LOG(INFO) << "Load prior internal camera poses sucessfully.";
    //   is_load_rig = true;
    //   for (auto& [frame_id, frame] : frames) {
    //     auto& image = images.at(frame.image_ids.at(0));
    //     frame.is_registered = true;
    //     frame.rig_from_world =
    //         colmap::Inverse(
    //             rigs.at(image.rig_id).cam_from_rigs.at(image.camera_id)) *
    //         image.cam_from_world;
    //   }
    // }
  }
  // 0. Preprocessing
  if (!options_.skip_preprocessing) {
    // If camera intrinsics seem to be good, force the pair to use essential
    // matrix
    ViewGraphManipulater::UpdateImagePairsConfig(view_graph, cameras, images);
    ViewGraphManipulater::DecomposeRelPose(view_graph, cameras, images);
  }

  // 1. Run view graph calibration
  if (!options_.skip_view_graph_calibration) {
    ViewGraphCalibrator vgcalib_engine(options_.opt_vgcalib);
    if (!vgcalib_engine.Solve(view_graph, cameras, images)) {
      return false;
    }
  }

  // 2. Run relative pose estimation
  if (!options_.skip_relative_pose_estimation) {
    // Relative pose relies on the undistorted images
    UndistortImages(cameras, images, true);

    SaveEstimateRelativePoses(view_graph,
                              cameras,
                              images,
                              options_.opt_relpose,
                              poselib_result_path,
                              true);

    InlierThresholdOptions inlier_thresholds = options_.inlier_thresholds;
    // Undistort the images and filter edges by inlier number
    ImagePairsInlierCount(view_graph, cameras, images, inlier_thresholds, true);

    RelPoseFilter::FilterInlierNum(view_graph,
                                   options_.inlier_thresholds.min_inlier_num);
    RelPoseFilter::FilterInlierRatio(
        view_graph, options_.inlier_thresholds.min_inlier_ratio);

    image_t num_img =
        view_graph.MultiKeepLargestConnectedComponents(frames, images, rigs);
    LOG(INFO) << num_img << " / " << images.size()
              << " images are within the connected component. "
              << view_graph.num_pairs << " valid pairs are kept." 
              << std::endl;
  }
  
  // 3. Run rotation averaging for three times
  // if (!options_.skip_single_stage_rotation_averaging) {
  //   std::cout << "-------------------------------------" << std::endl;
  //   std::cout << "Running direct multi-camera RA ..." << std::endl;
  //   std::cout << "-------------------------------------" << std::endl;
  //   colmap::Timer run_timer;
  //   run_timer.Start();
  //   MultiRotationEstimatorOptionsV2 opt_ra2;
  //   MultiRotationEstimatorV2 ra_engine(opt_ra2);
  //   ra_engine.EstimateRotations(view_graph, images, frames, rigs);
  //   HETA::CalculateResiduals(gt_path, view_graph, images, HETA::OnlyRA);
  //   RelPoseFilter::FilterRotations(
  //       view_graph, images, options_.inlier_thresholds.max_rotation_error);
  //   image_t num_img =
  //       view_graph.MultiKeepLargestConnectedComponents(frames, images, rigs);
  //   LOG(INFO) << num_img << " / " << images.size()
  //             << " images are within the connected component." << std::endl;

  //   if (!options_.skip_rotation_refinement) {
  //     MultiRotationRefiner rar_engine(options_.opt_mrr);
  //     if (!rar_engine.Solve(view_graph, images, frames, rigs)) return false;
  //     HETA::CalculateResiduals(gt_path, view_graph, images, HETA::OnlyRA);
  //   }
  //   run_timer.PrintSeconds();
  // } else if (!options_.skip_rotation_averaging) 
  {
    std::cout << "-------------------------------------" << std::endl;
    std::cout << "Running decoupled rotation averaging ..." << std::endl;
    std::cout << "-------------------------------------" << std::endl;
    colmap::Timer run_timer;
    run_timer.Start();
    if (!is_load_rig) {
      LOG(INFO) << "Running single rotation averaging ...";
      auto single_view_graph = view_graph;
      single_view_graph.KeepLargestConnectedComponents(images);
      RotationEstimator ra_engine(options_.opt_ra);
      ra_engine.EstimateRotations(single_view_graph, images);
      HETA::CalculateResiduals(
          gt_path, single_view_graph, images, HETA::OnlyRA);

      // run_timer.PrintSeconds();
      LOG(INFO) << "Calculating internal rotations ...";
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

      std::unordered_map<camera_t, std::vector<Eigen::Quaterniond>>
          rig_rotations;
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
            MultiRotationEstimator::MedianRotations(rotations, angle_errors);
        int all_rotations_num = rotations.size();
        CHECK_EQ(angle_errors.size(), all_rotations_num)
            << "Median internal camera rotation estimation failed !";
      }
      // Update the is_registered flag of all images
      view_graph.MultiKeepLargestConnectedComponents(frames, images, rigs);
    }
    
    {
      LOG(INFO) << "Running multiple rotation averaging ...";
      MultiRotationEstimator ra_engine(options_.opt_mre);
      // The first run is for filtering
      ra_engine.EstimateRotations(view_graph, images, frames, rigs);

      RelPoseFilter::FilterRotations(
          view_graph, images, options_.inlier_thresholds.max_rotation_error);
      HETA::CalculateResiduals(gt_path, view_graph, images, HETA::OnlyRA);

      // {
      //   for (auto& [frame_id, frame] : frames) {
      //     std::vector<image_t> image_ids = frame.image_ids;
      //     std::sort(image_ids.begin(), image_ids.end());
      //     auto& image = images.at(image_ids[0]);
      //     frame.rig_from_world.rotation = image.cam_from_world.rotation;
      //   }
      // }
      // image_t num_img =
      //     view_graph.MultiKeepLargestConnectedComponents(frames, images, rigs);
      // LOG(INFO) << num_img << " / " << images.size()
      //           << " images are within the connected component." << std::endl;
      
      if (!options_.skip_rotation_refinement) {
        LOG(INFO) << "Running multiple rotation averaging refinement";
        MultiRotationRefiner rar_engine(options_.opt_mrr);
        // options_.opt_mrr.regularize_rotation = false;
        if (!rar_engine.Solve(view_graph, images, frames, rigs)) return false;
        HETA::CalculateResiduals(gt_path, view_graph, images, HETA::OnlyRA);
      }
    }
    LOG(INFO) << "Two-stage RA in " << run_timer.ElapsedSeconds()
              << " seconds";
    
    {
      // write rotation results
      const std::string rotation_path =
          options_.write_path + "/two_stage_ra_result.txt";

      WriteRigsText(rotation_path.substr(0, rotation_path.find_last_of('.')) +
                        "_init.txt",
                    rigs, rig_cameras);

      std::ofstream rotation_write(rotation_path, std::ios::trunc);
      CHECK(rotation_write.is_open()) << rotation_path;
      rotation_write.precision(17);
      for (const auto& [image_id, image] : images) {
        if (!image.is_registered) continue;
        rotation_write << image_id << " " << image.cam_from_world.rotation.w()
                       << " " << image.cam_from_world.rotation.x() << " "
                       << image.cam_from_world.rotation.y() << " "
                       << image.cam_from_world.rotation.z() << std::endl;
      }
      rotation_write.close();
    }
  }

  // 4. Track establishment and selection
  if (!options_.skip_track_establishment) {
    TrackEngine track_engine(view_graph, images, options_.opt_track);
    track_engine.EstablishFullTracksV2(tracks_full);
    track_engine.FindTracksForProblemV2(tracks_full, tracks);

    // Some images may not have tracks with lengths greater than 2
    std::unordered_set<image_t> track_cover_images;
    for (auto& [track_id, track] : tracks) {
      for (auto& [image_id, feature_id] : track.observations) {
        track_cover_images.emplace(image_id);
      }
    }

    for (auto& [pair_id, image_pair] : view_graph.image_pairs) {
      if(image_pair.is_valid == false) continue;

      if (track_cover_images.count(image_pair.image_id1) == 0 ||
          track_cover_images.count(image_pair.image_id2) == 0) {
        image_pair.is_valid = false;
      }
    }
    // image_t num_img =
    //     view_graph.MultiKeepLargestConnectedComponents(frames, images, rigs);
    // LOG(INFO) << num_img << " / " << images.size()
    //           << " images are within the connected component." << std::endl;

    for (auto& [track_id, track] : tracks) {
      if (track.observations.size() < options_.opt_track.min_num_tracks_per_view) continue;

      std::vector<Observation> observation_new;
      observation_new.reserve(track.observations.size());
      for (const auto& observation : track.observations) {
        auto it = images.find(observation.first);
        if (it == images.end()) continue;
        const Image& image = it->second;
        if (!image.is_registered)
          continue;
        observation_new.emplace_back(observation);
      }
      if (observation_new.size() != track.observations.size()) {
        track.observations = observation_new;
      }
    }

    UndistortImages(cameras, images, false);
    if (!options_.skip_finding_new_pairs) {
      view_graph.FindPairsFromTracks(tracks);
    }

    if (!options_.skip_translation_refinement) {
      HETA::RelativeTranslationRefiner relative_translation_refinement(
          view_graph, images, options_.opt_reltrans);
      relative_translation_refinement.SelectFeatureMatches();
      image_t num_img =
          view_graph.MultiKeepLargestConnectedComponents(frames, images, rigs);
      LOG(INFO) << num_img << " / " << images.size()
                << " images are within the connected component after translation refinement.";
    }
  }

  return true;
}

bool MultiGlobalMapper::Solve(const colmap::Database& database,
                              ViewGraph& view_graph,
                              std::unordered_map<camera_t, Camera>& cameras,
                              std::unordered_map<image_t, Image>& images,
                              std::unordered_map<track_t, Track>& tracks,
                              std::string& rig_path,
                              std::vector<std::set<std::string>> clusters,
                              int cluster_id, std::string output_path) {

  const std::string gt_path = options_.gt_path; 
  std::string poselib_result_path =
      options_.write_path + "/master_view_graph.txt";
  
  std::set<std::string> valid_images;
  if (cluster_id >= 0 && cluster_id < static_cast<int>(clusters.size())) {
    valid_images = clusters.at(cluster_id);
  }

  std::unordered_map<track_t, Track> tracks_full;
  std::unordered_map<frame_t, Frame> frames;
  std::unordered_map<rig_t, Rig> rigs;
  // map camera_id to rig_name and map camera_name
  std::unordered_map<camera_t, std::pair<std::string, std::string>> rig_cameras;
  bool is_load_rig = false;
  {
    // map rig_name to map timestamp to image_id
    std::map<std::string, std::map<std::string, std::vector<image_t>>>
        rig_frames;
    // check the validation of input cameras
    for (auto& [image_id, image] : images) {
      std::filesystem::path file_name(image.file_name);
      if (valid_images.size() != 0 && valid_images.count(file_name) == 0) {
        image.is_registered = false;
        continue;
      }

      std::string timestamp = file_name.filename().string();
      std::string camera_name = file_name.parent_path().filename().string();
      std::string rig_name =
          file_name.parent_path().parent_path().filename().string();
      const size_t file_name_size =
          rig_name.size() > 0
              ? rig_name.size() + camera_name.size() + timestamp.size() + 2
              : camera_name.size() + timestamp.size() + 1;

      auto it = rig_cameras.find(image.camera_id);
      if (it != rig_cameras.end()) {
        CHECK_EQ(it->second.first, rig_name) << "Not single camera per folder!";
        CHECK_EQ(it->second.second, camera_name)
            << "Not single camera per folder!";
      } else
        rig_cameras[image.camera_id] = std::make_pair(rig_name, camera_name);

      timestamp.erase(
          std::remove_if(timestamp.begin(), timestamp.end(),
                         [](unsigned char c) { return !std::isdigit(c); }),
          timestamp.end());
      rig_frames[rig_name][timestamp].emplace_back(image_id);
    }
    CHECK_EQ(cameras.size(), rig_cameras.size())
        << "Redundant or invalid cameras in database!";

    rig_t rig_id = 1;
    frame_t frame_id = 1;
    for (const auto& [rig_name, time_frames] : rig_frames) {
      auto it_rig = rigs.emplace(rig_id, Rig(rig_id, rig_name)).first;
      std::set<camera_t> rig_camera_ids;
      for (const auto& [timestamp, rig_image_ids] : time_frames) {
        auto it_frame =
            frames
                .emplace(frame_id,
                         Frame(frame_id, rig_id, rig_name + timestamp))
                .first;
        for (const auto& image_id : rig_image_ids) {
          auto& image = images.at(image_id);
          image.frame_id = frame_id;
          image.rig_id = rig_id;
          rig_camera_ids.emplace(image.camera_id);
        }
        it_frame->second.image_ids = rig_image_ids;
        it_frame->second.rig_from_world = Rigid3d();
        ++frame_id;
      }
      it_rig->second.ref_camera_id = *rig_camera_ids.begin();
      for (const auto camera_id : rig_camera_ids) {
        it_rig->second.cam_from_rigs.emplace(camera_id, Rigid3d());
      }
      ++rig_id;
    }

    LOG(INFO) << "rig numbers: " << rigs.size()
              << " frame numbers: " << frames.size();
    if (ReadRigsText(rig_path, rigs, rig_cameras)) {
      // LOG(INFO) << "Load prior internal camera poses sucessfully.";
      is_load_rig = true;
      for (auto& [frame_id, frame] : frames) {
        auto& image = images.at(frame.image_ids.at(0));
        frame.is_registered = true;
        frame.rig_from_world =
            colmap::Inverse(
                rigs.at(image.rig_id).cam_from_rigs.at(image.camera_id)) *
            image.cam_from_world;
      }

      for (auto& [frame_id, frame] : frames) {
        if (!frame.is_registered) continue;
        for (const auto image_id : frame.image_ids) { 
          auto& image = images.at(image_id);
          Eigen::Matrix3d rotation_rig = rigs.at(frame.rig_id)
                                             .cam_from_rigs.at(image.camera_id)
                                             .rotation.toRotationMatrix();
          Eigen::Matrix3d rotation_from_world =
              image.cam_from_world.rotation.toRotationMatrix();
          Eigen::Matrix3d rotation_frame =
              rotation_rig.transpose() * rotation_from_world;
          frame.rig_from_world.rotation = Eigen::Quaterniond(rotation_frame);
        }
      }
    }
  }
  // 0. Preprocessing
  if (!options_.skip_preprocessing) {
    std::cout << "-------------------------------------" << std::endl;
    std::cout << "Running preprocessing ..." << std::endl;
    std::cout << "-------------------------------------" << std::endl;

    // colmap::Timer run_timer;
    // run_timer.Start();
    // If camera intrinsics seem to be good, force the pair to use essential
    // matrix
    ViewGraphManipulater::UpdateImagePairsConfig(view_graph, cameras, images);
    ViewGraphManipulater::DecomposeRelPose(view_graph, cameras, images);
    // run_timer.PrintSeconds();
  }

  // 1. Run view graph calibration
  if (!options_.skip_view_graph_calibration) {
    std::cout << "-------------------------------------" << std::endl;
    std::cout << "Running view graph calibration ..." << std::endl;
    std::cout << "-------------------------------------" << std::endl;
    ViewGraphCalibrator vgcalib_engine(options_.opt_vgcalib);
    if (!vgcalib_engine.Solve(view_graph, cameras, images)) {
      return false;
    }
  }

  // 2. Run relative pose estimation
  if (!options_.skip_relative_pose_estimation) {
    std::cout << "-------------------------------------" << std::endl;
    std::cout << "Running relative pose estimation ..." << std::endl;
    std::cout << "-------------------------------------" << std::endl;

    // colmap::Timer run_timer;
    // run_timer.Start();
    // Relative pose relies on the undistorted images
    UndistortImages(cameras, images, true);

    SaveEstimateRelativePoses(view_graph,
                              cameras,
                              images,
                              options_.opt_relpose,
                              poselib_result_path,
                              true);

    InlierThresholdOptions inlier_thresholds = options_.inlier_thresholds;
    // Undistort the images and filter edges by inlier number
    ImagePairsInlierCount(view_graph, cameras, images, inlier_thresholds, true);

    RelPoseFilter::FilterInlierNum(view_graph,
                                   options_.inlier_thresholds.min_inlier_num);
    RelPoseFilter::FilterInlierRatio(
        view_graph, options_.inlier_thresholds.min_inlier_ratio);

    image_t num_img =
        view_graph.MultiKeepLargestConnectedComponents(frames, images, rigs);
    LOG(INFO) << num_img << " / " << images.size()
              << " images are within the connected component." << std::endl;

    // run_timer.PrintSeconds();
  }

  // 3. Run rotation averaging for three times
  if (!options_.skip_single_stage_rotation_averaging) {
    std::cout << "-------------------------------------" << std::endl;
    std::cout << "Running direct multi-camera RA ..." << std::endl;
    std::cout << "-------------------------------------" << std::endl;
    colmap::Timer run_timer;
    run_timer.Start();
    MultiRotationEstimatorOptionsV2 opt_ra2;
    MultiRotationEstimatorV2 ra_engine(opt_ra2);
    ra_engine.EstimateRotations(view_graph, images, frames, rigs);
    HETA::CalculateResiduals(gt_path, view_graph, images, HETA::OnlyRA);
    RelPoseFilter::FilterRotations(
        view_graph, images, options_.inlier_thresholds.max_rotation_error);
    image_t num_img =
        view_graph.MultiKeepLargestConnectedComponents(frames, images, rigs);
    LOG(INFO) << num_img << " / " << images.size()
              << " images are within the connected component." << std::endl;
    // auto& opt_ra2_ = ra_engine.GetOptions();
    // opt_ra2_.skip_internal_initialization = true;
    // ra_engine.EstimateRotations(view_graph, images, frames, rigs);
    // HETA::CalculateResiduals(gt_path, view_graph, images, HETA::OnlyRA);
    // RelPoseFilter::FilterRotations(
    //     view_graph, images, options_.inlier_thresholds.max_rotation_error);
    // num_img =
    //     view_graph.MultiKeepLargestConnectedComponents(frames, images, rigs);
    // LOG(INFO) << num_img << " / " << images.size()
    //           << " images are within the connected component." << std::endl;

    if (!options_.skip_rotation_refinement) {
      MultiRotationRefiner rar_engine(options_.opt_mrr);
      if (!rar_engine.Solve(view_graph, images, frames, rigs)) return false;
      HETA::CalculateResiduals(gt_path, view_graph, images, HETA::OnlyRA);
    }
    run_timer.PrintSeconds();
  } else if (!options_.skip_rotation_averaging) {
    std::cout << "-------------------------------------" << std::endl;
    std::cout << "Running decoupled rotation averaging ..." << std::endl;
    std::cout << "-------------------------------------" << std::endl;
    colmap::Timer run_timer;
    run_timer.Start();
    if (!is_load_rig) {
      LOG(INFO) << "Running single rotation averaging ...";
      auto single_view_graph = view_graph;
      single_view_graph.KeepLargestConnectedComponents(images);
      RotationEstimator ra_engine(options_.opt_ra);
      ra_engine.EstimateRotations(single_view_graph, images);
      HETA::CalculateResiduals(
          gt_path, single_view_graph, images, HETA::OnlyRA);
      // RotationEstimatorV2 ra_engine2(RotationEstimatorOptionsV2{});
      // ra_engine2.EstimateRotations(single_view_graph, images);
      // HETA::CalculateResiduals(
      //     gt_path, single_view_graph, images, HETA::OnlyRA);
      run_timer.PrintSeconds();
      LOG(INFO) << "Calculating internal rotations ...";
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

      std::unordered_map<camera_t, std::vector<Eigen::Quaterniond>>
          rig_rotations;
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
            MultiRotationEstimator::MedianRotations(rotations, angle_errors);
        int all_rotations_num = rotations.size();
        CHECK_EQ(angle_errors.size(), all_rotations_num)
            << "Median internal camera rotation estimation failed !";
      }
      // Update the is_registered flag of all images
      view_graph.MultiKeepLargestConnectedComponents(frames, images, rigs);
    }
    run_timer.PrintSeconds();
    {
      LOG(INFO) << "Running multiple rotation averaging ...";
      MultiRotationEstimator ra_engine(options_.opt_mre);
      // The first run is for filtering
      ra_engine.EstimateRotations(view_graph, images, frames, rigs);

      RelPoseFilter::FilterRotations(
          view_graph, images, options_.inlier_thresholds.max_rotation_error);

      image_t num_img =
          view_graph.MultiKeepLargestConnectedComponents(frames, images, rigs);
      LOG(INFO) << num_img << " / " << images.size()
                << " images are within the connected component." << std::endl;
      HETA::CalculateResiduals(gt_path, view_graph, images, HETA::OnlyRA);

      if (!options_.skip_rotation_refinement) {
        MultiRotationRefiner rar_engine(options_.opt_mrr);
        if (!rar_engine.Solve(view_graph, images, frames, rigs)) return false;
        HETA::CalculateResiduals(gt_path, view_graph, images, HETA::OnlyRA);
      }
    }
    run_timer.PrintSeconds();
  } else if (!options_.skip_read_rotation_results) {
    std::string read_rotation_path;
    if (options_.read_rotation_result_path.empty()) {
      read_rotation_path = options_.write_path + "/rotation_result.txt";
    } else {
      read_rotation_path =
          options_.write_path + "/" + options_.read_rotation_result_path;
    }

    if (std::filesystem::exists(read_rotation_path)) {
      LOG(INFO) << "Reading rotation results from " << read_rotation_path
                << " (cluster " << cluster_id << ")";

      // Only consider the images in the file as valid
      for (auto& [image_id, image] : images) {
        image.is_registered = false;
      }

      std::ifstream dataFile_read;
      dataFile_read.open(read_rotation_path, std::ios::in);
      CHECK(dataFile_read.is_open()) << read_rotation_path;
      image_t image_id;
      Eigen::Quaterniond qvec;
      std::string line;
      while (std::getline(dataFile_read, line)) {
        std::stringstream ss(line);
        ss >> image_id >> qvec.w() >> qvec.x() >> qvec.y() >> qvec.z();
        auto image = images.find(image_id);
        if (image == images.end()) continue;
        image->second.is_registered = true;
        image->second.cam_from_world.rotation = qvec;
      }
      dataFile_read.close();
      // HETA::CalculateResiduals(gt_path, view_graph, images, HETA::OnlyRA);
      
      if (options_.read_init_rigs) {
        // const std::string rig_path =
        //     read_rotation_path.substr(
        //         0, read_rotation_path.find_last_of('.')) +
        //     "_init.txt";
        std::string rig_path = options_.write_path + "/master-rigs-init.txt";
        if(colmap::StringContains(options_.read_rotation_result_path, "master") == false)
        {
          rig_path =
            read_rotation_path.substr(
                0, read_rotation_path.find_last_of('.')) +
            "_init.txt";
        }

        if (ReadRigsText(rig_path, rigs, rig_cameras)) {
          LOG(INFO) << "Reading rigs txt: " << rig_path;

          for (auto& [frame_id, frame] : frames) {
            auto& image = images.at(frame.image_ids.at(0));
            frame.is_registered = true;
            frame.rig_from_world =
                colmap::Inverse(
                    rigs.at(image.rig_id).cam_from_rigs.at(image.camera_id)) *
                image.cam_from_world;
          }
        }
      }

      for (auto& [frame_id, frame] : frames) {
        if (!frame.is_registered) continue;
        for (const auto image_id : frame.image_ids) {
          auto& image = images.at(image_id);
          Eigen::Matrix3d rotation_rig = rigs.at(frame.rig_id)
                                             .cam_from_rigs.at(image.camera_id)
                                             .rotation.toRotationMatrix();
          Eigen::Matrix3d rotation_from_world =
              image.cam_from_world.rotation.toRotationMatrix();
          Eigen::Matrix3d rotation_frame =
              rotation_rig.transpose() * rotation_from_world;
          frame.rig_from_world.rotation = Eigen::Quaterniond(rotation_frame);
        }
      }

      image_t num_img =
          view_graph.MultiKeepLargestConnectedComponents(frames, images, rigs);
      LOG(INFO) << num_img << " / " << images.size()
                << " images are connected after loading pre-computed rotations." << std::endl;
      
      if(cluster_id == -1){
        HETA::CalculateResiduals(gt_path, view_graph, images, HETA::OnlyRA);
      }
    }
  }

  // 4. Track establishment and selection
  if (!options_.skip_track_establishment) {
    // colmap::Timer run_timer;
    // run_timer.Start();
    if (cluster_id == -1) {
      std::cout << "-------------------------------------" << std::endl;
      std::cout << "Running track establishment ..." << std::endl;
      std::cout << "-------------------------------------" << std::endl;
    }
    TrackEngine track_engine(view_graph, images, options_.opt_track);
    track_engine.EstablishFullTracksV2(tracks_full);

    // Filter the tracks
    track_engine.FindTracksForProblem(tracks_full, tracks);
    // LOG(INFO) << "Filtered tracks num: " << tracks.size() << std::endl;

    // Some images may not have tracks with lengths greater than 2
    std::unordered_set<image_t> track_cover_images;
    for (auto& [track_id, track] : tracks) {
      for (auto& [image_id, feature_id] : track.observations) {
        track_cover_images.emplace(image_id);
      }
    }

    for (auto& [pair_id, image_pair] : view_graph.image_pairs) {
      if(image_pair.is_valid == false) continue;
      
      if (track_cover_images.count(image_pair.image_id1) == 0 ||
          track_cover_images.count(image_pair.image_id2) == 0) {
        image_pair.is_valid = false;
      }
    }
    image_t num_img =
        view_graph.MultiKeepLargestConnectedComponents(frames, images, rigs);
    // LOG(INFO) << num_img << " / " << images.size()
    //           << " images are within the connected component." << std::endl;
    // run_timer.PrintSeconds();

    if (cluster_id < 0) {
      UndistortImages(cameras, images, false);
      if (!options_.skip_finding_new_pairs) {
        view_graph.FindPairsFromTracks(tracks);
        //view_graph.FindPairsFromTracksMaster(tracks);
      }
      if (!options_.skip_translation_refinement) {
        HETA::RelativeTranslationRefiner relative_translation_refinement(
            view_graph, images, options_.opt_reltrans);
        relative_translation_refinement.SelectFeatureMatches();
        image_t num_img = view_graph.MultiKeepLargestConnectedComponents(
            frames, images, rigs);
        LOG(INFO) << num_img << " / " << images.size()
                  << " images are within the connected component after "
                     "translation refinement.";
      }
    }
  }

  // getResidentMemoryUsage();
  // 5. Hybrid position averaging
  if (!options_.skip_position_averaging) {
    if (cluster_id == -1) {
      std::cout << "-------------------------------------" << std::endl;
      std::cout << "Running hybrid translation averaging ..." << std::endl;
      std::cout << "-------------------------------------" << std::endl;
    }

    // step1: TA for initial estimation and filtering
    colmap::Timer run_timer;
    run_timer.Start();
    auto seq_view_graph = view_graph;
    MultiPositionEstimator multi_ta_engine(options_.opt_mpe);

    if(options_.initialize_with_gating) {
      if (!multi_ta_engine.Initialize(seq_view_graph, images, frames, rigs)) {
        return false;
      }
      LOG(INFO) << "Initializing TA with Gating function in " << run_timer.ElapsedSeconds() << " seconds";
      HETA::CalculateResiduals(gt_path, view_graph, images, HETA::OnlyTA);
    } else {
      // run_timer.Restart();
      std::unordered_map<camera_t, Rigid3d> rel_from_refs;
      for (auto& [rig_id, rig] : rigs) {
        for (auto& [camera_id, cam_from_rig] : rig.cam_from_rigs) {
          rel_from_refs[camera_id] = cam_from_rig;
        }
      }

      std::unordered_map<image_t, image_t> image_ref_id;
      for (auto& [frame_id, frame] : frames) {
        image_t ref_image_id = -1;
        for (auto image_id : frame.image_ids) {
          if (images.at(image_id).camera_id ==
              rigs.at(frame.rig_id).ref_camera_id) {
            ref_image_id = image_id;
            break;
          }
        }
        for (auto image_id : frame.image_ids) {
          image_ref_id[image_id] = ref_image_id;
        }
      }
      MultiL1TranslationAveraging multi_l1_ta(
          seq_view_graph, images, rel_from_refs, image_ref_id, false);
      multi_l1_ta.MultiEstimataTranslation();

      // STEP 1: Extract frame translations from solved image positions
      for (auto& [frame_id, frame] : frames) {
        if (!frame.is_registered) continue;

        // Use first image in frame to back-solve frame translation
        const image_t image_id = frame.image_ids.at(0);
        const Image& image = images.at(image_id);
        const auto& cam_from_rig =
            rigs.at(frame.rig_id).cam_from_rigs.at(image.camera_id);

        frame.rig_from_world.translation =
            cam_from_rig.rotation.inverse() *
            (image.cam_from_world.translation - cam_from_rig.translation);
      }

      // STEP 2: Propagate frame pose to all images in frame for consistency
      for (auto& [frame_id, frame] : frames) {
        if (!frame.is_registered) continue;

        for (auto& image_id : frame.image_ids) {
          auto& image = images.at(image_id);
          const auto& cam_from_rig =
              rigs.at(frame.rig_id).cam_from_rigs.at(image.camera_id);

          image.cam_from_world.translation =
              cam_from_rig.rotation * frame.rig_from_world.translation +
              cam_from_rig.translation;
        }
      }
      if (cluster_id != -1)
        //   LOG(INFO) << "Cluster: " << cluster_id
        //             << ", frame numbers: " << frames.size()
        //             << ", Initializing TA in " << run_timer.ElapsedSeconds()
        //             << " seconds";
        // else
        LOG(INFO) << "Initializing TA with LUD-ADMM in "
                  << run_timer.ElapsedSeconds() << " seconds";
      HETA::CalculateResiduals(gt_path, view_graph, images, HETA::OnlyTA);
    }

    if (!options_.opt_mpe.skip_angle_refinement) {
      if (!multi_ta_engine.Refine(view_graph, images, frames, rigs)) {
        return false;
      }
      HETA::CalculateResiduals(gt_path, view_graph, images, HETA::OnlyTA);
    }

    // step2: triangulation
    MultiNormalizeReconstruction(images, tracks, frames, rigs);
    L1Triangulation(images, tracks);
    
    // step3: refine TA
    MultiPositionRefiner mpar_engine(options_.opt_mpr);
    if (!mpar_engine.Solve(view_graph, cameras, images, tracks, frames, rigs)) {
      return false;
    }
    MultiNormalizeReconstruction(images, tracks, frames, rigs);
    AngleRansacTriangulation(images, cameras, tracks, 1.0, true);
    if (!options_.skip_track_selection) {
      SpatialSelectTracks(cameras,
                          images,
                          tracks,
                          options_.spatial_select_num,
                          options_.length_select_num);
      AngleRansacTriangulation(images, cameras, tracks, 1.0, true);
    }
    // HETA::CalculateResiduals(gt_path, view_graph, images, HETA::Both);
    // run_timer.PrintSeconds();
  }

  // getResidentMemoryUsage();
  // HETA::CalculateResiduals(gt_path, view_graph, images, HETA::Both);
  std::vector<double> errors_pre;
  errors_pre.push_back(0.0);
  HETA::CalculateResiduals(gt_path, view_graph, images, HETA::Both,
                           &errors_pre);

  std::vector<double> errors_post;
  if (!options_.skip_bundle_adjustment) {
    if (cluster_id == -1) {
      std::cout << "-------------------------------------" << std::endl;
      std::cout << "Running multiple bundle adjustment ..." << std::endl;
      std::cout << "-------------------------------------" << std::endl;
    }

    if ((options_.skip_position_averaging || cluster_id == -1) &&
        errors_pre.size() > 8) {
      std::ofstream evaluation_file("./evaluations.txt", std::ios::app);
      CHECK(evaluation_file.is_open()) << "Failed to open evaluation file.";
      evaluation_file << "Before BA, rotation error: " << errors_pre[1] << " "
                      << errors_pre[2] << " " << errors_pre[3] << " "
                      << errors_pre[4]
                      << "; translation error: " << errors_pre[5] << " "
                      << errors_pre[6] << " " << errors_pre[7] << " "
                      << errors_pre[8] << "\n";
      evaluation_file.close();
    }

    // colmap::Timer run_timer;
    // run_timer.Start();
    // Undistort images in case all previous steps are skipped
    // Skip images where an undistortion already been done
    // UndistortImages(cameras, images, true);
    // image_t num_img =
    //     view_graph.MultiKeepLargestConnectedComponents(frames, images, rigs);
    // LOG(INFO) << num_img << " / " << images.size()
    //           << " images are within the connected component before bundle "
    //              "adjustment.";

    for (int ite = 0; ite < options_.num_iteration_bundle_adjustment; ite++) {
      if (options_.skip_position_averaging) {
        LOG(INFO) << ite + 1 << " / " << options_.num_iteration_bundle_adjustment
                  << " Final Bundle Adjustment with " << tracks.size() << " tracks.";

        // Step4: retriangulation + track selection for fast BA
        // TrackFilter::FilterTracksByReprojection(
        //     view_graph, cameras, images, tracks,
        //     4.0 * options_.inlier_thresholds.max_reprojection_error);
        
        // L1Triangulation(images, tracks);
        // return true;

        // BundleAdjuster::ParallelSolve(images, cameras, tracks);
        if (!options_.skip_track_selection_final) {
          SpatialSelectTracks(cameras, images, tracks,
                              options_.spatial_select_num,
                              options_.length_select_num);
        }
        if (options_.retri_min_angle != 1.0)
          AngleRansacTriangulation(images, cameras, tracks,
                                   options_.retri_min_angle, true);

        MultiBundleAdjuster ba_engine(options_.opt_ba);
        auto& multi_ba_opt = ba_engine.GetOptions();
        multi_ba_opt.optimize_rotations = false;
        multi_ba_opt.solver_options.max_num_iterations = 50;
        if (!ba_engine.Solve(view_graph, cameras, images, tracks, frames,
                             rigs)) {
          return false;
        }

        multi_ba_opt.optimize_rotations = options_.opt_ba.optimize_rotations;
        if (multi_ba_opt.optimize_rotations &&
            !ba_engine.ContinueSolve(cameras, images, tracks, frames, rigs)) {
          return false;
        }

        errors_post.clear();
        errors_post.push_back(0.0);
        HETA::CalculateResiduals(gt_path, view_graph, images, HETA::Both,
                                 &errors_post);
      } else {
        MultiBundleAdjuster ba_engine(options_.opt_ba);
        auto& multi_ba_opt = ba_engine.GetOptions();

        // Staged bundle adjustment
        // 6.1. First stage: optimize positions only
        multi_ba_opt.optimize_rotations = false;
        if (!ba_engine.Solve(view_graph, cameras, images, tracks, frames,
                             rigs)) {
          return false;
        }
        // LOG(INFO) << "Global bundle adjustment iteration " << ite + 1 << " / "
        //           << options_.num_iteration_bundle_adjustment
        //           << ", stage 1 finished (position only)";
        // HETA::CalculateResiduals(gt_path, view_graph, images, HETA::Both);

        // 6.2. Second stage: optimize rotations if desired
        multi_ba_opt.optimize_rotations = options_.opt_ba.optimize_rotations;
        if (multi_ba_opt.optimize_rotations &&
            !ba_engine.ContinueSolve(cameras, images, tracks, frames, rigs)) {
          return false;
        }
        //  if (multi_ba_opt.optimize_rotations && !ba_engine.Solve(view_graph, cameras, images, tracks, frames,
        //                      rigs)) {
        //   return false;
        // }
        // LOG(INFO) << "Global bundle adjustment iteration " << ite + 1 << " / "
        //           << options_.num_iteration_bundle_adjustment
        //           << ", stage 2 finished";
        if (cluster_id == -1) {
          errors_post.clear();
          errors_post.push_back(0.0);
          HETA::CalculateResiduals(gt_path, view_graph, images, HETA::Both,
                                   &errors_post);
        }
      }

      MultiNormalizeReconstruction(images, tracks, frames, rigs);

      // 6.3. Filter tracks based on the estimation
      // For the filtering, in each round, the criteria for outlier is
      // tightened. If only few tracks are changed, no need to start bundle
      // adjustment right away. Instead, use a more strict criteria to
      // filter
      UndistortImages(cameras, images, true);
      // LOG(INFO) << "Filtering tracks by reprojection ...";

      bool status = true;
      size_t filtered_num = 0;
      while (status && ite < options_.num_iteration_bundle_adjustment) {
        double scaling =
            std::max(options_.num_iteration_bundle_adjustment - ite, 1);
        filtered_num += TrackFilter::FilterTracksByReprojection(
            view_graph, cameras, images, tracks,
            scaling * options_.inlier_thresholds.max_reprojection_error);

        if (filtered_num > 1e-3 * tracks.size()) {
          status = false;
        } else
          ite++;
      }
      if (status) {
        LOG(INFO) << "fewer than 0.1% tracks are filtered, stop the iteration.";
        break;
      }
    }
    // Filter tracks based on the estimation
    UndistortImages(cameras, images, true);
      
    TrackFilter::FilterTracksByReprojection(
        view_graph,
        cameras,
        images,
        tracks,
        options_.inlier_thresholds.max_reprojection_error);
    TrackFilter::FilterTrackTriangulationAngle(
        view_graph,
        images,
        tracks,
        options_.inlier_thresholds.min_triangulation_angle);
    
    // if(cluster_id != -1)
    //   LOG(INFO) << "Cluster " << cluster_id << " has " << tracks.size() << " tracks after BA.";
    // run_timer.PrintSeconds();
  }

  if (options_.skip_position_averaging || cluster_id == -1) {
    if (errors_post.size() > 8) {
      std::ofstream post_evaluation_file("./evaluations.txt",
                                         std::ios::app);
      CHECK(post_evaluation_file.is_open())
          << "Failed to open evaluation file.";
      post_evaluation_file << "After BA, rotation error: " << errors_post[1]
                           << " " << errors_post[2] << " " << errors_post[3]
                           << " " << errors_post[4]
                           << "; translation error: " << errors_post[5] << " "
                           << errors_post[6] << " " << errors_post[7] << " "
                           << errors_post[8] << "\n";
      post_evaluation_file.close();
    }
  }

  // 7. Retriangulation
  if (!options_.skip_retriangulation) {
    std::cout << "-------------------------------------" << std::endl;
    std::cout << "Running retriangulation ..." << std::endl;
    std::cout << "-------------------------------------" << std::endl;
    for (int ite = 0; ite < options_.num_iteration_retriangulation; ite++) {
      colmap::Timer run_timer;
      run_timer.Start();
      RetriangulateTracks(
          options_.opt_triangulator, database, cameras, images, tracks);

      run_timer.PrintSeconds();

      std::cout << "-------------------------------------" << std::endl;
      std::cout << "Running multiple bundle adjustment ..." << std::endl;
      std::cout << "-------------------------------------" << std::endl;
      MultiBundleAdjuster mba_engine(options_.opt_ba);
      if (!mba_engine.Solve(
              view_graph, cameras, images, tracks, frames, rigs)) {
        return false;
      }
      HETA::CalculateResiduals(gt_path, view_graph, images, HETA::Both);
      // Filter tracks based on the estimation
      UndistortImages(cameras, images, true);
      // LOG(INFO) << "Filtering tracks by reprojection ...";
      TrackFilter::FilterTracksByReprojection(
          view_graph,
          cameras,
          images,
          tracks,
          options_.inlier_thresholds.max_reprojection_error);
      if (!mba_engine.Solve(
              view_graph, cameras, images, tracks, frames, rigs)) {
        return false;
      }
      run_timer.PrintSeconds();
      HETA::CalculateResiduals(gt_path, view_graph, images, HETA::Both);
      // HETA::CalculateAUC(gt_path,
      //                    view_graph,
      //                    images,
      //                    std::vector<double>{1.0, 3.0, 5.0, 10.0});
    }

    MultiNormalizeReconstruction(images, tracks, frames, rigs);

    // Filter tracks based on the estimation
    UndistortImages(cameras, images, true);

    // LOG(INFO) << "Filtering tracks by reprojection ...";
    TrackFilter::FilterTracksByReprojection(
        view_graph,
        cameras,
        images,
        tracks,
        options_.inlier_thresholds.max_reprojection_error);
    TrackFilter::FilterTrackTriangulationAngle(
        view_graph,
        images,
        tracks,
        options_.inlier_thresholds.min_triangulation_angle);
    // HETA::CalculateResiduals(gt_path, view_graph, images, HETA::Both);
    // HETA::CalculateAUC(
    //     gt_path, view_graph, images,
    //     std::vector<double>{1.0, 3.0, 5.0, 10.0});
  } else if (!options_.skip_track_selection) {
    tracks = tracks_full;
    AngleRansacTriangulation(images, cameras, tracks, 1.0, true);
    BundleAdjuster::ParallelSolve(images, cameras, tracks);
  }

  if(cluster_id == -1)
    getResidentMemoryUsage();

  // 8. Reconstruction pruning
  if (!options_.skip_pruning) {
    std::cout << "-------------------------------------" << std::endl;
    std::cout << "Running postprocessing ..." << std::endl;
    std::cout << "-------------------------------------" << std::endl;

    colmap::Timer run_timer;
    run_timer.Start();

    // Prune weakly connected images
    PruneWeaklyConnectedImages(images, tracks);

    run_timer.PrintSeconds();
  }

  if (output_path != "") {
    std::string write_rig_path = output_path + "/rigs.txt";
    // LOG(INFO) << "Writing rig results to " << write_rig_path << " ...";
    if (cluster_id >= 0 && cluster_id < static_cast<int>(clusters.size())) {
      write_rig_path =
          output_path + "/rigs-" + std::to_string(cluster_id) + ".txt";
    }
    WriteRigsText(write_rig_path, rigs, rig_cameras);
  }

  return true;
}
}  // namespace MGSfM
