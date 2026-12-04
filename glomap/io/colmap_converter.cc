#include "glomap/io/colmap_converter.h"
#include "colmap/scene/scene_clustering.h"
#include "glomap/math/two_view_geometry.h"
#include <map>
#include <filesystem>

namespace glomap {

void ConvertGlomapToColmapImage(const Image& image,
                                colmap::Image& image_colmap,
                                bool keep_points) {
  image_colmap.SetImageId(image.image_id);
  image_colmap.SetCameraId(image.camera_id);
  image_colmap.SetName(image.file_name);
  if (image.is_registered) {
    image_colmap.SetCamFromWorld(image.cam_from_world);
  }

  if (keep_points) {
    image_colmap.SetPoints2D(image.features);
  }
}

void ConvertGlomapToColmap(const std::unordered_map<camera_t, Camera>& cameras,
                           const std::unordered_map<image_t, Image>& images,
                           const std::unordered_map<track_t, Track>& tracks,
                           colmap::Reconstruction& reconstruction,
                           int cluster_id,
                           bool include_image_points) {
  // Clear the colmap reconstruction
  reconstruction = colmap::Reconstruction();

  // Add cameras
  for (const auto& [camera_id, camera] : cameras) {
    if (static_cast<int>(camera.model_id) == -1 ||
        camera_id == colmap::kInvalidCameraId)
      continue;
    reconstruction.AddCamera(camera);
  }

  // Prepare the 2d-3d correspondences
  size_t min_supports = 2;
  std::unordered_map<image_t, std::vector<track_t>> image_to_point3D;
  if (tracks.size() > 0 || include_image_points) {
    // Initialize every point to corresponds to invalid point
    for (auto& [image_id, image] : images) {
      if (!image.is_registered ||
          (cluster_id != -1 && image.cluster_id != cluster_id))
        continue;
      image_to_point3D[image_id] =
          std::vector<track_t>(image.features.size(), -1);
    }

    if (tracks.size() > 0) {
      for (auto& [track_id, track] : tracks) {
        if (track.observations.size() < min_supports) {
          continue;
        }
        for (auto& observation : track.observations) {
          if (image_to_point3D.find(observation.first) !=
              image_to_point3D.end()) {
            image_to_point3D[observation.first][observation.second] = track_id;
          }
        }
      }
    }
  }

  // Add points
  for (const auto& [track_id, track] : tracks) {
    colmap::Point3D colmap_point;
    colmap_point.xyz = track.xyz;
    colmap_point.color = track.color;
    colmap_point.error = 0;

    // Add track element
    for (auto& observation : track.observations) {
      const Image& image = images.at(observation.first);
      if (!image.is_registered ||
          (cluster_id != -1 && image.cluster_id != cluster_id))
        continue;
      colmap::TrackElement colmap_track_el;
      colmap_track_el.image_id = observation.first;
      colmap_track_el.point2D_idx = observation.second;

      colmap_point.track.AddElement(colmap_track_el);
    }

    if (track.observations.size() < min_supports) continue;

    colmap_point.track.Compress();
    reconstruction.AddPoint3D(track_id, std::move(colmap_point));
  }

  // Add images
  for (const auto& [image_id, image] : images) {
    if (!image.is_registered ||
        (cluster_id != -1 && image.cluster_id != cluster_id))
      continue;

    colmap::Image image_colmap;
    bool keep_points =
        image_to_point3D.find(image_id) != image_to_point3D.end();
    ConvertGlomapToColmapImage(image, image_colmap, keep_points);
    if (keep_points) {
      std::vector<track_t>& track_ids = image_to_point3D[image_id];
      for (size_t i = 0; i < image.features.size(); i++) {
        if (track_ids[i] != -1) {
          image_colmap.SetPoint3DForPoint2D(i, track_ids[i]);
        }
      }
    }

    reconstruction.AddImage(std::move(image_colmap));
  }

  reconstruction.UpdatePoint3DErrors();
}

void ConvertColmapToGlomap(const colmap::Reconstruction& reconstruction,
                           std::unordered_map<camera_t, Camera>& cameras,
                           std::unordered_map<image_t, Image>& images,
                           std::unordered_map<track_t, Track>& tracks) {
  using MultiIndex = std::pair<frame_t, rig_t>;
  std::unordered_map<std::string, MultiIndex> images_indices;
  for (const auto& [image_id, image] : images) {
    images_indices[image.file_name] =
        std::make_pair(image.frame_id, image.rig_id);
  }
  // Clear the glomap reconstruction
  cameras.clear();
  images.clear();

  // Add cameras
  for (const auto& [camera_id, camera] : reconstruction.Cameras()) {
    cameras[camera_id] = camera;
  }

  for (auto& [image_id, image_colmap] : reconstruction.Images()) {
    auto ite = images.insert(std::make_pair(image_colmap.ImageId(),
                                            Image(image_colmap.ImageId(),
                                                  image_colmap.CameraId(),
                                                  image_colmap.Name())));

    Image& image = ite.first->second;
    image.is_registered = image_colmap.HasPose();
    if (image_colmap.HasPose()) {
      image.cam_from_world = static_cast<Rigid3d>(image_colmap.CamFromWorld());
    }
    image.features.clear();
    image.features.reserve(image_colmap.NumPoints2D());

    for (auto& point2D : image_colmap.Points2D()) {
      image.features.push_back(point2D.xy);
    }
    auto it = images_indices.find(image_colmap.Name());
    if (it != images_indices.end()) {
      image.frame_id = it->second.first;
      image.rig_id = it->second.second;
    }
  }

  ConvertColmapPoints3DToGlomapTracks(reconstruction, tracks);
}

void ConvertColmapPoints3DToGlomapTracks(
    const colmap::Reconstruction& reconstruction,
    std::unordered_map<track_t, Track>& tracks) {
  // Read tracks
  tracks.clear();
  tracks.reserve(reconstruction.NumPoints3D());

  auto& points3D = reconstruction.Points3D();
  for (auto& [point3d_id, point3D] : points3D) {
    Track track;
    const colmap::Track& track_colmap = point3D.track;
    track.xyz = point3D.xyz;
    track.color = point3D.color;
    track.track_id = point3d_id;
    track.is_initialized = true;

    const std::vector<colmap::TrackElement>& elements = track_colmap.Elements();
    track.observations.reserve(track_colmap.Length());
    for (auto& element : elements) {
      track.observations.push_back(
          Observation(element.image_id, element.point2D_idx));
    }

    tracks.insert(std::make_pair(point3d_id, track));
  }
}

// For ease of debug, go through the database twice: first extract the available
// pairs, then read matches from pairs.
void ConvertDatabaseToGlomap(const colmap::Database& database,
                             ViewGraph& view_graph,
                             std::unordered_map<camera_t, Camera>& cameras,
                             std::unordered_map<image_t, Image>& images) {
  // Add the images
  std::vector<colmap::Image> images_colmap = database.ReadAllImages();
  image_t counter = 0;
  const uint32_t print_counter =
      std::max<uint32_t>(images_colmap.size() / 10, 1);
  for (auto& image : images_colmap) {
    if ((counter + 1) % print_counter == 0 ||
        counter == images_colmap.size() - 1)
      std::cout << "\r Loading Images " << counter + 1 << " / "
                << images_colmap.size() << std::flush;
    counter++;

    const image_t image_id = image.ImageId();
    if (image_id == colmap::kInvalidImageId) continue;
    auto ite = images.insert(std::make_pair(
        image_id, Image(image_id, image.CameraId(), image.Name())));
    // Pose priors are not always available in COLMAP databases, and the
    // default behavior is to leave the camera pose uninitialized.
    ite.first->second.cam_from_world = Rigid3d();
  }
  std::cout << std::endl;

  // Read keypoints
  for (auto& [image_id, image] : images) {
    const colmap::FeatureKeypoints keypoints = database.ReadKeypoints(image_id);
    const int num_keypoints = keypoints.size();
    image.features.resize(num_keypoints);
    for (int i = 0; i < num_keypoints; i++) {
      image.features[i] = Eigen::Vector2d(keypoints[i].x, keypoints[i].y);
    }
  }

  // Add the cameras
  std::vector<colmap::Camera> cameras_colmap = database.ReadAllCameras();
  for (auto& camera : cameras_colmap) {
    cameras[camera.camera_id] = camera;
  }

  // Add the matches
  std::vector<std::pair<colmap::image_pair_t, colmap::FeatureMatches>>
      all_matches = database.ReadAllMatches();

  // Go through all matches and store the matche with enough observations in the
  // view_graph
  size_t invalid_count = 0;
  std::unordered_map<image_pair_t, ImagePair>& image_pairs =
      view_graph.image_pairs;
  const uint32_t print_id = std::max<uint32_t>(all_matches.size() / 10, 1);
  for (size_t match_idx = 0; match_idx < all_matches.size(); match_idx++) {
    if ((match_idx + 1) % print_id == 0 || match_idx == all_matches.size() - 1)
      std::cout << "\r Loading Image Pair " << match_idx + 1 << " / "
                << all_matches.size() << std::flush;
    // Read the image pair from COLMAP database
    colmap::image_pair_t pair_id = all_matches[match_idx].first;
    std::pair<colmap::image_t, colmap::image_t> image_pair_colmap =
        database.PairIdToImagePair(pair_id);
    colmap::image_t image_id1 = image_pair_colmap.first;
    colmap::image_t image_id2 = image_pair_colmap.second;

    colmap::FeatureMatches& feature_matches = all_matches[match_idx].second;

    // Initialize the image pair
    auto ite = image_pairs.insert(
        std::make_pair(ImagePair::ImagePairToPairId(image_id1, image_id2),
                       ImagePair(image_id1, image_id2)));
    ImagePair& image_pair = ite.first->second;

    colmap::TwoViewGeometry two_view =
        database.ReadTwoViewGeometry(image_id1, image_id2);

    // If the image is marked as invalid or watermark, then skip
    if (two_view.config == colmap::TwoViewGeometry::UNDEFINED ||
        two_view.config == colmap::TwoViewGeometry::DEGENERATE ||
        two_view.config == colmap::TwoViewGeometry::WATERMARK ||
        two_view.config == colmap::TwoViewGeometry::MULTIPLE) {
      image_pair.is_valid = false;
      invalid_count++;
      continue;
    }

    // Collect the fundemental matrices
    if (two_view.config == colmap::TwoViewGeometry::UNCALIBRATED) {
      image_pair.F = two_view.F;
    } else if (two_view.config == colmap::TwoViewGeometry::CALIBRATED) {
      FundamentalFromMotionAndCameras(
          cameras.at(images.at(image_pair.image_id1).camera_id),
          cameras.at(images.at(image_pair.image_id2).camera_id),
          two_view.cam2_from_cam1,
          &image_pair.F);
    } else if (two_view.config == colmap::TwoViewGeometry::PLANAR ||
               two_view.config == colmap::TwoViewGeometry::PANORAMIC ||
               two_view.config ==
                   colmap::TwoViewGeometry::PLANAR_OR_PANORAMIC) {
      image_pair.H = two_view.H;
      image_pair.F = two_view.F;
    }
    image_pair.config = two_view.config;

    // Collect the matches
    image_pair.matches = Eigen::MatrixXi(feature_matches.size(), 2);

    std::vector<Eigen::Vector2d>& keypoints1 =
        images[image_pair.image_id1].features;
    std::vector<Eigen::Vector2d>& keypoints2 =
        images[image_pair.image_id2].features;

    feature_t count = 0;
    for (int i = 0; i < feature_matches.size(); i++) {
      colmap::point2D_t point2D_idx1 = feature_matches[i].point2D_idx1;
      colmap::point2D_t point2D_idx2 = feature_matches[i].point2D_idx2;
      if (point2D_idx1 != colmap::kInvalidPoint2DIdx &&
          point2D_idx2 != colmap::kInvalidPoint2DIdx) {
        if (keypoints1.size() <= point2D_idx1 ||
            keypoints2.size() <= point2D_idx2)
          continue;
        image_pair.matches.row(count) << point2D_idx1, point2D_idx2;
        count++;
      }
    }
    image_pair.matches.conservativeResize(count, 2);
  }
  std::cout << std::endl;

  LOG(INFO) << "Pairs read done. " << invalid_count << " / "
            << view_graph.image_pairs.size() << " are invalid";
}

void SplitDatabaseToClusters(const colmap::Database& database,
                             ViewGraph& view_graph,
                             std::unordered_map<camera_t, Camera>& cameras,
                             std::unordered_map<image_t, Image>& images,
                             std::vector<std::set<std::string>>& clusters,
                             double min_overlap_ratio,
                             int image_overlap,
                             int leaf_max_num_images,
                             int& num_of_overlap_images,
                            int cluster_mode) {
  int num_of_cameras = cameras.size();
  int num_of_refs = images.size() / num_of_cameras;
  LOG(INFO) << "Number of cameras: " << num_of_cameras
            << " Number of reference images per camera: " << num_of_refs;

  // Step0: Map rig_name to map camera_name to camera_id
  std::unordered_map<frame_t, Frame> frames;
  std::unordered_map<rig_t, Rig> rigs;
  std::unordered_map<camera_t, std::pair<std::string, std::string>> rig_cameras;
  // map rig_name to map timestamp to image_id
  std::map<std::string, std::map<std::string, std::vector<image_t>>> rig_frames;
  {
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
        auto it_frame = frames
                            .emplace(frame_id, Frame(frame_id, rig_id,
                                                     rig_name + timestamp))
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
  }

  if (cluster_mode == 0) {
    LOG(INFO) << "Sequential + Loop-Enable Clustering";
    size_t num_max_leaf = leaf_max_num_images;
    size_t num_clusters = num_of_refs / num_max_leaf + 1; 
    num_clusters = num_clusters > 2 ? num_clusters : 2; // at least 2 clusters
    size_t num_overlap = image_overlap; // number of overlapping images between clusters
    clusters.resize(num_clusters);

    std::vector<std::pair<int, int>> cluster_ranges;
    cluster_ranges.reserve(num_clusters);
    int interval = num_of_refs / num_clusters;

    std::map<image_t, int> image_cluster_id;
    for (size_t i = 0; i < num_clusters; ++i) {
      int start = i * int(interval) + 1;
      int end = (i + 1) * int(interval);
      if (i == num_clusters - 1) {
        end = num_of_refs;
      }

      for (size_t j = start; j <= end; ++j) {
        image_cluster_id[j] = i;
      }

      if (i == 0) {
        end += num_overlap / 2;  // First cluster takes some overlap
      } else {
        start -= num_overlap / 2;  // Other clusters start before the end of the previous
      }

      cluster_ranges.emplace_back(start, end);
      LOG(INFO) << "Cluster (ori) " << i << ": " << start << " to " << end
                << ", Plus overlap: " << start << " to " << end;
    }

    std::map<std::string, int> image_name_to_cluster_id;
    for (size_t i = 0; i < num_clusters; ++i) {
      size_t start = cluster_ranges[i].first;
      size_t end = cluster_ranges[i].second;
      for (size_t j = start; j <= end; ++j) {
        frame_t frame_id = images[j].frame_id;
        for (auto& image : images) {
          if (image.second.frame_id == frame_id) {
            clusters[i].insert(image.second.file_name);
            image_name_to_cluster_id[image.second.file_name] = i;
          }
        }
        // for (size_t cam = 0; cam < num_of_cameras; cam++) {
        //   image_t image_id_cam = j + cam * num_of_refs;
        //   if (images.size() >= image_id_cam) {
        //     clusters[i].insert(images[image_id_cam].file_name);
        //     image_name_to_cluster_id[images[image_id_cam].file_name] = i;
        //   }
        // }
      }
    }

    // not inter-connected, combine to other clusters
    std::vector<std::set<std::string>> new_merge_clusters;
    size_t num_valid_clusters = 0;
    {
      std::map<int, bool> cluster_validity;
      std::vector<std::set<std::string>> new_clusters;
      int cluster_new_id = clusters.size();
      for (int cluster_id = 0; cluster_id < static_cast<int>(clusters.size());
           cluster_id++) {
        ViewGraph local_view_graph;
        for (const auto& [pair_id, image_pair] : view_graph.image_pairs) {
          if (image_pair.is_valid == false) continue;
          if (clusters[cluster_id].count(
                  images[image_pair.image_id1].file_name) == 0 ||
              clusters[cluster_id].count(
                  images[image_pair.image_id2].file_name) == 0) {
            continue;
          } else {
            local_view_graph.image_pairs.insert(
                std::make_pair(pair_id, image_pair));
          }
        }

        std::unordered_map<image_t, Image> local_images;
        for (auto& image_name : clusters[cluster_id]) {
          for (const auto& [image_id, image] : images) {
            if (image.file_name == image_name) {
              Image local_image = image;
              local_image.is_registered = true;
              local_images.insert(std::make_pair(image_id, local_image));
              break;
            }
          }
        }

        int num_inter_clusters = 0;
        int num_cc_frames = 0;
        {
          ViewGraph frame_graph;
          std::unordered_map<image_t, Image> frame_images;
          std::unordered_map<frame_t, Frame> local_frames;
          for (const auto& [pair_id, image_pair] : local_view_graph.image_pairs) {
            if (!image_pair.is_valid) continue;
            image_t frame_id1 = images.at(image_pair.image_id1).frame_id;
            image_t frame_id2 = images.at(image_pair.image_id2).frame_id;
            local_frames.emplace(frame_id1, Frame());

            if (frame_id1 != frame_id2)
              local_frames.emplace(frame_id2, Frame());
          }

          frame_images.reserve(local_frames.size());
          for (const auto& [pair_id, image_pair] : local_view_graph.image_pairs) {
            if (!image_pair.is_valid) continue;
            image_t frame_id1 = images.at(image_pair.image_id1).frame_id;
            image_t frame_id2 = images.at(image_pair.image_id2).frame_id;
            if (frame_id1 == frame_id2) continue;
            if (frame_id1 > frame_id2) std::swap(frame_id1, frame_id2);
            frame_graph.image_pairs.emplace(
                ImagePair::ImagePairToPairId(frame_id1, frame_id2),
                ImagePair(frame_id1, frame_id2));
            frame_images.emplace(frame_id1, Image(frame_id1, -1, ""));
            frame_images.emplace(frame_id2, Image(frame_id2, -1, ""));
          }
          // Only filter disconnected reference images
          num_cc_frames =
              frame_graph.KeepLargestConnectedComponents(frame_images);
          if (num_cc_frames == local_frames.size())
            num_inter_clusters = 1;
          else {
            num_inter_clusters =
                local_view_graph.MarkConnectedComponents(local_images);
          }
        }

        if (num_inter_clusters == 1) {
          cluster_validity[cluster_id] = true;
          LOG(INFO) << "Cluster " << cluster_id << " is inter-fully-connected."
            << " with " << num_cc_frames << " frames.";
        }

        if (num_inter_clusters > 1) {
          cluster_validity[cluster_id] = false;
          LOG(INFO) << "Cluster " << cluster_id
                    << " is not inter-connected, with " << num_inter_clusters
                    << " inter-clusters.";

          std::map<int, std::set<std::string>> inter_cluster_images;
          for (size_t inter_cluster_id = 0;
               inter_cluster_id < num_inter_clusters; inter_cluster_id++) {
            for (auto& [image_id, image] : local_images) {
              if (image.cluster_id == inter_cluster_id) {
                inter_cluster_images[inter_cluster_id].insert(image.file_name);
              }
            }
          }
          for (auto& inter_cluster : inter_cluster_images) {
            if (inter_cluster.second.size() < 6) {
              LOG(INFO) << "Inter-cluster " << inter_cluster.first << " has "
                        << inter_cluster.second.size() << " images; "
                        << " less than 6.";
              continue;
            }

            if (inter_cluster.second.size() >= 128) {
              // new_clusters.emplace_back(inter_cluster.second);
              std::set<std::string> inter_cluster_names;
              for (auto& image_name : inter_cluster.second) {
                for (const auto& [image_id, image] : images) {
                  if (image.file_name == image_name) {
                    frame_t frame_id = image.frame_id;
                    for (auto& image : images) {
                      if (image.second.frame_id == frame_id) {
                        inter_cluster_names.insert(image.second.file_name);
                      }
                    }
                    // frame_t f_id = image.frame_id;
                    
                    // for (size_t cam = 0; cam < num_of_cameras; cam++) {
                    //   image_t image_id_cam = f_id + cam * num_of_refs;
                    //   if (images.size() >= image_id_cam) {
                    //     inter_cluster_names.insert(
                    //         images[image_id_cam].file_name);
                    //   }
                    // }
                    break;
                  }
                }
              }
              new_clusters.emplace_back(inter_cluster_names);
              LOG(INFO) << "Inter-cluster " << inter_cluster.first
                        << " is large, with " << inter_cluster.second.size()
                        << " images.";
              continue;
            }

            if (inter_cluster.second.size() >= 6) {
              for (const auto& [pair_id, image_pair] : view_graph.image_pairs) {
                if (image_pair.is_valid == false) continue;
                if (inter_cluster.second.count(
                        images[image_pair.image_id1].file_name) > 0 &&
                    inter_cluster.second.count(
                        images[image_pair.image_id2].file_name) > 0) {
                  continue;
                } else if (inter_cluster.second.count(
                               images[image_pair.image_id1].file_name) > 0) {
                  int other_cluster_id =
                      image_name_to_cluster_id[images[image_pair.image_id2]
                                                   .file_name];
                  if (other_cluster_id != cluster_id) {
                    // LOG(INFO) << "Move image " <<
                    // images[image_pair.image_id1].file_name
                    // << " from cluster " << cluster_id << " to cluster " <<
                    // other_cluster_id;
                    // clusters[cluster_id].erase(images[image_pair.image_id1].file_name);
                    clusters[other_cluster_id].insert(
                        images[image_pair.image_id1].file_name);
                    
                    frame_t frame_id = images[image_pair.image_id1].frame_id;
                    for (auto& image : images) {
                      if (image.second.frame_id == frame_id) {
                        clusters[other_cluster_id].insert(image.second.file_name);
                        image_name_to_cluster_id[image.second.file_name] =
                            other_cluster_id;
                      }
                    }

                    //frame_t f_id = images[image_pair.image_id1].frame_id;
                    // for (size_t cam = 0; cam < num_of_cameras; cam++) {
                    //   image_t image_id_cam = f_id + cam * num_of_refs;
                    //   if (images.size() >= image_id_cam) {
                    //     clusters[other_cluster_id].insert(
                    //         images[image_id_cam].file_name);
                    //     image_name_to_cluster_id[images[image_id_cam]
                    //                                  .file_name] =
                    //         other_cluster_id;
                    //   }
                    // }
                  }
                } else if (inter_cluster.second.count(
                               images[image_pair.image_id2].file_name) > 0) {
                  int other_cluster_id =
                      image_name_to_cluster_id[images[image_pair.image_id1]
                                                   .file_name];
                  if (other_cluster_id != cluster_id) {
                    // LOG(INFO) << "Move image "
                    //           << images[image_pair.image_id2].file_name
                    //           << " from cluster " << cluster_id
                    //           << " to cluster " << other_cluster_id;
                    // clusters[cluster_id].erase(images[image_pair.image_id2].file_name);
                    clusters[other_cluster_id].insert(
                        images[image_pair.image_id2].file_name);
                    
                        frame_t frame_id = images[image_pair.image_id2].frame_id;
                    for (auto& image : images) {
                      if (image.second.frame_id == frame_id) {
                        clusters[other_cluster_id].insert(image.second.file_name);
                        image_name_to_cluster_id[image.second.file_name] =
                            other_cluster_id;
                      }
                    }
                        // frame_t f_id = images[image_pair.image_id2].frame_id;
                    // for (size_t cam = 0; cam < num_of_cameras; cam++) {
                    //   image_t image_id_cam = f_id + cam * num_of_refs;
                    //   if (images.size() >= image_id_cam) {
                    //     clusters[other_cluster_id].insert(
                    //         images[image_id_cam].file_name);
                    //     image_name_to_cluster_id[images[image_id_cam]
                    //                                  .file_name] =
                    //         other_cluster_id;
                    //   }
                    // }
                  }
                }
              }
            }
          }
        }
      }

      for (auto& [cluster_id, is_valid] : cluster_validity) {
        if (is_valid == true) {
          num_valid_clusters++;
          new_merge_clusters.push_back(clusters[cluster_id]);
        }
      }

      for (size_t i = 0; i < new_clusters.size(); ++i) {
        new_merge_clusters.push_back(new_clusters[i]);
      }
    }

    if (new_merge_clusters.size() != 0 && num_valid_clusters != clusters.size()) {
      clusters.clear();
      image_cluster_id.clear();
      clusters.resize(new_merge_clusters.size());
      for (size_t i = 0; i < new_merge_clusters.size(); ++i) {
        clusters[i] = new_merge_clusters[i];
        LOG(INFO) << "Cluster " << i << " has " << clusters[i].size()
                  << " images, redefine image_cluster_id.";
        for (auto& image_name : clusters[i]) {
          for (const auto& [image_id, image] : images) {
            if (image.file_name == image_name) {
              image_cluster_id[image.frame_id] = i;
              break;
            }
          }
        }
      }
    }

    // adding some looping
    std::vector<std::pair<image_pair_t, int>> two_geo_num_inliers =
        database.ReadTwoViewGeometryNumInliers();
    std::map<colmap::image_pair_t, int> two_geo_num_inliers_map;
    for (const auto& [pair_id, num_inliers] : two_geo_num_inliers) {
      two_geo_num_inliers_map[pair_id] = num_inliers;
    }

    std::map<image_t, std::vector<std::pair<image_t, int>>> adjacency_list;
    for (auto& [pair_id, image_pair] : view_graph.image_pairs) {
      if (image_pair.is_valid == false) continue;
      if (image_pair.inliers.size() <= 30) continue;

      adjacency_list[image_pair.image_id1].emplace_back(
          image_pair.image_id2, image_pair.inliers.size());
      adjacency_list[image_pair.image_id2].emplace_back(
          image_pair.image_id1, image_pair.inliers.size());
    }

    std::map<image_t, std::set<image_t>> image_adjacency_list;
    for (auto& adj_image : adjacency_list) {
      if (adj_image.second.empty()) continue;
      for (auto& [neighbor, weight] : adj_image.second) {
        image_adjacency_list[adj_image.first].insert(neighbor);
      }
    }

    std::map<image_t, std::vector<image_t>> image_adjacency_vec;
    for (const auto& [ref_id, adj_imgs] : image_adjacency_list) {
      for (auto& adj_img : adj_imgs) {
        image_adjacency_vec[ref_id].push_back(adj_img);
      }
    }

    std::map<image_pair_t, int> loop_image_weights;
    std::map<image_pair_t, std::set<image_t>> loop_cluster_refs;
    for (auto& [pair_id, image_pair] : view_graph.image_pairs) {
      if (image_pair.is_valid == false) continue;

      int ref_1 = images[image_pair.image_id1].frame_id;
      int ref_2 = images[image_pair.image_id2].frame_id;
      int diff = ref_2 - ref_1 > 0 ? ref_2 - ref_1 : ref_1 - ref_2;
      if (image_cluster_id[ref_1] == image_cluster_id[ref_2]) continue;

      if (diff > num_overlap) {
        std::vector<image_t>& adj_img_1 =
            image_adjacency_vec[image_pair.image_id1];
        std::vector<image_t>& adj_img_2 =
            image_adjacency_vec[image_pair.image_id2];
        std::vector<image_t> intersection;
        std::set_intersection(adj_img_1.begin(), adj_img_1.end(),
                              adj_img_2.begin(), adj_img_2.end(),
                              std::back_inserter(intersection));
        std::vector<image_t> union_set;
        std::set_union(adj_img_1.begin(), adj_img_1.end(), adj_img_2.begin(),
                       adj_img_2.end(), std::back_inserter(union_set));
        double ratio = 0.0;
        if (!union_set.empty()) {
          ratio = static_cast<double>(intersection.size()) / union_set.size();
        }

        if (ratio < min_overlap_ratio || union_set.size() < 8) {
          continue;
        } else {
          loop_image_weights[colmap::Database::ImagePairToPairId(ref_1,
                                                                 ref_2)] += 1;
          int cluster_id_1 = image_cluster_id[ref_1];
          int cluster_id_2 = image_cluster_id[ref_2];
          loop_cluster_refs[colmap::Database::ImagePairToPairId(cluster_id_1, cluster_id_2)]
              .insert(ref_1);
          loop_cluster_refs[colmap::Database::ImagePairToPairId(cluster_id_1, cluster_id_2)]
              .insert(ref_2);
        }
      }
    }
    LOG(INFO) << loop_image_weights.size() << " overlapping ref edges";
    num_of_overlap_images = (int)(loop_image_weights.size());

    for (auto& loop_ref : loop_cluster_refs) {
      std::pair<image_t, image_t> pair_ids =
          colmap::Database::PairIdToImagePair(loop_ref.first);
      int cluster_id_1 = pair_ids.first;
      int cluster_id_2 = pair_ids.second;

      for (auto& ref : loop_ref.second) {
        for (auto& image : images) {
          if (image.second.frame_id == ref) {
            clusters[cluster_id_1].insert(image.second.file_name);
            clusters[cluster_id_2].insert(image.second.file_name);
          }
        }
        // for (size_t cam = 0; cam < num_of_cameras; cam++) {
        //   image_t image_id_cam = ref + cam * num_of_refs;
        //   if (images.size() >= image_id_cam) {
        //     clusters[cluster_id_1].insert(images[image_id_cam].file_name);
        //     clusters[cluster_id_2].insert(images[image_id_cam].file_name);
        //   }
        // }
      }
      LOG(INFO) << cluster_id_1 << " and " << cluster_id_2 << " has " << loop_ref.second.size()
                << " overlapping edges";
    }

    for (size_t i = 0; i < clusters.size(); i++) {
      std::set<frame_t> cluster_frames;
      for (auto& image_name : clusters[i]) {
        for (const auto& [image_id, image] : images) {
          if (image.file_name == image_name) {
            cluster_frames.insert(image.frame_id);
            break;
          }
        }
      }
      LOG(INFO) << "Cluster " << i << " has "
                << clusters[i].size() << " images, "
                << cluster_frames.size() << " frames.";
    }
  }

  if (cluster_mode == 1) {
    std::vector<std::pair<image_pair_t, int>> two_geo_num_inliers =
        database.ReadTwoViewGeometryNumInliers();
    std::map<colmap::image_pair_t, int> two_geo_num_inliers_map;
    for (const auto& [pair_id, num_inliers] : two_geo_num_inliers) {
      two_geo_num_inliers_map[pair_id] = num_inliers;
    }
    std::map<image_t, std::vector<std::pair<image_t, int>>> adjacency_list;
    for (auto& [pair_id, num_inliers] : two_geo_num_inliers) {
      std::pair<image_t, image_t> image_pair_ids = colmap::Database::PairIdToImagePair(pair_id);
      // if(num_inliers < 30) continue;
      if (images.count(image_pair_ids.first) == 0 || images.count(image_pair_ids.second) == 0)
        continue;

      adjacency_list[image_pair_ids.first].emplace_back(
          image_pair_ids.second, num_inliers);
      adjacency_list[image_pair_ids.second].emplace_back(
          image_pair_ids.first, num_inliers);
    }

    std::map<image_t, std::vector<image_t>> image_adjacency_vec;
    for (auto& adj_image : adjacency_list) {
      if (adj_image.second.empty()) continue;
      for (auto& [neighbor, weight] : adj_image.second) {
        image_adjacency_vec[adj_image.first].push_back(neighbor);
      }
    }

    LOG(INFO) << "Hierarchical clustering";
    ViewGraph frame_graph;
    std::unordered_map<image_pair_t, ImagePair>& rig_pairs =
        frame_graph.image_pairs;

    std::vector<std::pair<image_t, image_t>> rig_edges;
    std::map<std::pair<image_t, image_t>, int> rig_edge_weights;
    std::vector<int> rig_weights;
    std::set<image_t> ref_ids;
    std::unordered_map<image_t, Image> frame_images;
    frame_images.reserve(num_of_refs);

    std::map<image_t, std::set<image_t>> ref_adjacency_list;
    // int max_difference_between_frames = 6;
    // double min_overlap_frame_ratio = min_overlap_ratio;
    // LOG(INFO) << "Max difference between frames: "
    //           << max_difference_between_frames
    //           << " Min overlap ratio: " << min_overlap_ratio;
    // for (auto& [pair_id, image_pair] : view_graph.image_pairs)
    for (auto& [pair_id, num_inliers] : two_geo_num_inliers_map) {
      // if (image_pair.is_valid == false) continue;  // newly add
      std::pair<image_t, image_t> image_pair_ids =
          colmap::Database::PairIdToImagePair(pair_id);
      if (images.count(image_pair_ids.first) == 0 ||
          images.count(image_pair_ids.second) == 0)
        continue;

      int ref_1 = images[image_pair_ids.first].frame_id;
      int ref_2 = images[image_pair_ids.second].frame_id;
      int diff = ref_2 - ref_1 > 0 ? ref_2 - ref_1 : ref_1 - ref_2;

      // if (diff > max_difference_between_frames) {
      //   std::vector<image_t>& adj_img_1 =
      //       image_adjacency_vec[image_pair_ids.first];
      //   std::vector<image_t>& adj_img_2 =
      //       image_adjacency_vec[image_pair_ids.second];
      //   std::vector<image_t> intersection;
      //   std::set_intersection(adj_img_1.begin(), adj_img_1.end(),
      //                         adj_img_2.begin(), adj_img_2.end(),
      //                         std::back_inserter(intersection));
      //   std::vector<image_t> union_set;
      //   std::set_union(adj_img_1.begin(), adj_img_1.end(), adj_img_2.begin(),
      //                  adj_img_2.end(), std::back_inserter(union_set));
      //   double ratio = 0.0;
      //   if (!union_set.empty()) {
      //     ratio = static_cast<double>(intersection.size()) / union_set.size();
      //   }
      //   // 0.6
      //   if (ratio < min_overlap_frame_ratio) {
      //     continue;
      //   }
      // }

      if (ref_1 != ref_2) {
        if (ref_1 < ref_2) {
          rig_edge_weights[std::make_pair(ref_1, ref_2)] += 1;  // 1
        } else {
          rig_edge_weights[std::make_pair(ref_2, ref_1)] += 1;  // 1
        }
        frame_images.emplace(ref_1, Image(ref_1, -1, ""));
        frame_images.emplace(ref_2, Image(ref_2, -1, ""));
        ref_ids.insert(ref_1);
        ref_ids.insert(ref_2);
      }
    }

    for (auto& [pair, weight] : rig_edge_weights) {
      std::pair<image_t, image_t> pair_edge = pair;
      rig_edges.push_back(pair_edge);
      rig_weights.push_back(weight);
      rig_pairs.insert(
          std::make_pair(ImagePair::ImagePairToPairId(pair.first, pair.second),
                         ImagePair(pair.first, pair.second)));
    }

    frame_graph.KeepLargestConnectedComponents(frame_images);
    LOG(INFO) << frame_images.size() << " frames with " << rig_edges.size()
              << " edges kept, " << frame_graph.num_images
              << " frames left after keeping lcc, start clustering";

    colmap::SceneClustering::Options options;
    options.branching = 2;  // Set the branching factor for clustering
    options.leaf_max_num_images =
        leaf_max_num_images;  // maximum number of images in a leaf cluster 500
    options.image_overlap = image_overlap;  // number of overlapping images between clusters
    if (num_of_refs < leaf_max_num_images) {
      options.leaf_max_num_images = num_of_refs - 1;
    }
    options.is_hierarchical = true;  // Use hierarchical clustering

    colmap::SceneClustering scene_clustering(options);
    scene_clustering.Partition(rig_edges, rig_weights);
    auto leaf_clusters = scene_clustering.GetLeafClusters();
    size_t total_num_images = 0;
    clusters.resize(leaf_clusters.size());
    std::map<int, std::set<image_t>> cluster_ids;
    std::map<image_t, int> image_cluster_id;
    for (size_t i = 0; i < leaf_clusters.size(); ++i) {
      total_num_images += leaf_clusters[i]->image_ids.size();
      // LOG(INFO) << colmap::StringPrintf("  Cluster %d with %d images", i + 1,
      //                                   leaf_clusters[i]->image_ids.size());
      for (const auto& image_id : leaf_clusters[i]->image_ids) {
        frame_t frame_id = images[image_id].frame_id;
        for (auto& image : images) {
          if(image.second.frame_id == frame_id) {
            cluster_ids[i].insert(image.first);
            image_cluster_id[frame_id] = i;
          }
        }
      }
    }

    
    for (const auto& [cluster_id, image_ids] : cluster_ids) {
      ViewGraph local_frame_graph;
      std::unordered_map<image_pair_t, ImagePair>& local_rig_pairs =
          local_frame_graph.image_pairs;
      std::unordered_map<image_t, Image> local_frame_images;
      local_frame_images.reserve(image_ids.size());
      std::map<std::pair<image_t, image_t>, int> local_rig_edge_weights;
      for (auto& [pair_id, image_pair] : view_graph.image_pairs) {
        if (image_pair.is_valid == false) continue;
        if (image_ids.count(image_pair.image_id1) == 0 ||
            image_ids.count(image_pair.image_id2) == 0)
          continue;

        int ref_1 = images[image_pair.image_id1].frame_id;
        int ref_2 = images[image_pair.image_id2].frame_id;
        if (ref_1 != ref_2) {
          if (ref_1 < ref_2) {
            local_rig_edge_weights[std::make_pair(ref_1, ref_2)] +=
                1;  // std::sqrt(two_geo_num_inliers_map[pair_id])
          } else {
            local_rig_edge_weights[std::make_pair(ref_2, ref_1)] +=
                1;  // 1 sqrt
          }
        }
      }

      for (auto& [pair, weight] : local_rig_edge_weights) {
        local_rig_pairs.insert(std::make_pair(
            ImagePair::ImagePairToPairId(pair.first, pair.second),
            ImagePair(pair.first, pair.second)));
        local_frame_images.emplace(pair.first, Image(pair.first, -1, ""));
        local_frame_images.emplace(pair.second, Image(pair.second, -1, ""));
      }
      local_frame_graph.KeepLargestConnectedComponents(local_frame_images);
      for (auto& [image_id, local_image] : local_frame_images) {
        if(local_image.is_registered == false) continue;
        frame_t frame_id = images[image_id].frame_id;
        for (auto& image : images) {
          if (image.second.frame_id == frame_id) {
            clusters[cluster_id].insert(image.second.file_name);
          }
        }

        // for (size_t cam = 0; cam < num_of_cameras; cam++) {
        //   image_t image_id_cam = image_id + cam * num_of_refs;
        //   clusters[cluster_id].insert(
        //       images[image_id_cam].file_name);  // Add image name to the cluster
        // }
      }
      LOG(INFO) << "Cluster " << cluster_id + 1 << " has " << clusters[cluster_id].size()
                << " images; " 
                << local_frame_graph.num_images
                << " frames ";
    }

    std::map<image_pair_t, std::set<image_t>> loop_cluster_refs;
    for (auto& [pair_id, image_pair] : view_graph.image_pairs) {
      if (image_pair.is_valid == false) continue;
      if (image_cluster_id[images[image_pair.image_id1].frame_id] == image_cluster_id[images[image_pair.image_id2].frame_id]) continue;
      loop_cluster_refs[colmap::Database::ImagePairToPairId(image_cluster_id[images[image_pair.image_id1].frame_id], image_cluster_id[images[image_pair.image_id2].frame_id])]
          .insert(images[image_pair.image_id1].frame_id);
      loop_cluster_refs[colmap::Database::ImagePairToPairId(image_cluster_id[images[image_pair.image_id1].frame_id], image_cluster_id[images[image_pair.image_id2].frame_id])]
          .insert(images[image_pair.image_id2].frame_id);
      num_of_overlap_images++;
    }

    for (auto& loop_ref : loop_cluster_refs) {
      std::pair<image_t, image_t> pair_ids =
          colmap::Database::PairIdToImagePair(loop_ref.first);
      int cluster_id_1 = pair_ids.first;
      int cluster_id_2 = pair_ids.second;
      LOG(INFO) << cluster_id_1 << " and " << cluster_id_2 << " has " << loop_ref.second.size()
                << " overlapping edges";
    }
    LOG(INFO) << num_of_overlap_images << " overlapping ref edges between clusters";
  }
}

}  // namespace glomap
