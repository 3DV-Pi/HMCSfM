#include "glomap/scene/view_graph.h"

#include "glomap/math/union_find.h"

#include <queue>

namespace glomap {
int ViewGraph::MultiKeepLargestConnectedComponents(
    std::unordered_map<frame_t, Frame>& frames,
    std::unordered_map<image_t, Image>& images,
    std::unordered_map<rig_t, Rig>& rigs) {
  ViewGraph frame_graph;
  std::unordered_map<image_t, Image> frame_images;
  frame_images.reserve(frames.size());
  for (const auto& [pair_id, image_pair] : image_pairs) {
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
  frame_graph.KeepLargestConnectedComponents(frame_images);
  // validity of other images depends on their corresponding reference images
  num_images = 0;
  for (auto& [frame_id, frame] : frames) {
    auto it = frame_images.find(frame_id);
    if (it == frame_images.end())
      frame.is_registered = false;
    else
      frame.is_registered = it->second.is_registered;
    for (const auto& image_id : frame.image_ids) {
      images.at(image_id).is_registered = frame.is_registered;
    }
    if (frame.is_registered) num_images += frame.image_ids.size();
  }

  num_pairs = 0;
  std::unordered_set<camera_t> valid_camera_ids;
  for (auto& [pair_id, image_pair] : image_pairs) {
    const auto& image1 = images.at(image_pair.image_id1);
    const auto& image2 = images.at(image_pair.image_id2);
    if (!image1.is_registered || !image2.is_registered) {
      image_pair.is_valid = false;
    }
    if (image_pair.is_valid) {
      num_pairs++;
      valid_camera_ids.emplace(image1.camera_id);
      valid_camera_ids.emplace(image2.camera_id);
    }
  }

  // Update rigs
  // @TODO: Currently, only rigs without cameras are filtered. Still may fail
  // when there are no matched images between cameras in the same rig.
  std::vector<rig_t> rigs_to_remove;
  for (auto it1 = rigs.begin(); it1 != rigs.end(); ++it1) {
    auto& cam_from_rigs = it1->second.cam_from_rigs;
    std::vector<camera_t> cameras_to_remove;
    for (const auto& [camera_id, _] : cam_from_rigs) {
      if (valid_camera_ids.count(camera_id) == 0) {
        cameras_to_remove.push_back(camera_id);
      }
    }
    for (auto camera_id : cameras_to_remove) {
      cam_from_rigs.erase(camera_id);
    }
    if (cam_from_rigs.empty()) {
      rigs_to_remove.push_back(it1->first);
    }
  }
  for (auto rig_id : rigs_to_remove) {
    rigs.erase(rig_id);
  }
  // Update the reference camera of rigs
  for (auto& [rig_id, rig] : rigs) {
    if (!rig.cam_from_rigs.count(rig.ref_camera_id)) {
      rig.ref_camera_id = rig.cam_from_rigs.begin()->first;
    }
  }
  return num_images;
}
int ViewGraph::KeepLargestConnectedComponents(
    std::unordered_map<image_t, Image>& images) {
  EstablishAdjacencyList();

  int num_comp = FindConnectedComponent();

  int max_idx = -1;
  int max_img = 0;
  for (int comp = 0; comp < num_comp; comp++) {
    if (connected_components[comp].size() > max_img) {
      max_img = connected_components[comp].size();
      max_idx = comp;
    }
  }

  if (max_img == 0) return 0;

  std::unordered_set<image_t> largest_component = connected_components[max_idx];

  // Set all images to not registered
  for (auto& [image_id, image] : images) image.is_registered = false;

  // Set the images in the largest component to registered
  for (auto image_id : largest_component) images[image_id].is_registered = true;

  // set all pairs not in the largest component to invalid
  num_pairs = 0;
  for (auto& [pair_id, image_pair] : image_pairs) {
    if (!images[image_pair.image_id1].is_registered ||
        !images[image_pair.image_id2].is_registered) {
      image_pair.is_valid = false;
    }
    if (image_pair.is_valid) num_pairs++;
  }

  num_images = largest_component.size();
  return max_img;
}

int ViewGraph::FindConnectedComponent() {
  connected_components.clear();
  std::unordered_map<image_t, bool> visited;
  for (auto& [image_id, neighbors] : adjacency_list) {
    visited[image_id] = false;
  }

  for (auto& [image_id, neighbors] : adjacency_list) {
    if (!visited[image_id]) {
      std::unordered_set<image_t> component;
      BFS(image_id, visited, component);
      connected_components.push_back(component);
    }
  }

  return connected_components.size();
}

int ViewGraph::MarkConnectedComponents(
    std::unordered_map<image_t, Image>& images, int min_num_img) {
  EstablishAdjacencyList();

  int num_comp = FindConnectedComponent();

  std::vector<std::pair<int, int>> cluster_num_img(num_comp);
  for (int comp = 0; comp < num_comp; comp++) {
    cluster_num_img[comp] =
        std::make_pair(connected_components[comp].size(), comp);
  }
  std::sort(cluster_num_img.begin(), cluster_num_img.end(), std::greater<>());

  // Set the cluster number of every image to be -1
  for (auto& [image_id, image] : images) image.cluster_id = -1;

  int comp = 0;
  for (; comp < num_comp; comp++) {
    if (cluster_num_img[comp].first < min_num_img) break;
    for (auto image_id : connected_components[cluster_num_img[comp].second])
      images[image_id].cluster_id = comp;
  }

  return comp;
}

void ViewGraph::BFS(image_t root,
                    std::unordered_map<image_t, bool>& visited,
                    std::unordered_set<image_t>& component) {
  std::queue<image_t> q;
  q.push(root);
  visited[root] = true;
  component.insert(root);

  while (!q.empty()) {
    image_t curr = q.front();
    q.pop();

    for (image_t neighbor : adjacency_list[curr]) {
      if (!visited[neighbor]) {
        q.push(neighbor);
        visited[neighbor] = true;
        component.insert(neighbor);
      }
    }
  }
}

void ViewGraph::EstablishAdjacencyList() {
  adjacency_list.clear();
  for (auto& [pair_id, image_pair] : image_pairs) {
    if (image_pair.is_valid) {
      adjacency_list[image_pair.image_id1].insert(image_pair.image_id2);
      adjacency_list[image_pair.image_id2].insert(image_pair.image_id1);
    }
  }
}

void ViewGraph::FindPairsFromTracks(
    const std::unordered_map<track_t, Track>& tracks) {
  // Find new image pairs from feature tracks
  constexpr double min_overlap = 0.1;
  constexpr int min_inlier_num = 30;
  EstablishAdjacencyList();
  std::unordered_map<image_t, std::vector<track_t>> image_tracks;
  std::unordered_map<image_pair_t, std::vector<Eigen::Vector2i>>
      new_image_pairs;

  for (const auto& [track_id, track] : tracks) {
    const auto& observations = track.observations;
    const int track_size = observations.size();
    for (int i = 0; i < track_size; ++i) {
      image_t image_id1 = observations[i].first;
      feature_t feature_id1 = observations[i].second;
      image_tracks[image_id1].emplace_back(track_id);
      auto it = adjacency_list.find(image_id1);
      // some images may be filtered after track establishment
      if (it == adjacency_list.end()) continue;
      const auto& adjacent_images = it->second;
      for (int k = i + 1; k < track_size; ++k) {
        image_t image_id2 = observations[k].first;
        if (adjacent_images.count(image_id2) || image_id1 == image_id2)
          continue;
        feature_t feature_id2 = observations[k].second;
        image_pair_t pair_id =
            ImagePair::ImagePairToPairId(image_id1, image_id2);
        if (image_id1 < image_id2)
          new_image_pairs[pair_id].emplace_back(feature_id1, feature_id2);
        else
          new_image_pairs[pair_id].emplace_back(feature_id2, feature_id1);
      }
    }
  }

  int new_pairs_num = 0;
  for (const auto& [pair_id, matches] : new_image_pairs) {
    const int matches_num = matches.size();

    if (matches_num < min_inlier_num) continue;
    image_t image_id1, image_id2;
    ImagePair::PairIdToImagePair(pair_id, image_id1, image_id2);
    if (static_cast<int>(std::min(image_tracks.at(image_id1).size(),
                                  image_tracks.at(image_id2).size()) *
                         min_overlap) > matches_num)
      continue;

    ImagePair& image_pair =
        image_pairs.emplace(pair_id, ImagePair(image_id1, image_id2))
            .first->second;

    if (!image_pair.is_valid) continue;
    new_pairs_num++;
    image_pair.matches = Eigen::MatrixXi(matches_num, 2);
    image_pair.inliers.resize(matches_num);
    for (int i = 0; i < matches_num; ++i) {
      image_pair.matches.row(i) = matches.at(i);
      image_pair.inliers[i] = i;
    }
  }
  LOG(INFO) << "Find new image pairs num: " << new_pairs_num;
}
}  // namespace glomap
