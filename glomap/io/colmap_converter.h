#pragma once
#include "glomap/scene/types_sfm.h"

#include <colmap/scene/database.h>
#include <colmap/scene/image.h>
#include <colmap/scene/reconstruction.h>

namespace glomap {

void ConvertGlomapToColmapImage(const Image& image,
                                colmap::Image& colmap_image,
                                bool keep_points = false);

void ConvertGlomapToColmap(const std::unordered_map<camera_t, Camera>& cameras,
                           const std::unordered_map<image_t, Image>& images,
                           const std::unordered_map<track_t, Track>& tracks,
                           colmap::Reconstruction& reconstruction,
                           int cluster_id = -1,
                           bool include_image_points = false);

void ConvertColmapToGlomap(const colmap::Reconstruction& reconstruction,
                           std::unordered_map<camera_t, Camera>& cameras,
                           std::unordered_map<image_t, Image>& images,
                           std::unordered_map<track_t, Track>& tracks);

void ConvertColmapPoints3DToGlomapTracks(
    const colmap::Reconstruction& reconstruction,
    std::unordered_map<track_t, Track>& tracks);

void ConvertDatabaseToGlomap(const colmap::Database& database,
                             ViewGraph& view_graph,
                             std::unordered_map<camera_t, Camera>& cameras,
                             std::unordered_map<image_t, Image>& images);

void SplitDatabaseToClusters(const colmap::Database& database,
                             ViewGraph& view_graph,
                             std::unordered_map<camera_t, Camera>& cameras,
                             std::unordered_map<image_t, Image>& images,
                             std::vector<std::set<std::string>>& clusters,
                             double min_overlap_ratio,
                             int image_overlap,
                             int leaf_max_num_images,
                            int& num_of_overlap_images,
                            int cluster_mode = 0);
}  // namespace glomap
