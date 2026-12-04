#include "glomap/io/colmap_io.h"
#include "colmap/sfm/observation_manager.h"
#include <colmap/util/file.h>
#include <colmap/util/misc.h>

namespace glomap {

void WriteGlomapReconstruction(
    const std::string& reconstruction_path,
    const std::unordered_map<camera_t, Camera>& cameras,
    const std::unordered_map<image_t, Image>& images,
    const std::unordered_map<track_t, Track>& tracks,
    const std::string output_format,
    const std::string image_path) {
  // Check whether reconstruction pruning is applied.
  // If so, export seperate reconstruction
  int largest_component_num = -1;
  for (const auto& [image_id, image] : images) {
    if (image.cluster_id > largest_component_num)
      largest_component_num = image.cluster_id;
  }
  // If it is not seperated into several clusters, then output them as whole
  if (largest_component_num == -1) {
    colmap::Reconstruction reconstruction;
    ConvertGlomapToColmap(cameras, images, tracks, reconstruction);
    // Read in colors
    if (image_path != "") {
      // LOG(INFO) << "Extracting colors ...";
      reconstruction.ExtractColorsForAllImages(image_path);
    }
    colmap::CreateDirIfNotExists(reconstruction_path + "/0", true);
    if (output_format == "txt") {
      reconstruction.WriteText(reconstruction_path + "/0");
    } else if (output_format == "bin") {
      reconstruction.WriteBinary(reconstruction_path + "/0");
    } else {
      LOG(ERROR) << "Unsupported output type";
    }
  } else {
    for (int comp = 0; comp <= largest_component_num; comp++) {
      std::cout << "\r Exporting reconstruction " << comp + 1 << " / "
                << largest_component_num + 1 << std::flush;
      colmap::Reconstruction reconstruction;
      ConvertGlomapToColmap(cameras, images, tracks, reconstruction, comp);
      // Read in colors
      if (image_path != "") {
        reconstruction.ExtractColorsForAllImages(image_path);
      }
      colmap::CreateDirIfNotExists(
          reconstruction_path + "/" + std::to_string(comp), true);
      if (output_format == "txt") {
        reconstruction.WriteText(reconstruction_path + "/" +
                                 std::to_string(comp));
      } else if (output_format == "bin") {
        reconstruction.WriteBinary(reconstruction_path + "/" +
                                   std::to_string(comp));
      } else {
        LOG(ERROR) << "Unsupported output type";
      }
    }
    std::cout << std::endl;
  }
}

void WriteMGSfMReconstruction(
    const std::string& reconstruction_path,
    const std::unordered_map<camera_t, Camera>& cameras,
    const std::unordered_map<image_t, Image>& images,
    const std::unordered_map<track_t, Track>& tracks,
    const std::string output_format,
    const std::string image_path) {
  colmap::Reconstruction reconstruction;
  ConvertGlomapToColmap(cameras, images, tracks, reconstruction);
  // Read in colors
  if (image_path != "") {
    // LOG(INFO) << "Extracting colors ...";
    reconstruction.ExtractColorsForAllImages(image_path);
  }
  colmap::CreateDirIfNotExists(reconstruction_path + "/0", true);
  if (output_format == "txt") {
    reconstruction.WriteText(reconstruction_path + "/0");
  } else if (output_format == "bin") {
    reconstruction.WriteBinary(reconstruction_path + "/0");
  } else {
    LOG(ERROR) << "Unsupported output type";
  }
}

void WriteColmapReconstruction(const std::string& reconstruction_path,
                               const colmap::Reconstruction& reconstruction,
                               const std::string output_format) {
  colmap::CreateDirIfNotExists(reconstruction_path, true);
  if (output_format == "txt") {
    reconstruction.WriteText(reconstruction_path);
  } else if (output_format == "bin") {
    reconstruction.WriteBinary(reconstruction_path);
  } else {
    LOG(ERROR) << "Unsupported output type";
  }
}

bool MergeColmapReconstructions(const colmap::Reconstruction& src_reconstruction,
    colmap::Reconstruction& tgt_reconstruction) {
  std::vector<std::string> tgt_image_names;
  std::vector<Eigen::Vector3d> tgt_image_locations;
  for (const auto& image : tgt_reconstruction.Images()) {
    if (image.second.HasPose()) {
      tgt_image_names.push_back(image.second.Name());
      tgt_image_locations.push_back(image.second.ProjectionCenter());
    }
  }

  std::unordered_set<image_t> common_image_ids;
  std::vector<Eigen::Vector3d> src;
  std::vector<Eigen::Vector3d> dst;
  for (size_t i = 0; i < tgt_image_names.size(); ++i) {
    const class colmap::Image* src_image =
        src_reconstruction.FindImageWithName(tgt_image_names[i]);
    if (src_image == nullptr) {
      continue;
    }

    if (!src_reconstruction.IsImageRegistered(src_image->ImageId())) {
      continue;
    }

    // Ignore duplicate images.
    if (common_image_ids.count(src_image->ImageId()) > 0) {
      continue;
    }

    common_image_ids.insert(src_image->ImageId());
    src.push_back(src_image->ProjectionCenter());
    dst.push_back(tgt_image_locations[i]);
  }
  
  if(src.size() < 9) {
    return false;
  }
  

  Eigen::Vector3d mean_src_centers = Eigen::Vector3d::Zero();
  for (const auto& center : src) {
    mean_src_centers += center;
  }
  mean_src_centers /= static_cast<double>(src.size());

  Eigen::Vector3d mean_tgt_centers = Eigen::Vector3d::Zero();
  for (const auto& center : dst) {
    mean_tgt_centers += center;
  }
  mean_tgt_centers /= static_cast<double>(dst.size());

  double sum_src_dist = 0.0;
  double sum_tgt_dist = 0.0;
  for (auto& center : src) {
    center -= mean_src_centers;
    sum_src_dist += center.norm();
  }
  for (auto& center : dst) {
    center -= mean_tgt_centers;
    sum_tgt_dist += center.norm();
  }

  std::vector<double> scales;
  scales.reserve(src.size());
  for(size_t i = 0; i < src.size(); ++i) {
    double scale_i = dst[i].norm() / src[i].norm();
    if(scale_i > 0) {
      scales.push_back(scale_i);
    }
  }
  std::sort(scales.begin(), scales.end());
  double median_scale = scales[scales.size() / 2];
  double mean_scale = sum_tgt_dist / sum_src_dist;
  LOG(INFO) << src.size() << " common images." << " Median scale: " << median_scale << "; Estimated scale: " << mean_scale;
  Eigen::Vector3d translation = mean_tgt_centers - mean_scale * mean_src_centers;
  colmap::Sim3d sim3(mean_scale, Eigen::Quaterniond::Identity(), translation);
  return colmap::MergeAndFilterReconstructions(sim3, src_reconstruction,
                                               tgt_reconstruction);
}

}  // namespace glomap
