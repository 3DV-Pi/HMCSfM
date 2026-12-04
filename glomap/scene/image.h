#pragma once

#include "glomap/math/gravity.h"
#include "glomap/scene/types.h"
#include "glomap/types.h"

namespace glomap {

struct GravityInfo {
 public:
  // Whether the gravity information is available
  bool has_gravity = false;

  const Eigen::Matrix3d& GetRAlign() const { return R_align; }

  inline void SetGravity(const Eigen::Vector3d& g);
  inline Eigen::Vector3d GetGravity() const { return gravity; };

 private:
  // Direction of the gravity
  Eigen::Vector3d gravity;

  // Alignment matrix, the second column is the gravity direction
  Eigen::Matrix3d R_align;
};

struct Image {
  Image() : image_id(-1), file_name("") {}
  Image(image_t img_id, camera_t cam_id, std::string file_name)
      : image_id(img_id), file_name(file_name), camera_id(cam_id) {}

  // Basic information
  // image_id, file_name need to be specified at construction time
  const image_t image_id;
  const std::string file_name;

  // The id of the camera
  camera_t camera_id;
  frame_t frame_id;
  rig_t rig_id;

  // whether the image is within the largest connected component
  bool is_registered = false;
  int cluster_id = -1;

  // The pose of the image, defined as the transformation from world to camera.
  Rigid3d cam_from_world;

  // Gravity information
  GravityInfo gravity_info;

  // Distorted feature points in pixels.
  std::vector<Eigen::Vector2d> features;
  // Normalized feature rays, can be obtained by calling UndistortImages.
  std::vector<Eigen::Vector3d> features_undist;

  // Methods
  inline Eigen::Vector3d Center() const;
};

Eigen::Vector3d Image::Center() const {
  return cam_from_world.rotation.inverse() * -cam_from_world.translation;
}

void GravityInfo::SetGravity(const Eigen::Vector3d& g) {
  gravity = g;
  R_align = GetAlignRot(g);
  has_gravity = true;
}

struct Rig {
  Rig() : rig_id(-1), rig_name("") {}
  Rig(rig_t rig_id_, std::string rig_name_)
      : rig_id(rig_id_), rig_name(rig_name_) {}

  // Basic information
  // rig_id, rig_name need to be specified at construction time
  const rig_t rig_id;
  const std::string rig_name;
  camera_t ref_camera_id;

  std::unordered_map<camera_t, Rigid3d> cam_from_rigs;
};

struct Frame {
  Frame() : frame_id(-1), frame_name("") {}
  Frame(frame_t frame_id_, rig_t rig_id_, std::string frame_name_)
      : frame_id(frame_id_), frame_name(frame_name_), rig_id(rig_id_) {}

  // Basic information
  // frame_id, frame_name need to be specified at construction time
  const frame_t frame_id;
  const std::string frame_name;

  // The id of the rig
  rig_t rig_id;

  // whether the frame is within the largest connected component
  bool is_registered = false;

  // The pose of the image, defined as the transformation from world to rig.
  Rigid3d rig_from_world;

  std::vector<image_t> image_ids;

  // Methods
  inline Eigen::Vector3d Center() const;
};
Eigen::Vector3d Frame::Center() const {
  return rig_from_world.rotation.inverse() * -rig_from_world.translation;
}

}  // namespace glomap
