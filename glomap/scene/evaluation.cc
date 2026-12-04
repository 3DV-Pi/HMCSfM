#include "glomap/scene/evaluation.h"

#include "glomap/math/rigid3d.h"

#include <filesystem>
#include <optional>  // For std::optional
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "colmap/estimators/similarity_transform.h"
#include "colmap/math/math.h"
#include "colmap/math/random.h"
#include "colmap/optim/loransac.h"
#include "colmap/scene/reconstruction.h"
#include <Eigen/Core>
#include <ceres/rotation.h>

namespace HETA {
namespace {
Eigen::Quaterniond MedianRotations(
    const std::vector<Eigen::Quaterniond>& rotations,
    std::vector<double>& final_angle_errors) {
  CHECK(!rotations.empty());
  constexpr int times = 12;
  constexpr int kMaxIterations = 1e5;
  constexpr double kEpsilon = 1e-5;
  std::vector<int> all_random_ids(times);
  for (int i = 0; i < times; ++i) {
    all_random_ids[i] =
        colmap::RandomUniformInteger(0, static_cast<int>(rotations.size() - 1));
  }
  const int n = rotations.size();
  Eigen::Quaterniond best_median_rotation;
  double min_median_error = std::numeric_limits<double>::max();

#pragma omp parallel for schedule(dynamic)
  for (const auto& id : all_random_ids) {
    Eigen::Quaterniond median_rotation = rotations.at(id);

    std::vector<double> residuals_0(n), residuals_1(n), residuals_2(n);
    std::vector<double> angle_errors(n);
    double median_error;

    for (int iter = 0; iter < kMaxIterations; ++iter) {
      const Eigen::Quaterniond inv_median = median_rotation.inverse();
      for (int i = 0; i < n; ++i) {
        Eigen::AngleAxisd residual(rotations.at(i) * inv_median);
        Eigen::Vector3d residual_vec = residual.angle() * residual.axis();
        residuals_0[i] = residual_vec[0];
        residuals_1[i] = residual_vec[1];
        residuals_2[i] = residual_vec[2];
        angle_errors[i] = residual.angle();
      }

      const double med0 = colmap::Median(residuals_0);
      const double med1 = colmap::Median(residuals_1);
      const double med2 = colmap::Median(residuals_2);
      Eigen::Vector3d median_residual_vec(med0, med1, med2);

      const double norm = median_residual_vec.norm();
      if (norm < kEpsilon) {
        median_error = colmap::Median(angle_errors);
#pragma omp critical
        if (median_error < min_median_error) {
          best_median_rotation = median_rotation;
          min_median_error = median_error;
          std::swap(angle_errors, final_angle_errors);
        }
        break;
      }

      Eigen::AngleAxisd update(norm, median_residual_vec.normalized());
      median_rotation =
          (Eigen::Quaterniond(update) * median_rotation).normalized();
    }
  }
  return best_median_rotation;
}
std::vector<double> ComputeAUC(std::vector<double> errors,
                               const std::vector<double>& thresholds,
                               std::optional<double> min_error = std::nullopt) {
  std::sort(errors.begin(), errors.end());

  // generate the corresponding recall sequence
  int num_elements = errors.size();
  std::vector<double> recall(num_elements);
  for (int i = 0; i < num_elements; ++i) {
    recall[i] = static_cast<double>(i + 1) / num_elements;
  }

  if (min_error.has_value()) {
    auto min_it =
        std::upper_bound(errors.begin(), errors.end(), min_error.value());
    int min_index = std::distance(errors.begin(), min_it);

    double min_score = static_cast<double>(min_index) / errors.size();
    recall.erase(recall.begin(), recall.begin() + min_index);
    recall.insert(recall.begin(), min_score);
    recall.insert(recall.begin(), min_score);

    errors.erase(errors.begin(), errors.begin() + min_index);
    errors.insert(errors.begin(), min_error.value());
    errors.insert(errors.begin(), 0.0);
  } else {
    recall.insert(recall.begin(), 0.0);
    errors.insert(errors.begin(), 0.0);
  }

  std::vector<double> aucs;
  for (double t : thresholds) {
    auto last_it = std::upper_bound(errors.begin(), errors.end(), t);
    int last_index = std::distance(errors.begin(), last_it);

    std::vector<double> r(recall.begin(), recall.begin() + last_index);
    r.emplace_back(r.back());
    std::vector<double> e(errors.begin(), errors.begin() + last_index);
    e.emplace_back(t);

    double auc = 0.0;
    for (int i = 1; i < e.size(); ++i) {
      auc += (r[i] + r[i - 1]) * (e[i] - e[i - 1]) / 2;
    }

    aucs.push_back((auc / t) * 100.0);
  }

  return aucs;
}

double CalcRotAngle(const Eigen::Matrix3d& rotation1,
                    const Eigen::Matrix3d& rotation2) {
  double cos_r = ((rotation1.transpose() * rotation2).trace() - 1) / 2;
  cos_r = std::min(std::max(cos_r, -1.), 1.);

  return std::acos(cos_r) * 180 / EIGEN_PI;
}
double CalcTransAngle(const Eigen::Vector3d& position1,
                      const Eigen::Vector3d& position2) {
  double cos_r = position1.normalized().dot(position2.normalized());
  cos_r = std::min(std::max(cos_r, -1.), 1.);

  return std::acos(cos_r) * 180 / EIGEN_PI;
}
}  // namespace

void ReadSLAMGT(
    const std::string gt_path,
    std::unordered_map<std::string,
                       std::pair<Eigen::Quaterniond, Eigen::Vector3d>>&
        GT_poses) {
  std::ifstream dataFile_read;
  dataFile_read.open(gt_path, std::ios::in);
  if (!dataFile_read.is_open()) {
    // LOG(INFO) << "can not find GT images.txt";
    return;
  }
  CHECK(dataFile_read.is_open()) << gt_path;

  std::string name;
  size_t image_id, camera_id;
  Eigen::Quaterniond qvec;
  Eigen::Vector3d tvec;

  std::string line;

  while (std::getline(dataFile_read, line)) {
    if (line.at(0) == '#')
      continue;
    else {
      std::stringstream ss(line);
      ss >> name >> tvec(0) >> tvec(1) >> tvec(2) >> qvec.x() >> qvec.y() >>
          qvec.z() >> qvec.w();
      // if (name.substr(0, 5) != "image") name = "images/" + name;
      GT_poses.emplace(name, std::make_pair(qvec, tvec));
    }
  }
  dataFile_read.close();
}
void ReadColmapGT(
    const std::string gt_path,
    std::unordered_map<std::string,
                       std::pair<Eigen::Quaterniond, Eigen::Vector3d>>&
        GT_poses) {
  std::ifstream dataFile_read;
  dataFile_read.open(gt_path, std::ios::in);
  if (!dataFile_read.is_open()) {
    // LOG(INFO) << "can not find GT images.txt";
    return;
  }
  CHECK(dataFile_read.is_open()) << gt_path;

  std::string name;
  size_t image_id, camera_id;
  Eigen::Quaterniond qvec;
  Eigen::Vector3d tvec;

  std::string line;

  while (std::getline(dataFile_read, line)) {
    if (line.at(0) == '#')
      continue;
    else {
      std::stringstream ss(line);
      ss >> image_id >> qvec.w() >> qvec.x() >> qvec.y() >> qvec.z() >>
          tvec(0) >> tvec(1) >> tvec(2) >> camera_id >> name;
      // if (name.substr(0, 5) != "image") name = "images/" + name;
      qvec = qvec.normalized();
      GT_poses.emplace(name, std::make_pair(qvec, tvec));
      std::getline(dataFile_read, line);
    }
  }
  dataFile_read.close();
}

void ReadPoseGT(
    const std::string gt_path,
    std::unordered_map<std::string,
                       std::pair<Eigen::Quaterniond, Eigen::Vector3d>>&
        GT_poses) {
  std::ifstream dataFile_read;
  dataFile_read.open(gt_path, std::ios::in);
  if (!dataFile_read.is_open()) {
    // LOG(INFO) << "can not find GT images.txt";
    return;
  }
  CHECK(dataFile_read.is_open()) << gt_path;

  std::string name;
  size_t image_id, camera_id;
  Eigen::Quaterniond qvec;
  Eigen::Vector3d tvec;

  std::string line;

  while (std::getline(dataFile_read, line)) {
    if (line.at(0) == '#')
      continue;
    else {
      std::stringstream ss(line);
      ss >> image_id >> qvec.w() >> qvec.x() >> qvec.y() >> qvec.z() >>
          tvec(0) >> tvec(1) >> tvec(2) >> camera_id >> name;
      // if (name.substr(0, 5) != "image") name = "images/" + name;
      qvec = qvec.normalized();
      // 真值原始旋转：body-to-world
      const Eigen::Matrix3d R_gt_body_to_world = qvec.toRotationMatrix();

      // body坐标系 -> optical坐标系
      Eigen::Matrix3d R_body_to_optical;
      R_body_to_optical << 0.0, -1.0, 0.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0;

      // 转换为COLMAP形式：world-to-optical
      const Eigen::Matrix3d R_gt_world_to_optical =
          R_body_to_optical * R_gt_body_to_world.transpose();

      Eigen::Quaterniond q_gt_world_to_optical(R_gt_world_to_optical);
      q_gt_world_to_optical.normalize();

      // 注意：真值中的tvec仍然是相机位置，不是COLMAP translation
      GT_poses.emplace(name, std::make_pair(q_gt_world_to_optical, tvec));
    }
  }
  dataFile_read.close();
}
void ReadKITTIGT(
    const std::string gt_path,
    std::unordered_map<glomap::image_t,
                       std::pair<Eigen::Quaterniond, Eigen::Vector3d>>&
        GT_poses) {
  std::ifstream dataFile_read;
  dataFile_read.open(gt_path, std::ios::in);
  if (!dataFile_read.is_open()) {
    // LOG(INFO) << "can not find GT images.txt";
    return;
  }
  CHECK(dataFile_read.is_open()) << gt_path;

  size_t image_id, camera_id;
  Eigen::Quaterniond qvec;
  Eigen::Matrix3d rotation;
  Eigen::Vector3d tvec;
  std::string line;
  size_t total_num;
  std::getline(dataFile_read, line);
  std::stringstream ss(line);
  ss >> total_num;
  GT_poses.reserve(total_num);
  while (std::getline(dataFile_read, line)) {
    std::stringstream ss1(line);
    // ss1 >> image_id >> qvec(0) >> qvec(1) >> qvec(2) >> qvec(3) >>
    // tvec(0) >>
    //     tvec(1) >> tvec(2);
    ss1 >> image_id >> rotation(0, 0) >> rotation(0, 1) >> rotation(0, 2) >>
        rotation(1, 0) >> rotation(1, 1) >> rotation(1, 2) >> rotation(2, 0) >>
        rotation(2, 1) >> rotation(2, 2) >> tvec(0) >> tvec(1) >> tvec(2);
    qvec = Eigen::Quaterniond(rotation);
    GT_poses.emplace(image_id, std::make_pair(qvec, tvec));
  }
  CHECK_EQ(GT_poses.size(), total_num);
  dataFile_read.close();
}

void EvaluateSelectedPairs(
    const std::string& gt_path,
    glomap::ViewGraph& view_graph,
    std::unordered_map<glomap::image_t, glomap::Image>& images,
    const std::unordered_set<glomap::image_pair_t>& selected_pairs) {
  DataType data_type_ =
      gt_path.find("KITTI") != std::string::npos ? KITTI_type : colmap_type;

  Histogram<double> histo_trans(0, 180, 18);
  Histogram<double> histo_rota(0, 180, 18);
  histo_rota.Clear();
  histo_trans.Clear();

  std::unordered_map<std::string,
                     std::pair<Eigen::Quaterniond, Eigen::Vector3d>>
      colmap_GT_poses;
  std::unordered_map<glomap::image_t,
                     std::pair<Eigen::Quaterniond, Eigen::Vector3d>>
      KITTI_GT_poses;

  if (data_type_ == colmap_type) {
    ReadColmapGT(gt_path, colmap_GT_poses);
    LOG(INFO) << "Colmap GT size: " << colmap_GT_poses.size();
  } else {
    ReadKITTIGT(gt_path, KITTI_GT_poses);
    LOG(INFO) << "GT size: " << KITTI_GT_poses.size();
  }
  // const std::string write_path =
  //     "eigen_ratio_error_05.txt";
  // std::ofstream file1(write_path, std::ios::trunc);
  // CHECK(file1.is_open()) << write_path;
  for (auto it = selected_pairs.begin(); it != selected_pairs.end(); ++it) {
    glomap::ImagePair& image_pair = view_graph.image_pairs.at(*it);
    const glomap::Image& image1 = images.at(image_pair.image_id1);
    const glomap::Image& image2 = images.at(image_pair.image_id2);
    std::string name_1 = image1.file_name, name_2 = image2.file_name;
    Eigen::Matrix3d rotation_1, rotation_2;
    Eigen::Vector3d GT_translation;

    if (data_type_ == colmap_type) {
      if (colmap_GT_poses.find(name_1) == colmap_GT_poses.end() ||
          colmap_GT_poses.find(name_2) == colmap_GT_poses.end()) {
        LOG(ERROR) << "wrong colmap GT index " << name_1 << " vs "
                   << colmap_GT_poses.begin()->first << " " << name_2;
        // std::cin.get();
        continue;
      }
      rotation_1 = colmap_GT_poses[name_1].first.toRotationMatrix();
      rotation_2 = colmap_GT_poses[name_2].first.toRotationMatrix();
      GT_translation =
          rotation_2 *
          (-rotation_1.transpose() * colmap_GT_poses[name_1].second +
           rotation_2.transpose() * colmap_GT_poses[name_2].second);
    } else {
      uint32_t index_1;
      if (name_1.substr(0, 7) == "image_2") {
        index_1 = std::stoi(name_1.substr(8, 6)) + 1;
      } else if (name_1.substr(0, 7) == "image_3") {
        index_1 =
            std::stoi(name_1.substr(8, 6)) + KITTI_GT_poses.size() / 2 + 1;
      }
      uint32_t index_2;
      if (name_2.substr(0, 7) == "image_2") {
        index_2 = std::stoi(name_2.substr(8, 6)) + 1;
      } else if (name_2.substr(0, 7) == "image_3") {
        index_2 =
            std::stoi(name_2.substr(8, 6)) + KITTI_GT_poses.size() / 2 + 1;
      }

      if (KITTI_GT_poses.find(index_1) == KITTI_GT_poses.end() ||
          KITTI_GT_poses.find(index_2) == KITTI_GT_poses.end()) {
        LOG(ERROR) << "wrong KITTI GT index";
        pause();
      }
      rotation_1 = KITTI_GT_poses[index_1].first.toRotationMatrix();
      rotation_2 = KITTI_GT_poses[index_2].first.toRotationMatrix();

      GT_translation = rotation_2 * (KITTI_GT_poses[index_1].second -
                                     KITTI_GT_poses[index_2].second);
    }

    double rota_angle = glomap::CalcAngle(
        rotation_2 * rotation_1.transpose(),
        image_pair.cam2_from_cam1.rotation.toRotationMatrix());

    if (std::isnan(rota_angle)) {
      LOG(ERROR) << "orientation error";
      LOG(ERROR) << rota_angle << std::endl
                 << image_pair.cam2_from_cam1.rotation.toRotationMatrix()
                 << std::endl
                 << rotation_2 << std::endl;
      std::cin.get();
    }
    double trans_angle = glomap::RadToDeg(
        std::acos(GT_translation.normalized().transpose() *
                  image_pair.cam2_from_cam1.translation.normalized()));
    // file1 << theta / M_PI * 180.0 << std::endl;
    if (std::isnan(trans_angle)) {
      LOG(ERROR) << "translation error" << std::endl;
      LOG(ERROR)
          << GT_translation.transpose() << " "
          << image_pair.cam2_from_cam1.translation.normalized().transpose();
      LOG(ERROR) << GT_translation.normalized().transpose() *
                        image_pair.cam2_from_cam1.translation.normalized();
      std::cin.get();
    }
    histo_rota.Add(rota_angle);
    histo_trans.Add(trans_angle);
    // if (trans_angle > 90) trans_angle = 180 - trans_angle;
    // if (image_pair.eigen_weight > 0)
    //   file1 << image_pair.eigen_weight << " " << trans_angle << std::endl;
    if (trans_angle > 40) {
      // auto vec1 = image_pair.cam2_from_cam1.translation.normalized();
      // auto vec2 = GT_translation.normalized();
      // double norm = GT_translation.norm();
      // std::cout << "pair id: " << image_pair.image_id1 << " "
      //           << image_pair.image_id2 << " rotation angle: " << rota_angle
      //           << " trans angle : " << trans_angle
      //           << " inlier num: " << image_pair.inliers.size()
      //           << " estimated trans " << vec1.transpose()
      //           << " GT trans: " << vec2.transpose() << " norm: " << norm
      //           << " Eigen Value: "
      //           << image_pair.eigen_value(0) / image_pair.eigen_value(1)
      //           << std::endl;

      //   std::cout << "pair id: " << image_pair.image_id1 << " "
      //             << image_pair.image_id2 << " rotation angle: " <<
      //             rota_angle
      //             << " trans angle : " << trans_angle
      //             << " inlier num: " << image_pair.inliers.size() <<
      //             std::endl;
    }
  }
  // file1.close();
  LOG(INFO) << histo_rota.ToString("Relative Rotation Angular Errors:");
  LOG(INFO) << histo_trans.ToString("Relative Translation Angular Errors:");
  //   std::cout << " inlier edges: " << inlier_nums << " inlier ratio: "
  //             << static_cast<float>(inlier_nums) /
  //                    static_cast<float>(valid_pair_ids.size())
  //             << " wrong num: " << valid_pair_ids.size() - inlier_nums
  //             << std::endl;
}

void EvaluateViewGraph(
    const std::string& gt_path,
    glomap::ViewGraph& view_graph,
    std::unordered_map<glomap::image_t, glomap::Image>& images,
    const std::string write_path) {
  DataType data_type_ =
      gt_path.find("KITTI") != std::string::npos ? KITTI_type : colmap_type;

  Histogram<double> histo_trans(0, 180, 18);
  Histogram<double> histo_rota(0, 180, 18);
  histo_rota.Clear();
  histo_trans.Clear();
  std::vector<glomap::image_pair_t> valid_pair_ids;
  for (auto& [image_pair_id, image_pair] : view_graph.image_pairs) {
    if (!image_pair.is_valid) continue;
    valid_pair_ids.emplace_back(image_pair_id);
  }
  // int registered_image_num =
  // view_graph.KeepLargestConnectedComponents(images);
  int registered_image_num = view_graph.num_images;
  // LOG(INFO) << "input images num: " << registered_image_num
  //           << " input edges num: " << valid_pair_ids.size();
  std::unordered_map<std::string,
                     std::pair<Eigen::Quaterniond, Eigen::Vector3d>>
      colmap_GT_poses;
  std::unordered_map<glomap::image_t,
                     std::pair<Eigen::Quaterniond, Eigen::Vector3d>>
      KITTI_GT_poses;

  if (data_type_ == colmap_type) {
    ReadColmapGT(gt_path, colmap_GT_poses);
    LOG(INFO) << "Colmap GT size: " << colmap_GT_poses.size();
  } else {
    ReadKITTIGT(gt_path, KITTI_GT_poses);
    LOG(INFO) << "GT size: " << KITTI_GT_poses.size();
  }
  // std::ofstream file1("./data/trans_CDF.txt", std::ios::trunc);
  std::ofstream file1;
  if (write_path != "") {
    file1.open(write_path, std::ios::out | std::ios::trunc);
    CHECK(file1.is_open()) << write_path;
  }
  // glomap::image_pair_t highest_pair = 0, lowest_pair = 0;
  // double highest_score = 0.0, lowest_score = 10.0;
  for (auto const& pair_id : valid_pair_ids) {
    glomap::ImagePair& image_pair = view_graph.image_pairs.at(pair_id);
    // std::cout << image_pair.eigen_vec.hnormalized().transpose() << std::endl;
    const glomap::Image& image1 = images.at(image_pair.image_id1);
    const glomap::Image& image2 = images.at(image_pair.image_id2);
    std::string name_1 = image1.file_name, name_2 = image2.file_name;
    Eigen::Matrix3d rotation_1, rotation_2;
    Eigen::Vector3d GT_translation;

    if (data_type_ == colmap_type) {
      if (colmap_GT_poses.find(name_1) == colmap_GT_poses.end() ||
          colmap_GT_poses.find(name_2) == colmap_GT_poses.end()) {
        LOG(ERROR) << "wrong colmap GT index " << name_1 << " vs "
                   << colmap_GT_poses.begin()->first << " " << name_2;
        // std::cin.get();
        continue;
      }
      rotation_1 = colmap_GT_poses[name_1].first.toRotationMatrix();
      rotation_2 = colmap_GT_poses[name_2].first.toRotationMatrix();
      GT_translation =
          rotation_2 *
          (-rotation_1.transpose() * colmap_GT_poses[name_1].second +
           rotation_2.transpose() * colmap_GT_poses[name_2].second);
    } else {
      uint32_t index_1;
      if (name_1.substr(0, 7) == "image_2") {
        index_1 = std::stoi(name_1.substr(8, 6)) + 1;
      } else if (name_1.substr(0, 7) == "image_3") {
        index_1 =
            std::stoi(name_1.substr(8, 6)) + KITTI_GT_poses.size() / 2 + 1;
      } else {
        index_1 = std::stoi(name_1.substr(0, 5));
      }
      uint32_t index_2;
      if (name_2.substr(0, 7) == "image_2") {
        index_2 = std::stoi(name_2.substr(8, 6)) + 1;
      } else if (name_2.substr(0, 7) == "image_3") {
        index_2 =
            std::stoi(name_2.substr(8, 6)) + KITTI_GT_poses.size() / 2 + 1;
      } else {
        index_2 = std::stoi(name_2.substr(0, 5));
      }

      if (KITTI_GT_poses.find(index_1) == KITTI_GT_poses.end() ||
          KITTI_GT_poses.find(index_2) == KITTI_GT_poses.end()) {
        LOG(ERROR) << "wrong KITTI GT index";
        pause();
      }
      rotation_1 = KITTI_GT_poses[index_1].first.toRotationMatrix();
      rotation_2 = KITTI_GT_poses[index_2].first.toRotationMatrix();

      GT_translation = rotation_2 * (KITTI_GT_poses[index_1].second -
                                     KITTI_GT_poses[index_2].second);
    }

    double rota_angle = glomap::CalcAngle(
        rotation_2 * rotation_1.transpose(),
        image_pair.cam2_from_cam1.rotation.toRotationMatrix());

    if (std::isnan(rota_angle)) {
      LOG(ERROR) << "orientation error";
      LOG(ERROR) << rota_angle << std::endl
                 << image_pair.cam2_from_cam1.rotation.toRotationMatrix()
                 << std::endl
                 << rotation_2 << std::endl;
      std::cin.get();
    }
    double trans_angle = glomap::RadToDeg(
        std::acos(GT_translation.normalized().transpose() *
                  image_pair.cam2_from_cam1.translation.normalized()));
    // file1 << theta / M_PI * 180.0 << std::endl;
    if (std::isnan(trans_angle)) {
      LOG(ERROR) << "translation error" << std::endl;
      LOG(ERROR)
          << GT_translation.transpose() << " "
          << image_pair.cam2_from_cam1.translation.normalized().transpose();
      LOG(ERROR) << GT_translation.normalized().transpose() *
                        image_pair.cam2_from_cam1.translation.normalized();
      std::cin.get();
    }
    histo_rota.Add(rota_angle);
    histo_trans.Add(trans_angle);
    if (write_path != "") {
      // if (trans_angle > 90) trans_angle = 180 - trans_angle;
      // if (image_pair.eigen_weight > 0)
      //   file1 << image_pair.eigen_weight << " " << trans_angle << std::endl;
      file1 << trans_angle << std::endl;
    }
    if (trans_angle > 90) {
      // auto vec1 = image_pair.cam2_from_cam1.translation.normalized();
      // auto vec2 = GT_translation.normalized();
      // double norm = GT_translation.norm();
      // std::cout << "pair id: " << image_pair.image_id1 << " "
      //           << image_pair.image_id2 << " rotation angle: " << rota_angle
      //           << " trans angle : " << trans_angle
      //           << " inlier num: " << image_pair.inliers.size()
      //           << " inlier ratio: " << image_pair.inlier_ratio
      //           << " front ratio: " << image_pair.front_ratio
      //           << " estimated trans " << vec1.transpose()
      //           << " GT trans: " << vec2.transpose() << " norm: " << norm
      //           << " Eigen Value: " << image_pair.eigen_vec.transpose()
      //           << std::endl;
      std::cout << "pair id: " << image_pair.image_id1 << " "
                << image_pair.image_id2 << " rotation angle: " << rota_angle
                << " trans angle : " << trans_angle
                << " inlier num: " << image_pair.inliers.size() << std::endl;
    }
    // if (image_pair.eigen_weight > 0 && image_pair.eigen_score >
    // highest_score) {
    //   highest_score = image_pair.eigen_score;
    //   highest_pair = pair_id;
    // }
    // if (image_pair.eigen_weight > 0 && image_pair.eigen_score < lowest_score
    // &&
    //     trans_angle > 30 && trans_angle < 80) {
    //   lowest_score = image_pair.eigen_score;
    //   lowest_pair = pair_id;
    // }
  }

  // std::cout << "best score: " << highest_score << " image pair id: "
  //           << view_graph.image_pairs.at(highest_pair).image_id1 << " "
  //           << view_graph.image_pairs.at(highest_pair).image_id2
  //           << " lowest socre: " << lowest_score << " image pair id: "
  //           << view_graph.image_pairs.at(lowest_pair).image_id1 << " "
  //           << view_graph.image_pairs.at(lowest_pair).image_id2 << std::endl;
  // for (auto const& pair_id : valid_pair_ids) {
  //   glomap::ImagePair& image_pair = view_graph.image_pairs.at(pair_id);
  //   if (pair_id != highest_pair && pair_id != lowest_pair) continue;
  //   const glomap::Image& image1 = images.at(image_pair.image_id1);
  //   const glomap::Image& image2 = images.at(image_pair.image_id2);
  //   std::string name_1 = image1.file_name, name_2 = image2.file_name;
  //   Eigen::Matrix3d rotation_1, rotation_2;
  //   Eigen::Vector3d GT_translation;

  //   if (data_type_ == colmap_type) {
  //     if (colmap_GT_poses.find(name_1) == colmap_GT_poses.end() ||
  //         colmap_GT_poses.find(name_2) == colmap_GT_poses.end()) {
  //       LOG(ERROR) << "wrong colmap GT index " << name_1 << " vs "
  //                  << colmap_GT_poses.begin()->first << " " << name_2;
  //       // std::cin.get();
  //       continue;
  //     }
  //     rotation_1 = colmap_GT_poses[name_1].first.toRotationMatrix();
  //     rotation_2 = colmap_GT_poses[name_2].first.toRotationMatrix();
  //     GT_translation =
  //         rotation_2 *
  //         (-rotation_1.transpose() * colmap_GT_poses[name_1].second +
  //          rotation_2.transpose() * colmap_GT_poses[name_2].second);
  //   } else {
  //     uint32_t index_1;
  //     if (name_1.substr(0, 7) == "image_2") {
  //       index_1 = std::stoi(name_1.substr(8, 6)) + 1;
  //     } else if (name_1.substr(0, 7) == "image_3") {
  //       index_1 =
  //           std::stoi(name_1.substr(8, 6)) + KITTI_GT_poses.size() / 2 + 1;
  //     } else {
  //       index_1 = std::stoi(name_1.substr(0, 5));
  //     }
  //     uint32_t index_2;
  //     if (name_2.substr(0, 7) == "image_2") {
  //       index_2 = std::stoi(name_2.substr(8, 6)) + 1;
  //     } else if (name_2.substr(0, 7) == "image_3") {
  //       index_2 =
  //           std::stoi(name_2.substr(8, 6)) + KITTI_GT_poses.size() / 2 + 1;
  //     } else {
  //       index_2 = std::stoi(name_2.substr(0, 5));
  //     }

  //     if (KITTI_GT_poses.find(index_1) == KITTI_GT_poses.end() ||
  //         KITTI_GT_poses.find(index_2) == KITTI_GT_poses.end()) {
  //       LOG(ERROR) << "wrong KITTI GT index";
  //       pause();
  //     }
  //     rotation_1 = KITTI_GT_poses[index_1].first.toRotationMatrix();
  //     rotation_2 = KITTI_GT_poses[index_2].first.toRotationMatrix();

  //     GT_translation = rotation_2 * (KITTI_GT_poses[index_1].second -
  //                                    KITTI_GT_poses[index_2].second);
  //   }

  //   double rota_angle = glomap::CalcAngle(
  //       rotation_2 * rotation_1.transpose(),
  //       image_pair.cam2_from_cam1.rotation.toRotationMatrix());

  //   double trans_angle = glomap::RadToDeg(
  //       std::acos(GT_translation.normalized().transpose() *
  //                 image_pair.cam2_from_cam1.translation.normalized()));

  //   std::cout << "pair id: " << image_pair.image_id1 << " "
  //             << image_pair.image_id2 << " rot angle: " << rota_angle
  //             << " trans angle: " << trans_angle
  //             << " inliers num: " << image_pair.inliers.size()
  //             << " eigen weight: " << image_pair.eigen_weight << std::endl;
  //   std::cout << image_pair.cam2_from_cam1.ToMatrix() << std::endl;
  //   std::cout << "features: " << std::endl;
  //   for (auto index : image_pair.inliers) {
  //     const int feature_1 = image_pair.matches(index, 0);
  //     const int feature_2 = image_pair.matches(index, 1);
  //     std::cout << image1.features.at(feature_1).transpose() << " "
  //               << image2.features.at(feature_2).transpose() << std::endl;
  //   }
  // if (image_pair.eigen_score < 1e-5 && image_pair.eigen_weight > 0) {
  //   std::cout << "pair id: " << image_pair.image_id1 << " "
  //             << image_pair.image_id2 << " rotation angle: " << rota_angle
  //             << " trans angle : " << trans_angle
  //             << " eigen score: " << image_pair.eigen_score << std::endl;
  // }
  // if (trans_angle > 90) {
  //   auto vec1 = image_pair.cam2_from_cam1.translation.normalized();
  //   auto vec2 = GT_translation.normalized();
  //   double norm = GT_translation.norm();
  //   std::cout << "pair id: " << image_pair.image_id1 << " "
  //             << image_pair.image_id2 << " rotation angle: " << rota_angle
  //             << " trans angle : " << trans_angle
  //             << " inlier num: " << image_pair.inliers.size()
  //             << " inlier ratio: " << image_pair.inlier_ratio
  //             << " front ratio: " << image_pair.front_ratio
  //             << " estimated trans " << vec1.transpose()
  //             << " GT trans: " << vec2.transpose() << " norm: " << norm
  //             << " Eigen Value: " << image_pair.eigen_vec.transpose()
  //             << std::endl;
  //   // std::cout << "pair id: " << image_pair.image_id1 << " "
  //   //           << image_pair.image_id2 << " rotation angle: " <<
  //   rota_angle
  //   //           << " trans angle : " << trans_angle
  //   //           << " inlier num: " << image_pair.inliers.size() <<
  //   std::endl;
  // }
  // }
  // pause();
  file1.close();
  LOG(INFO) << histo_rota.ToString("Relative Rotation Angular Errors:");
  LOG(INFO) << histo_trans.ToString("Relative Translation Angular Errors:");
  //   std::cout << " inlier edges: " << inlier_nums << " inlier ratio: "
  //             << static_cast<float>(inlier_nums) /
  //                    static_cast<float>(valid_pair_ids.size())
  //             << " wrong num: " << valid_pair_ids.size() - inlier_nums
  //             << std::endl;
}

void EvaluateRelRotForMultiCamera(
    const std::string& gt_path,
    glomap::ViewGraph& view_graph,
    std::unordered_map<glomap::image_t, glomap::Image>& images,
    const std::unordered_map<glomap::camera_t, glomap::Rigid3d>& rel_from_refs,
    const std::unordered_map<glomap::image_t, glomap::image_t>& image_ref_id,
    const std::string write_path) {
  std::unordered_map<glomap::image_t, glomap::image_t> rig_ref_images;
  for (const auto& [image_id, rig_id] : image_ref_id) {
    const auto image = images.at(image_id);
    if (image.camera_id == 1) {
      rig_ref_images[rig_id] = image_id;
    }
  }

  Histogram<double> histo_rota(0, 180, 18);
  histo_rota.Clear();
  std::vector<glomap::image_pair_t> valid_pair_ids;
  for (auto& [image_pair_id, image_pair] : view_graph.image_pairs) {
    if (!image_pair.is_valid) continue;
    valid_pair_ids.emplace_back(image_pair_id);
  }

  std::unordered_map<glomap::image_t,
                     std::pair<Eigen::Quaterniond, Eigen::Vector3d>>
      KITTI_GT_poses;

  ReadKITTIGT(gt_path, KITTI_GT_poses);

  // std::ofstream file1("./data/trans_CDF.txt", std::ios::trunc);
  std::ofstream file1;
  if (write_path != "") {
    file1.open(write_path, std::ios::out | std::ios::trunc);
    CHECK(file1.is_open()) << write_path;
  }
  // glomap::image_pair_t highest_pair = 0, lowest_pair = 0;
  // double highest_score = 0.0, lowest_score = 10.0;
  for (auto const& pair_id : valid_pair_ids) {
    glomap::ImagePair& image_pair = view_graph.image_pairs.at(pair_id);
    const auto ref_image_id1 =
        rig_ref_images.at(image_ref_id.at(image_pair.image_id1));
    const auto ref_image_id2 =
        rig_ref_images.at(image_ref_id.at(image_pair.image_id2));

    const auto& image_1 = images.at(image_pair.image_id1);
    const auto& image_2 = images.at(image_pair.image_id2);

    const auto gt_index_1 = stoi(std::filesystem::path(image_1.file_name)
                                     .filename()
                                     .string()
                                     .substr(0, 10)) +
                            1;
    const auto gt_index_2 = stoi(std::filesystem::path(image_2.file_name)
                                     .filename()
                                     .string()
                                     .substr(0, 10)) +
                            1;
    Eigen::Matrix3d rotation_1, rotation_2;

    if (KITTI_GT_poses.find(gt_index_1) == KITTI_GT_poses.end() ||
        KITTI_GT_poses.find(gt_index_2) == KITTI_GT_poses.end()) {
      continue;
    }

    rotation_1 =
        rel_from_refs.at(image_1.camera_id).rotation.toRotationMatrix() *
        KITTI_GT_poses[gt_index_1].first.toRotationMatrix();
    rotation_2 =
        rel_from_refs.at(image_2.camera_id).rotation.toRotationMatrix() *
        KITTI_GT_poses[gt_index_2].first.toRotationMatrix();

    double rota_angle = glomap::CalcAngle(
        rotation_2 * rotation_1.transpose(),
        image_pair.cam2_from_cam1.rotation.toRotationMatrix());

    if (std::isnan(rota_angle)) {
      LOG(ERROR) << "orientation error";
      LOG(ERROR) << rota_angle << std::endl
                 << image_pair.cam2_from_cam1.rotation.toRotationMatrix()
                 << std::endl
                 << rotation_2 << std::endl;
      std::cin.get();
    }
    histo_rota.Add(rota_angle);
    // if (rota_angle > 10)
    //   std::cout << "image ids: " << image_pair.image_id1 << " "
    //             << image_pair.image_id2 << " " << rota_angle << std::endl;
  }

  file1.close();
  LOG(INFO) << histo_rota.ToString("Relative Rotation Angular Errors:");
}

void CalculateAUC(const std::string& gt_path,
                  glomap::ViewGraph& view_graph,
                  std::unordered_map<glomap::image_t, glomap::Image>& images,
                  std::vector<double> angle_thres) {
  // std::cout << "AUC AUC" << std::endl;
  DataType data_type_ =
      gt_path.find("KITTI") != std::string::npos ? KITTI_type : colmap_type;

  std::vector<glomap::image_pair_t> valid_pair_ids;
  for (auto& [image_pair_id, image_pair] : view_graph.image_pairs) {
    if (!image_pair.is_valid) continue;
    valid_pair_ids.emplace_back(image_pair_id);
  }
  // int registered_image_num =
  // view_graph.KeepLargestConnectedComponents(images);
  int registered_image_num = view_graph.num_images;
  // std::cout << "input images num: " << registered_image_num
  //           << " input edges num: " << valid_pair_ids.size() << std::endl;
  std::unordered_map<std::string,
                     std::pair<Eigen::Quaterniond, Eigen::Vector3d>>
      colmap_GT_poses;
  std::unordered_map<glomap::image_t,
                     std::pair<Eigen::Quaterniond, Eigen::Vector3d>>
      KITTI_GT_poses;
  ////////////////////////////////////////////////////////////////////////////
  // Storing the estimated and ground truth camera poses
  ////////////////////////////////////////////////////////////////////////////
  std::vector<std::pair<Eigen::Matrix3d, Eigen::Matrix3d>> dst_src_rotations;
  std::vector<std::pair<Eigen::Vector3d, Eigen::Vector3d>> dst_src_positions;
  dst_src_rotations.reserve(registered_image_num);
  dst_src_positions.reserve(registered_image_num);

  if (data_type_ == colmap_type) {
    ReadColmapGT(gt_path, colmap_GT_poses);
    if (colmap_GT_poses.size() == 0) return;
    // LOG(INFO) << "RES colmap GT size: " << colmap_GT_poses.size() <<
    // std::endl;
  } else {
    ReadKITTIGT(gt_path, KITTI_GT_poses);
    if (KITTI_GT_poses.size() == 0) return;
    // LOG(INFO) << "RES KITTI GT size: " << KITTI_GT_poses.size() << std::endl;
  }

  for (auto& [image_id, image] : images) {
    if (!image.is_registered) continue;
    const std::string& image_name = image.file_name;
    Eigen::Quaternion rotation = Eigen::Quaterniond::Identity();
    Eigen::Vector3d position = Eigen::Vector3d::Zero();

    if (data_type_ == colmap_type) {
      const auto& pose = colmap_GT_poses.find(image_name);
      if (pose == colmap_GT_poses.end()) {
        LOG(ERROR) << "wrong GT index";
        // std::cin.get();
        continue;
      }
      rotation = pose->second.first;
      position = rotation.inverse() * (-pose->second.second);
    } else {
      uint32_t KITTI_GT_index;
      if (image_name.substr(0, 7) == "image_2") {
        KITTI_GT_index = std::stoi(image_name.substr(8, 6)) + 1;
      } else if (image_name.substr(0, 7) == "image_3") {
        KITTI_GT_index =
            std::stoi(image_name.substr(8, 6)) + KITTI_GT_poses.size() / 2 + 1;
      }
      const auto& pose = KITTI_GT_poses.find(KITTI_GT_index);
      if (pose == KITTI_GT_poses.end()) {
        LOG(ERROR) << "wrong GT index";
        std::cin.get();
      }
      rotation = pose->second.first;
      position = pose->second.second;
    }
    dst_src_rotations.emplace_back(
        std::make_pair(rotation.toRotationMatrix(),
                       image.cam_from_world.rotation.toRotationMatrix()));
    dst_src_positions.emplace_back(
        std::make_pair(position,
                       -(image.cam_from_world.rotation.inverse() *
                         image.cam_from_world.translation)));
  }
  CHECK_EQ(dst_src_rotations.size(), registered_image_num);

  ////////////////////////////////////////////////////////////////////////////
  // Calculate the rotation error iteratively
  ////////////////////////////////////////////////////////////////////////////
  std::vector<double> orientation_residuals, temp_orientation_residuals;
  orientation_residuals.reserve(dst_src_rotations.size());
  orientation_residuals.clear();
  temp_orientation_residuals.reserve(dst_src_rotations.size());
  temp_orientation_residuals.clear();
  double best_median_angle = std::numeric_limits<double>::max();
  Eigen::Matrix3d best_src2dst_rotation = Eigen::Matrix3d::Identity();
  std::vector<double> adjustment_0, adjustment_1, adjustment_2;
  adjustment_0.reserve(dst_src_rotations.size());
  adjustment_1.reserve(dst_src_rotations.size());
  adjustment_2.reserve(dst_src_rotations.size());
  for (int time = 0; time < 4; time++) {
    // Set the first image selected as the reference and transfer all cameras to
    // the reference coordinate system
    int index = colmap::RandomUniformInteger(
        0, static_cast<int>(dst_src_rotations.size() - 1));
    const Eigen::Matrix3d base_dst_rotation = dst_src_rotations[index].first;
    const Eigen::Matrix3d base_src_rotation = dst_src_rotations[index].second;
    const Eigen::Matrix3d base_src2dst_rotation =
        base_src_rotation.transpose() * base_dst_rotation;
    Eigen::Matrix3d src2dst_rotation = base_src2dst_rotation;
    // for (auto& dst_src_rotation : dst_src_rotations) {
    //   dst_src_rotation.second = dst_src_rotation.second *
    //   base_src2dst_rotation;
    // }
    Eigen::Matrix3d check_rotation, truth_rotation;
    double angle_adjustment = std::numeric_limits<double>::max();
    int times = 0;
    while (angle_adjustment > 1e-5) {
      times++;
      if (times > 1e5) break;
      adjustment_0.clear();
      adjustment_1.clear();
      adjustment_2.clear();
      // orientation_residuals.clear();
      Eigen::Vector3d median_adjustment_orientation = Eigen::Vector3d::Zero();
      size_t i = 0;
      for (auto const& dst_src_rotation : dst_src_rotations) {
        //^{B}_{B^{\prime}}R=^{B}_{G}R \cdot
        //^{G}_{A}R \cdot
        //^{A}_{G^{\prime}}R \cdot
        //^{G^{\prime}}_{B^{\prime}}R
        const Eigen::Matrix3d relative_adjustment_rotation =
            ((dst_src_rotation.second * src2dst_rotation).transpose() *
             dst_src_rotation.first)
                .eval();
        Eigen::Vector3d adjustment_orientation;
        ceres::RotationMatrixToAngleAxis(
            ceres::ColumnMajorAdapter3x3(relative_adjustment_rotation.data()),
            adjustment_orientation.data());

        adjustment_0.emplace_back(adjustment_orientation(0));
        adjustment_1.emplace_back(adjustment_orientation(1));
        adjustment_2.emplace_back(adjustment_orientation(2));
        // orientation_residuals.emplace_back(error_orientation.norm());
        // sum_error_orientation +=
        // error_orientation;

        // std::cout << i << "\t" <<
        // image_name_indices[i] << "\t"
        //           <<
        //           sum_error_orientation.transpose()
        //           << std::endl;
        i++;
      }
      // sum_error_orientation /=
      // static_cast<double>(dst_src_rotations.size());
      median_adjustment_orientation(0) = colmap::Median(adjustment_0);
      median_adjustment_orientation(1) = colmap::Median(adjustment_1);
      median_adjustment_orientation(2) = colmap::Median(adjustment_2);
      angle_adjustment = median_adjustment_orientation.norm();
      Eigen::Matrix3d median_adjustment_rotation;
      ceres::AngleAxisToRotationMatrix(
          median_adjustment_orientation.data(),
          ceres::ColumnMajorAdapter3x3(median_adjustment_rotation.data()));
      src2dst_rotation = src2dst_rotation * median_adjustment_rotation;
    }

    temp_orientation_residuals.clear();
    for (auto& dst_src_rotation : dst_src_rotations) {
      temp_orientation_residuals.emplace_back(CalcRotAngle(
          dst_src_rotation.first, dst_src_rotation.second * src2dst_rotation));
    }
    if (best_median_angle > colmap::Median(temp_orientation_residuals)) {
      best_median_angle = colmap::Median(temp_orientation_residuals);
      std::swap(orientation_residuals, temp_orientation_residuals);
      best_src2dst_rotation = src2dst_rotation;
    }
  }
  double RMS = 0.0;
  for (auto const& orientation_residual : orientation_residuals) {
    RMS += orientation_residual * orientation_residual;
  }

  // LOG(INFO) << colmap::StringPrintf(
  //     "best angle error mean: %.6f median: %.6f RMS: %.6f "
  //     "max: %.6f",
  //     colmap::Mean(orientation_residuals),
  //     colmap::Median(orientation_residuals),
  //     std::sqrt(RMS / orientation_residuals.size()),
  //     *std::max_element(orientation_residuals.begin(),
  //                       orientation_residuals.end()));
  ////////////////////////////////////////////////////////////////////////////
  // Calcualte the AUC error with all image pairs
  ////////////////////////////////////////////////////////////////////////////
  const uint32_t all_pairs_num =
      (registered_image_num * (registered_image_num - 1)) >> 1;
  std::vector<double> pairs_angle_errors;
  pairs_angle_errors.reserve(all_pairs_num);
  for (int i = 0; i < registered_image_num - 1; i++) {
    for (int j = i + 1; j < registered_image_num; j++) {
      const auto& dst_src_rotation_i = dst_src_rotations.at(i);
      const auto& dst_src_rotation_j = dst_src_rotations.at(j);
      const auto& dst_src_position_i = dst_src_positions.at(i);
      const auto& dst_src_position_j = dst_src_positions.at(j);

      const Eigen::Matrix3d dst_relative_rotation =
          dst_src_rotation_j.first * dst_src_rotation_i.first.transpose();
      const Eigen::Matrix3d src_relative_rotation =
          dst_src_rotation_j.second * dst_src_rotation_i.second.transpose();
      const Eigen::Vector3d dst_rel_translation =
          dst_src_position_i.first - dst_src_position_j.first;
      const Eigen::Vector3d src_rel_translation =
          best_src2dst_rotation.transpose() *
          (dst_src_position_i.second - dst_src_position_j.second);

      pairs_angle_errors.emplace_back(
          std::max(CalcRotAngle(dst_relative_rotation, src_relative_rotation),
                   CalcTransAngle(dst_rel_translation, src_rel_translation)));
    }
  }
  std::sort(angle_thres.begin(), angle_thres.end());
  auto aucs = ComputeAUC(pairs_angle_errors, angle_thres, 1e-3);

  const uint32_t thres_num = angle_thres.size();
  CHECK_EQ(aucs.size(), thres_num);
  std::ostringstream AUC_result;
  for (int i = 0; i < thres_num; i++) {
    AUC_result << " AUC @ " << angle_thres.at(i) << "\u00B0: " << aucs.at(i)
               << " ";
  }
  LOG(INFO) << AUC_result.str();
}

void EvaluateModel(const std::string& gt_path,
                        const std::string& reconstuction_path) {
  std::unordered_map<std::string,
                     std::pair<Eigen::Quaterniond, Eigen::Vector3d>>
      colmap_GT_poses;
  std::unordered_map<glomap::image_t,
                     std::pair<Eigen::Quaterniond, Eigen::Vector3d>>
      KITTI_GT_poses;
  
  DataType data_type_;

  if (gt_path.find("KITTI") != std::string::npos)
    data_type_ = KITTI_type;
  else if (gt_path.find("SLAM") != std::string::npos)
    data_type_ = SLAM_type;
  else if (gt_path.find("LaMAR") != std::string::npos)
    data_type_ = lamar_type;
  else
    data_type_ = colmap_type;

  if (data_type_ == colmap_type) {
    ReadColmapGT(gt_path, colmap_GT_poses);
    if (colmap_GT_poses.size() == 0) {
      return;
    }
  }
  if (data_type_ == KITTI_type) {
    ReadKITTIGT(gt_path, KITTI_GT_poses);
    // LOG(INFO) << "RES KITTI GT size: " << KITTI_GT_poses.size() << std::endl;
    if (KITTI_GT_poses.size() == 0) {
      return;
    }
  }

  if (data_type_ == SLAM_type) {
    ReadSLAMGT(gt_path, colmap_GT_poses);
    // LOG(INFO) << "RES SLAM GT size: " << colmap_GT_poses.size() << std::endl;
  }

  colmap::Reconstruction reconstruction;
  reconstruction.ReadBinary(reconstuction_path);
  if (reconstruction.NumImages() == 0) {
    LOG(ERROR) << "No images found in reconstruction at " << reconstuction_path;
    return;
  }
  std::vector<std::pair<Eigen::Quaterniond, Eigen::Quaterniond>> dst_src_rotations;
  std::vector<Eigen::Vector3d> src_translations, dst_translations;
  for(auto& [image_id, image] : reconstruction.Images()) {
    const std::string& image_name = image.Name();
    Eigen::Quaterniond rotation = Eigen::Quaterniond::Identity();
    Eigen::Vector3d position = Eigen::Vector3d::Zero();

    // const auto& pose = colmap_GT_poses.find(image_name);
    // if (pose == colmap_GT_poses.end()) {
    //   continue;
    // }
    // rotation = pose->second.first;
    // position = rotation.inverse() * (-pose->second.second);

    if (gt_path.find("KITTI360") != std::string::npos) {
      if (image.CameraId() != 1) continue;
      const auto& pose =
          KITTI_GT_poses.find(stoi(std::filesystem::path(image_name)
                                       .filename()
                                       .string()
                                       .substr(0, 10)) +
                              1);
      if (pose != KITTI_GT_poses.end()) {
        rotation = pose->second.first;
        position = pose->second.second;
      } else
        continue;
    }
    else if (gt_path.find("KITTI") != std::string::npos) {
      uint32_t KITTI_GT_index;
      if (image_name.substr(0, 7) == "image_2") {
        KITTI_GT_index = std::stoi(image_name.substr(8, 6)) + 1;
      } else if (image_name.substr(0, 7) == "image_3") {
        KITTI_GT_index =
            std::stoi(image_name.substr(8, 6)) + KITTI_GT_poses.size() / 2 + 1;
      } else {
        KITTI_GT_index = std::stoi(image_name.substr(0, 5));
      }
      const auto& pose = KITTI_GT_poses.find(KITTI_GT_index);
      if (pose != KITTI_GT_poses.end()) {
        rotation = pose->second.first;
        position = pose->second.second;
      } else
        continue;
    } else if (data_type_ == colmap_type) {
      const auto& pose = colmap_GT_poses.find(image_name);
      if (pose == colmap_GT_poses.end()) {
        // LOG(ERROR) << "wrong GT index: " << image_name;
        // std::cin.get();
        continue;
      }
      rotation = pose->second.first;
      position = rotation.inverse() * (-pose->second.second);
    } else if (data_type_ == SLAM_type) {
     if (image.CameraId() != 1) continue;
      const auto file_name =
          std::filesystem::path(image_name).filename().string();
      const auto& pose = colmap_GT_poses.find(
          file_name.substr(0, file_name.size() - 8) + "0000000");
      if (pose == colmap_GT_poses.end()) {
        continue;
      }
      rotation = pose->second.first.inverse();
      position = pose->second.second;
    } else {
      LOG(ERROR) << "Unknown GT type";
      return;
    }

    dst_src_rotations.emplace_back(
        std::make_pair(rotation, image.CamFromWorld().rotation));
    src_translations.emplace_back(image.ProjectionCenter());
    dst_translations.emplace_back(position);
    // LOG(INFO) << "Image: " << image_name
    //  <<" position gt: " << position.transpose()
    //  << " position est: " << image.ProjectionCenter().transpose();
  }
  // LOG(INFO) << "Reconstruction size: " << dst_src_rotations.size();

  {
    std::vector<double> orientation_residuals;
    orientation_residuals.reserve(dst_src_rotations.size());
    std::vector<Eigen::Quaterniond> all_dst_from_src;
    all_dst_from_src.reserve(dst_src_rotations.size());
    // all src_from_dst = conjugate(rotation_from_dst) * rotation_from_src
    for (const auto& dst_src_rotation : dst_src_rotations) {
      all_dst_from_src.emplace_back(dst_src_rotation.first.conjugate() *
                                    dst_src_rotation.second);
    }
    MedianRotations(all_dst_from_src, orientation_residuals);

    double sum = 0.0, squrare_sum = 0.0, max = 0.0;
    for (auto& residual : orientation_residuals) {
      residual = glomap::RadToDeg(residual);
      sum += residual;
      squrare_sum += residual * residual;
      max = std::max(max, residual);
    }

    LOG(INFO) << colmap::StringPrintf(
        "# of images: %d, rotation error mean: %.6f median: %.6f RMS: %.6f "
        "max: %.6f",
        static_cast<int>(orientation_residuals.size()),
        sum / orientation_residuals.size(),
        colmap::Median(orientation_residuals),
        std::sqrt(squrare_sum / orientation_residuals.size()), max);
  }

  {
    std::vector<double> translation_residuals;
    CHECK_EQ(src_translations.size(), dst_translations.size());
    colmap::RANSACOptions ransac_options;
    ransac_options.max_error = 2.0;  // 2.0
    ransac_options.min_inlier_ratio = 0.1;
    ransac_options.confidence = 0.999;
    ransac_options.min_num_trials = 512;

    std::vector<double> best_result(5);
    const int iter = 128;  // 30
    for (int i = 0; i < iter; i++) {
      colmap::LORANSAC<colmap::SimilarityTransformEstimator<3, true>,
                       colmap::SimilarityTransformEstimator<3, true>>
          translation_ransac(ransac_options);

      const auto report =
          translation_ransac.Estimate(src_translations, dst_translations);
      const Eigen::Matrix3x4d matrix_v = report.model;
      if (!report.success) LOG(ERROR) << "RANSAC not successful";

      colmap::SimilarityTransformEstimator<3, true>::Residuals(
          src_translations, dst_translations, matrix_v, &translation_residuals);
      double RMS_translations = 0.0;
      for (auto& translation_residual : translation_residuals) {
        RMS_translations += translation_residual;
        translation_residual = std::sqrt(translation_residual);
      }

      const double median_residuals = colmap::Median(translation_residuals);
      ransac_options.max_error = median_residuals;

      if (i == 0) {
        best_result[0] = colmap::Mean(translation_residuals);
        best_result[1] = median_residuals;
        best_result[2] = std::sqrt(RMS_translations / src_translations.size());
        best_result[3] = *std::max_element(translation_residuals.begin(),
                                           translation_residuals.end());
        best_result[4] = report.support.num_inliers /
                         static_cast<double>(src_translations.size());
      } else if (static_cast<uint32_t>(median_residuals * 100) <
                     static_cast<uint32_t>(best_result[1] * 100) ||
                 (static_cast<uint32_t>(median_residuals * 100) ==
                      static_cast<uint32_t>(best_result[1] * 100) &&
                  static_cast<uint32_t>(colmap::Mean(translation_residuals) *
                                        100) <
                      static_cast<uint32_t>(best_result[0] * 100)) ||
                 (static_cast<uint32_t>(median_residuals * 100) ==
                      static_cast<uint32_t>(best_result[1] * 100) &&
                  static_cast<uint32_t>(colmap::Mean(translation_residuals) *
                                        100) ==
                      static_cast<uint32_t>(best_result[0] * 100) &&
                  static_cast<uint32_t>(
                      std::sqrt(RMS_translations / src_translations.size()) *
                      100) < static_cast<uint32_t>(best_result[2] * 100))) 
          {
        best_result[0] = colmap::Mean(translation_residuals);
        best_result[1] = median_residuals;
        best_result[2] = std::sqrt(RMS_translations / src_translations.size());
        best_result[3] = *std::max_element(translation_residuals.begin(),
                                           translation_residuals.end());
        best_result[4] = report.support.num_inliers /
                         static_cast<double>(src_translations.size());
      }
    }
    LOG(INFO) << colmap::StringPrintf(
        "# of images: %d, translation error mean: %.6f median: %.6f RMS: "
        "%.6f "
        "max: %.6f inlier ratio: %.6f",
        static_cast<int>(src_translations.size()),
        best_result[0],
        best_result[1],
        best_result[2],
        best_result[3],
        best_result[4]);
  }
}

void CalculateResiduals(
    const std::string& gt_path,
    glomap::ViewGraph& view_graph,
    std::unordered_map<glomap::image_t, glomap::Image>& images,
    CalculateMode mode,
  std::vector<double>* errors) {
  DataType data_type_;

  if (gt_path.find("KITTI") != std::string::npos)
    data_type_ = KITTI_type;
  else if (gt_path.find("SLAM") != std::string::npos)
    data_type_ = SLAM_type;
  else if (gt_path.find("LaMAR") != std::string::npos)
    data_type_ = colmap_type;
  else
    data_type_ = pose_type; 

  std::vector<glomap::image_pair_t> valid_pair_ids;
  for (auto& [image_pair_id, image_pair] : view_graph.image_pairs) {
    if (!image_pair.is_valid) continue;
    valid_pair_ids.emplace_back(image_pair_id);
  }
  // int registered_image_num =
  // view_graph.KeepLargestConnectedComponents(images);
  int registered_image_num = view_graph.num_images;
    if (view_graph.num_images == 0) {
    registered_image_num = images.size();
  }
  // LOG(INFO) << "input images num: " << registered_image_num;
  std::unordered_map<std::string,
                     std::pair<Eigen::Quaterniond, Eigen::Vector3d>>
      colmap_GT_poses;
  std::unordered_map<glomap::image_t,
                     std::pair<Eigen::Quaterniond, Eigen::Vector3d>>
      KITTI_GT_poses;
  ////////////////////////////////////////////////////////////////////////////
  // generate the sequence of residuals
  ////////////////////////////////////////////////////////////////////////////
  std::vector<std::string> image_name_indices;
  std::vector<std::pair<Eigen::Quaterniond, Eigen::Quaterniond>>
      dst_src_rotations;
  // src: estimated dst：ground truth
  std::vector<Eigen::Vector3d> src_translations, dst_translations,
      gps_translations;
  image_name_indices.reserve(registered_image_num);
  dst_src_rotations.reserve(registered_image_num);
  src_translations.reserve(registered_image_num);
  dst_translations.reserve(registered_image_num);

  Eigen::Matrix3d src_rotation, dst_rotation;

  if (data_type_ == colmap_type) {
    ReadColmapGT(gt_path, colmap_GT_poses);
    // LOG(INFO) << "RES colmap GT size: " << colmap_GT_poses.size() << std::endl;
    if (colmap_GT_poses.size() == 0) return;
  } 
  else if (data_type_ == pose_type) {
    ReadPoseGT(gt_path, colmap_GT_poses);
    // LOG(INFO) << "RES pose GT size: " << colmap_GT_poses.size() << std::endl;
    if (colmap_GT_poses.size() == 0) return;
  }
  else if (data_type_ == lamar_type) {
    ReadColmapGT(gt_path, colmap_GT_poses);
    std::unordered_map<std::string,
                       std::pair<Eigen::Quaterniond, Eigen::Vector3d>>
        lamar_GT_poses;
    for (const auto& [name, pose] : colmap_GT_poses) {
      std::vector<std::string> parts;
      std::stringstream ss(name);
      std::string item;
      // Split the string using getline
      while (std::getline(ss, item, '/')) {
        parts.push_back(item);
      }
      if (parts.size() != 6) continue;  // not captured by AR
      std::string ext = parts[5].substr(parts[5].size() - 4);
      parts[5] = parts[5].substr(0, parts[5].size() - 8) + ext;
      std::string new_name = parts[4] + "/" + parts[2] + "+" + parts[5];
      lamar_GT_poses[new_name] = pose;
    }
    std::swap(colmap_GT_poses, lamar_GT_poses);
    LOG(INFO) << "RES LaMAR GT size: " << colmap_GT_poses.size() << std::endl;
    if (colmap_GT_poses.size() == 0) return;
  } else if (data_type_ == SLAM_type) {
    ReadSLAMGT(gt_path, colmap_GT_poses);
    // LOG(INFO) << "RES SLAM GT size: " << colmap_GT_poses.size() << std::endl;
    if (colmap_GT_poses.size() == 0) return;
  } else {
    ReadKITTIGT(gt_path, KITTI_GT_poses);
    // LOG(INFO) << "RES KITTI GT size: " << KITTI_GT_poses.size() << std::endl;
    if (KITTI_GT_poses.size() == 0) return;
  }

  for (auto& [image_id, image] : images) {
    if (!image.is_registered) continue;
    const std::string& image_name = image.file_name;
    Eigen::Quaternion rotation = Eigen::Quaterniond::Identity();
    Eigen::Vector3d position = Eigen::Vector3d::Zero();

    if (data_type_ == colmap_type) {
      const auto& pose = colmap_GT_poses.find(image_name);
      if (pose == colmap_GT_poses.end()) {
        // LOG(ERROR) << "wrong GT index: " << image_name;
        // std::cin.get();
        continue;
      }
      rotation = pose->second.first;
      position = rotation.inverse() * (-pose->second.second);
    } 
    else if (data_type_ == pose_type) {
      const auto& pose = colmap_GT_poses.find(image_name);
      if (pose == colmap_GT_poses.end()) {
        // LOG(ERROR) << "wrong GT index: " << image_name;
        // std::cin.get();
        continue;
      }
      rotation = pose->second.first;
      position = pose->second.second;
    }
    else if (gt_path.find("LaMAR") != std::string::npos) {
      const auto& pose = colmap_GT_poses.find(image_name);
      if (pose == colmap_GT_poses.end()) {
        // LOG(ERROR) << "wrong GT index: " << colmap_GT_poses.begin()->first;
        continue;
      }
      rotation = pose->second.first;
      position = rotation.inverse() * (-pose->second.second);
    } else if (gt_path.find("SLAM") != std::string::npos) {
      if (image.camera_id != 1) continue;
      const auto file_name =
          std::filesystem::path(image_name).filename().string();
      const auto& pose = colmap_GT_poses.find(
          file_name.substr(0, file_name.size() - 8) + "0000000");
      if (pose == colmap_GT_poses.end()) {
        // LOG(ERROR) << "wrong GT index: "
        //            << std::filesystem::path(image_name)
        //                       .filename()
        //                       .string()
        //                       .substr(0, 7) +
        //                   "0000000";
        continue;
      }
      rotation = pose->second.first.inverse();
      position = pose->second.second;
    } else if (gt_path.find("KITTI360") != std::string::npos) {
      if (image.camera_id != 1) continue;
      const auto& pose =
          KITTI_GT_poses.find(stoi(std::filesystem::path(image_name)
                                       .filename()
                                       .string()
                                       .substr(0, 10)) +
                              1);
      if (pose != KITTI_GT_poses.end()) {
        rotation = pose->second.first;
        position = pose->second.second;
      } else
        continue;
    } else {
      uint32_t KITTI_GT_index;
      if (image_name.substr(0, 7) == "image_2") {
        KITTI_GT_index = std::stoi(image_name.substr(8, 6)) + 1;
      } else if (image_name.substr(0, 7) == "image_3") {
        KITTI_GT_index =
            std::stoi(image_name.substr(8, 6)) + KITTI_GT_poses.size() / 2 + 1;
      } else {
        KITTI_GT_index = std::stoi(image_name.substr(0, 5));
      }
      const auto& pose = KITTI_GT_poses.find(KITTI_GT_index);
      if (pose == KITTI_GT_poses.end()) {
        LOG(ERROR) << "wrong GT index";
        std::cin.get();
      }
      rotation = pose->second.first;
      position = pose->second.second;
    }
    image_name_indices.emplace_back(image_name);
    dst_src_rotations.emplace_back(
        std::make_pair(rotation, image.cam_from_world.rotation));
    dst_translations.emplace_back(position);
    src_translations.emplace_back(-(image.cam_from_world.rotation.inverse() *
                                    image.cam_from_world.translation));
  }

  if(src_translations.size() <= 10){
    return;
  }

  ////////////////////////////////////////////////////////////////////////////
  // Calculate the rotation error iteratively
  ////////////////////////////////////////////////////////////////////////////
  std::vector<double> orientation_residuals;
  orientation_residuals.reserve(dst_src_rotations.size());

  if (mode != OnlyTA) {
    std::vector<Eigen::Quaterniond> all_dst_from_src;
    all_dst_from_src.reserve(dst_src_rotations.size());
    // all src_from_dst = conjugate(rotation_from_dst) * rotation_from_src
    for (const auto& dst_src_rotation : dst_src_rotations) {
      all_dst_from_src.emplace_back(dst_src_rotation.first.conjugate() *
                                    dst_src_rotation.second);
    }
    MedianRotations(all_dst_from_src, orientation_residuals);

    double sum = 0.0, squrare_sum = 0.0, max = 0.0;
    for (auto& residual : orientation_residuals) {
      residual = glomap::RadToDeg(residual);
      sum += residual;
      squrare_sum += residual * residual;
      max = std::max(max, residual);
    }

    LOG(INFO) << colmap::StringPrintf(
        "image num: %d, best angle error mean: %.6f median: %.6f RMS: %.6f "
        "max: %.6f",
        static_cast<int>(orientation_residuals.size()),
        sum / orientation_residuals.size(),
        colmap::Median(orientation_residuals),
        std::sqrt(squrare_sum / orientation_residuals.size()),
        max);

    if(errors && errors->size() > 0) {
      errors->push_back(sum / orientation_residuals.size());
      errors->push_back(colmap::Median(orientation_residuals));
      errors->push_back(std::sqrt(squrare_sum / orientation_residuals.size()));
      errors->push_back(max);
    }
  }

  // std::vector<double> orientation_residuals, temp_orientation_residuals;
  // orientation_residuals.reserve(dst_src_rotations.size());
  // orientation_residuals.clear();
  // temp_orientation_residuals.reserve(dst_src_rotations.size());
  // temp_orientation_residuals.clear();
  // double best_median_angle = std::numeric_limits<double>::max();
  // if (mode != OnlyTA) {
  //   std::vector<double> adjustment_0, adjustment_1, adjustment_2;
  //   adjustment_0.reserve(dst_src_rotations.size());
  //   adjustment_1.reserve(dst_src_rotations.size());
  //   adjustment_2.reserve(dst_src_rotations.size());
  //   for (int time = 0; time < 4; time++) {
  //     // Select one image as the reference and transfer all cameras
  //     // to the reference coordinate system
  //     int index = colmap::RandomUniformInteger(
  //         0, static_cast<int>(dst_src_rotations.size() - 1));
  //     Eigen::Matrix3d base_dst_rotation = dst_src_rotations[index].first;
  //     Eigen::Matrix3d base_src_rotation = dst_src_rotations[index].second;
  //     for (auto& dst_src_rotation : dst_src_rotations) {
  //       dst_src_rotation.first =
  //           dst_src_rotation.first * base_dst_rotation.transpose();
  //       dst_src_rotation.second =
  //           dst_src_rotation.second * base_src_rotation.transpose();
  //     }
  //     Eigen::Matrix3d check_rotation, truth_rotation;
  //     double angle_adjustment = std::numeric_limits<double>::max();
  //     int times = 0;
  //     while (angle_adjustment > 1e-5) {
  //       times++;
  //       if (times > 1e5) break;
  //       adjustment_0.clear();
  //       adjustment_1.clear();
  //       adjustment_2.clear();
  //       // orientation_residuals.clear();
  //       Eigen::Vector3d median_adjustment_orientation =
  //       Eigen::Vector3d::Zero(); size_t i = 0; for (auto const&
  //       dst_src_rotation : dst_src_rotations) {
  //         //^{B}_{B^{\prime}}R=^{B}_{G}R \cdot
  //         //^{G}_{A}R \cdot
  //         //^{A}_{G^{\prime}}R \cdot
  //         //^{G^{\prime}}_{B^{\prime}}R
  //         const Eigen::Matrix3d relative_adjustment_rotation =
  //             (dst_src_rotation.second.transpose() * dst_src_rotation.first)
  //                 .eval();
  //         Eigen::Vector3d adjustment_orientation;
  //         ceres::RotationMatrixToAngleAxis(
  //             ceres::ColumnMajorAdapter3x3(relative_adjustment_rotation.data()),
  //             adjustment_orientation.data());

  //         adjustment_0.emplace_back(adjustment_orientation(0));
  //         adjustment_1.emplace_back(adjustment_orientation(1));
  //         adjustment_2.emplace_back(adjustment_orientation(2));
  //         // orientation_residuals.emplace_back(error_orientation.norm());
  //         // sum_error_orientation +=
  //         // error_orientation;

  //         // std::cout << i << "\t" <<
  //         // image_name_indices[i] << "\t"
  //         //           <<
  //         //           sum_error_orientation.transpose()
  //         //           << std::endl;
  //         i++;
  //       }
  //       // sum_error_orientation /=
  //       // static_cast<double>(dst_src_rotations.size());
  //       median_adjustment_orientation(0) = colmap::Median(adjustment_0);
  //       median_adjustment_orientation(1) = colmap::Median(adjustment_1);
  //       median_adjustment_orientation(2) = colmap::Median(adjustment_2);
  //       angle_adjustment = median_adjustment_orientation.norm();
  //       Eigen::Matrix3d median_adjustment_rotation;
  //       ceres::AngleAxisToRotationMatrix(
  //           median_adjustment_orientation.data(),
  //           ceres::ColumnMajorAdapter3x3(median_adjustment_rotation.data()));
  //       for (auto& dst_src_rotation : dst_src_rotations) {
  //         dst_src_rotation.second =
  //             dst_src_rotation.second * median_adjustment_rotation;
  //       }
  //       // std::cout << "angle_adjustment: " <<
  //       // std::setprecision(6)
  //       //           <<
  //       //           glomap::RadToDeg(angle_adjustment)
  //       //           << std::endl;
  //     }

  //     temp_orientation_residuals.clear();
  //     for (auto& dst_src_rotation : dst_src_rotations) {
  //       Eigen::Matrix3d orientation_residual =
  //           dst_src_rotation.first * dst_src_rotation.second.transpose();
  //       double angle_residual = std::max(
  //           std::min((orientation_residual.trace() - 1.0) / 2.0, 1.0), -1.0);
  //       temp_orientation_residuals.emplace_back(
  //           glomap::RadToDeg(std::acos(angle_residual)));
  //     }
  //     if (best_median_angle > colmap::Median(temp_orientation_residuals)) {
  //       best_median_angle = colmap::Median(temp_orientation_residuals);
  //       orientation_residuals.clear();
  //       for (auto const& temp_orientation_residual :
  //            temp_orientation_residuals) {
  //         orientation_residuals.emplace_back(temp_orientation_residual);
  //       }
  //     }
  //   }
  //   double RMS = 0.0;
  //   for (auto const& orientation_residual : orientation_residuals) {
  //     RMS += orientation_residual * orientation_residual;
  //   }

  //   LOG(INFO) << colmap::StringPrintf(
  //       "best angle error mean: %.6f median: %.6f RMS: %.6f "
  //       "max: %.6f",
  //       colmap::Mean(orientation_residuals),
  //       colmap::Median(orientation_residuals),
  //       std::sqrt(RMS / orientation_residuals.size()),
  //       *std::max_element(orientation_residuals.begin(),
  //                         orientation_residuals.end()));
  // }
  ////////////////////////////////////////////////////////////////////////////
  // Calculate the translation errors through similarity transform
  ////////////////////////////////////////////////////////////////////////////
  std::vector<double> translation_residuals;
  if (mode != OnlyRA) {
    CHECK_EQ(src_translations.size(), dst_translations.size());
    colmap::RANSACOptions ransac_options;
    ransac_options.max_error = 2.0;  // 2.0
    ransac_options.min_inlier_ratio = 0.1;
    ransac_options.confidence = 0.999;
    ransac_options.min_num_trials = 256;
    // LOG(INFO) << "src size " << src_translations.size();
    // Eigen::Matrix3x4d transform_matrix;
    std::vector<double> best_result(5);
    const int iter = 30;  // 30
    for (int i = 0; i < iter; i++) {
      colmap::LORANSAC<colmap::SimilarityTransformEstimator<3, true>,
                       colmap::SimilarityTransformEstimator<3, true>>
          translation_ransac(ransac_options);

      const auto report =
          translation_ransac.Estimate(src_translations, dst_translations);
      const Eigen::Matrix3x4d matrix_v = report.model;
      // transform_matrix = matrix_v;
      if (!report.success) LOG(ERROR) << "RANSAC not successful";
      // const Eigen::Matrix3x4d matrix_v =
      //     colmap::SimilarityTransformEstimator<3, true>::Estimate(
      //         src_translations, dst_translations)[0];
      colmap::SimilarityTransformEstimator<3, true>::Residuals(
          src_translations, dst_translations, matrix_v, &translation_residuals);
      double RMS_translations = 0.0;
      for (auto& translation_residual : translation_residuals) {
        RMS_translations += translation_residual;
        translation_residual = std::sqrt(translation_residual);
      }
      // std::ofstream file_src_tra;
      // file_src_tra.open(
      //     ""
      //     "translation_src.txt",
      //     std::ofstream::trunc);
      // for (const auto& src_translation : src_translations) {
      //   file_src_tra << (matrix_v * src_translation.homogeneous()).transpose()
      //                << std::endl;
      // }
      // file_src_tra.close();
      // std::ofstream file_dst_tra;
      // file_dst_tra.open(
      //     ""
      //     "translation_dst.txt",
      //     std::ofstream::trunc);
      // for (const auto& dst_translation : dst_translations) {
      //   file_dst_tra << dst_translation.transpose() << std::endl;
      // }
      // file_dst_tra.close();

      const double median_residuals = colmap::Median(translation_residuals);
      ransac_options.max_error = median_residuals;

      if (i == 0) {
        best_result[0] = colmap::Mean(translation_residuals);
        best_result[1] = median_residuals;
        best_result[2] = std::sqrt(RMS_translations / src_translations.size());
        best_result[3] = *std::max_element(translation_residuals.begin(),
                                           translation_residuals.end());
        best_result[4] = report.support.num_inliers /
                         static_cast<double>(src_translations.size());
      } else if (static_cast<uint32_t>(median_residuals * 100) <
                     static_cast<uint32_t>(best_result[1] * 100) ||
                 (static_cast<uint32_t>(median_residuals * 100) ==
                      static_cast<uint32_t>(best_result[1] * 100) &&
                  static_cast<uint32_t>(colmap::Mean(translation_residuals) *
                                        100) <
                      static_cast<uint32_t>(best_result[0] * 100))) {
        best_result[0] = colmap::Mean(translation_residuals);
        best_result[1] = median_residuals;
        best_result[2] = std::sqrt(RMS_translations / src_translations.size());
        best_result[3] = *std::max_element(translation_residuals.begin(),
                                           translation_residuals.end());
        best_result[4] = report.support.num_inliers /
                         static_cast<double>(src_translations.size());

        // Calculate the median of the residuals in x-y-z axis reprectively
        // const int images_num = src_translations.size();
        // std::vector<double> residual_x(images_num), residual_y(images_num),
        //     residual_z(images_num);
        // for (int i = 0; i < images_num; i++) {
        //   Eigen::Vector4d vec4 = src_translations.at(i).homogeneous();
        //   Eigen::Vector3d residual_xyz =
        //       dst_translations.at(i) - matrix_v * vec4;
        //   residual_x.at(i) = std::abs(residual_xyz(0));
        //   residual_y.at(i) = std::abs(residual_xyz(1));
        //   residual_z.at(i) = std::abs(residual_xyz(2));
        // }
        // std::cout << "median x: " << colmap::Median(residual_x)
        //           << " y: " << colmap::Median(residual_y)
        //           << " z: " << colmap::Median(residual_z) << std::endl;
      }
    }
    LOG(INFO) << colmap::StringPrintf(
        "image num: %d, translation error mean: %.6f median: %.6f RMS: "
        "%.6f max: %.6f",
        registered_image_num,
        best_result[0],
        best_result[1],
        best_result[2],
        best_result[3]);
    // {
    //   std::ostringstream AUC_result;
    //   uint32_t recall_num = 0;
    //   for (auto residual : translation_residuals) {
    //     if (residual < 1.) recall_num++;
    //   }
    //   AUC_result << "Recall @ 1m: "
    //              << static_cast<double>(recall_num * 100) /
    //                     translation_residuals.size();
    //   std::vector<double> pos_thres{0.1, 0.5, 1.0};
    //   auto aucs = ComputeAUC(translation_residuals, pos_thres, 1e-3);

    //   const uint32_t thres_num = pos_thres.size();
    //   CHECK_EQ(aucs.size(), thres_num);

    //   for (int i = 0; i < thres_num; i++) {
    //     AUC_result << " AUC @ " << pos_thres.at(i) << "m: " << aucs.at(i)
    //                << " ";
    //   }
    //   LOG(INFO) << AUC_result.str();
    // }
    if (errors && errors->size() > 0) {
      errors->push_back(best_result[0]);
      errors->push_back(best_result[1]);
      errors->push_back(best_result[2]);
      errors->push_back(best_result[3]);
      errors->push_back(best_result[4]);
    }
  }
  ////////////////////////////////////////////////////////////////////////////
  // write the result of residual to file
  ////////////////////////////////////////////////////////////////////////////
  if (mode == Both) {
    CHECK_EQ(image_name_indices.size(), orientation_residuals.size());
    CHECK_EQ(image_name_indices.size(), translation_residuals.size());
    // std::ofstream dataFile;
    // dataFile.open("residuals.txt",
    //               std::ofstream::trunc);
    // auto name_it = image_name_indices.begin();
    // auto ori_it = orientation_residuals.begin();
    // auto tra_it = translation_residuals.begin();
    // while (name_it != image_name_indices.end()) {
    //   dataFile << *name_it << "\t" << glomap::RadToDeg(*ori_it) << "\t"
    //            << *tra_it << std::endl;
    //   ++name_it;
    //   ++ori_it;
    //   ++tra_it;
    // }
    // dataFile.close();
  }
}

void LoadGTPoses(const std::string& gt_path,
                 glomap::ViewGraph& view_graph,
                 std::unordered_map<glomap::image_t, glomap::Image>& images,
                 bool is_load_rotation,
                 bool is_load_translation,
                 bool is_filter) {
  std::cout << "Load GT poses" << std::endl;
  // DataType data_type_ =
  //     gt_path.find("KITTI") != std::string::npos ? KITTI_type : colmap_type;
  DataType data_type_ = colmap_type;

  // int registered_image_num =
  // view_graph.KeepLargestConnectedComponents(images); std::cout << "input
  // images num: " << registered_image_num << std::endl;
  std::unordered_map<std::string,
                     std::pair<Eigen::Quaterniond, Eigen::Vector3d>>
      colmap_GT_poses;
  std::unordered_map<glomap::image_t,
                     std::pair<Eigen::Quaterniond, Eigen::Vector3d>>
      KITTI_GT_poses;

  if (data_type_ == colmap_type) {
    ReadColmapGT(gt_path, colmap_GT_poses);
    std::cout << "Colmap GT size: " << colmap_GT_poses.size() << std::endl;
  } else {
    ReadKITTIGT(gt_path, KITTI_GT_poses);
    std::cout << "GT size: " << KITTI_GT_poses.size() << std::endl;
  }

  std::unordered_set<glomap::image_t> no_registered_images;
  for (auto& [image_id, image] : images) {
    if (!image.is_registered) continue;
    const std::string& image_name = image.file_name;
    auto& rotation = image.cam_from_world.rotation;
    Eigen::Vector3d& translation = image.cam_from_world.translation;

    if (data_type_ == colmap_type) {
      const auto& pose = colmap_GT_poses.find(image_name);
      if (pose == colmap_GT_poses.end()) {
        // std::cerr << "wrong GT index" << std::endl;
        no_registered_images.emplace(image_id);
        // std::cin.get();
        continue;
      }
      if (is_load_rotation) rotation = pose->second.first;
      if (is_load_translation) translation = pose->second.second;
    } else {
      uint32_t KITTI_GT_index;
      if (image_name.substr(0, 7) == "image_2") {
        KITTI_GT_index = std::stoi(image_name.substr(8, 6)) + 1;
      } else if (image_name.substr(0, 7) == "image_3") {
        KITTI_GT_index =
            std::stoi(image_name.substr(8, 6)) + KITTI_GT_poses.size() / 2 + 1;
      }
      const auto& pose = KITTI_GT_poses.find(KITTI_GT_index);
      if (pose == KITTI_GT_poses.end()) {
        std::cout << "wrong GT index" << std::endl;
        std::cin.get();
      }
      if (is_load_rotation) rotation = pose->second.first;
      if (is_load_translation) translation = -(rotation * pose->second.second);
    }
  }
  for (auto& [image_pair_id, image_pair] : view_graph.image_pairs) {
    if (!image_pair.is_valid) continue;
    if (no_registered_images.count(image_pair.image_id1) ||
        no_registered_images.count(image_pair.image_id2)) {
      image_pair.is_valid = false;
    }
  }
  // int registered_image_num =
  // view_graph.KeepLargestConnectedComponents(images); std::cout << "input
  // posed images num: " << registered_image_num << std::endl;
  if (!is_filter) return;

  // std::ofstream file1("./data/trans_CDF.txt", std::ios::trunc);
  for (auto& [image_pair_id, image_pair] : view_graph.image_pairs) {
    if (!image_pair.is_valid) continue;
    const auto& image1_pose = images.at(image_pair.image_id1).cam_from_world;
    const auto& image2_pose = images.at(image_pair.image_id2).cam_from_world;
    Eigen::Matrix3d rotation_1 = image1_pose.rotation.toRotationMatrix(),
                    rotation_2 = image2_pose.rotation.toRotationMatrix();
    Eigen::Vector3d GT_translation;
    GT_translation =
        (rotation_2 * (-rotation_1.transpose() * image1_pose.translation +
                       rotation_2.transpose() * image2_pose.translation))
            .normalized();

    if (is_load_rotation) {
      double rota_angle = glomap::CalcAngle(
          rotation_2 * rotation_1.transpose(),
          image_pair.cam2_from_cam1.rotation.toRotationMatrix());

      if (std::isnan(rota_angle)) {
        std::cout << "orientation error" << std::endl;
        std::cout << rota_angle << std::endl
                  << image_pair.cam2_from_cam1.rotation.toRotationMatrix()
                  << std::endl
                  << rotation_2 << std::endl;
        std::cin.get();
      }
      if (rota_angle > 10) {
        image_pair.is_valid = false;
      }
    }
    if (is_load_translation) {
      double trans_angle = glomap::RadToDeg(
          std::acos(GT_translation.transpose() *
                    image_pair.cam2_from_cam1.translation.normalized()));
      // file1 << theta / M_PI * 180.0 << std::endl;
      if (std::isnan(trans_angle)) {
        std::cout << "theta error" << std::endl;
        std::cout
            << GT_translation.transpose() << " "
            << image_pair.cam2_from_cam1.translation.normalized().transpose()
            << std::endl;
        std::cout << GT_translation.transpose() *
                         image_pair.cam2_from_cam1.translation.normalized()
                  << std::endl;
        std::cin.get();
      }
      if (trans_angle > 10) {
        image_pair.is_valid = false;
      }
    }
  }

  auto registered_image_num = view_graph.KeepLargestConnectedComponents(images);
  std::cout << "output images num: " << registered_image_num << std::endl;
}

void LoadColmapPoses(
    const std::string& gt_path,
    std::unordered_map<glomap::image_t, glomap::Image>& images) {
  std::cout << "Load poses" << std::endl;

  std::unordered_map<std::string,
                     std::pair<Eigen::Quaterniond, Eigen::Vector3d>>
      colmap_GT_poses;
  ReadColmapGT(gt_path, colmap_GT_poses);

  std::unordered_set<glomap::image_t> no_registered_images;
  for (auto& [image_id, image] : images) {
    if (!image.is_registered) continue;
    const std::string& image_name = image.file_name;
    auto& rotation = image.cam_from_world.rotation;
    Eigen::Vector3d& translation = image.cam_from_world.translation;

    const auto& pose = colmap_GT_poses.find(image_name);
    if (pose == colmap_GT_poses.end()) {
      no_registered_images.emplace(image_id);
      continue;
    }
    rotation = pose->second.first;
    translation = pose->second.second;
  }
}
}  // namespace HETA