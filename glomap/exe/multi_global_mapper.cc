#include "glomap/controllers/multi_global_mapper.h"
#include "colmap/sfm/observation_manager.h"
#include "glomap/controllers/option_manager.h"
#include "glomap/io/colmap_io.h"
#include "glomap/scene/evaluation.h"
#include "glomap/types.h"

#include <colmap/util/file.h>
#include <colmap/util/misc.h>
#include <colmap/util/timer.h>

namespace MGSfM {
using namespace glomap;
int RunMGSfM(int argc, char** argv) {
  std::string database_path;
  std::string output_path;

  std::string image_path = "";
  std::string rig_path = "";
  std::string merge_rig_path = "";
  std::string ra_weight_type = "HALF_NORM";
  std::string output_format = "bin";
  std::string man_gt_path = "";

  OptionManager options;
  options.AddRequiredOption("database_path", &database_path);
  options.AddRequiredOption("output_path", &output_path);
  options.AddDefaultOption("image_path", &image_path);
  options.AddDefaultOption("rig_path", &rig_path);
  options.AddDefaultOption("output_format", &output_format, "{bin, txt}");
  options.AddDefaultOption(
      "ra_weight_type", &ra_weight_type, "{GEMAN_MCCLURE, HALF_NORM}");
  options.AddMultiGlobalMapperFullOptions();

  // options for distributed mcsfm
  double min_overlap_ratio = 0.5;
  int cluster_overlap = 50;
  int num_final_ba = 1;
  int distribute_mode = 0;
  int leaf_max_num_images = 512;
  int write_cluster_result = 0;
  int cluster_mode = 0;
  int max_parallel_cluster = 8;
  options.AddDefaultOption("distribute_mode", &distribute_mode);
  options.AddDefaultOption("min_overlap_ratio", &min_overlap_ratio);
  options.AddDefaultOption("cluster_overlap", &cluster_overlap);
  options.AddDefaultOption("leaf_max_num_images", &leaf_max_num_images);
  options.AddDefaultOption("num_final_ba", &num_final_ba);
  options.AddDefaultOption("man_gt_path", &man_gt_path);
  options.AddDefaultOption("retri_min_angle", &options.multi_mapper->retri_min_angle);
  options.AddDefaultOption("merge_rig_path", &merge_rig_path);
  options.AddDefaultOption("write_cluster_result", &write_cluster_result);
  options.AddDefaultOption("cluster_mode", &cluster_mode);
  options.AddDefaultOption("max_parallel_cluster", &max_parallel_cluster);
  options.Parse(argc, argv);

  if (!colmap::ExistsFile(database_path)) {
    LOG(ERROR) << "`database_path` is not a file";
    return EXIT_FAILURE;
  }

  LOG(INFO) << "image path: " << image_path;
  options.multi_mapper->write_path = colmap::GetParentDir(database_path);

  // Check whether output_format is valid
  if (output_format != "bin" && output_format != "txt") {
    LOG(ERROR) << "Invalid output format";
    return EXIT_FAILURE;
  }

  if (ra_weight_type == "HALF_NORM") {
    options.multi_mapper->opt_mre.weight_type =
        MultiRotationEstimatorOptions::HALF_NORM;
    options.multi_mapper->opt_ra.weight_type =
        RotationEstimatorOptions::HALF_NORM;
  } else if (ra_weight_type == "GEMAN_MCCLURE") {
    options.multi_mapper->opt_mre.weight_type =
        MultiRotationEstimatorOptions::GEMAN_MCCLURE;
    options.multi_mapper->opt_ra.weight_type =
        RotationEstimatorOptions::GEMAN_MCCLURE;
  } else {
    LOG(ERROR) << "Invalid constriant type";
    return EXIT_FAILURE;
  }

  if (man_gt_path != "")
    options.multi_mapper->gt_path = man_gt_path;
  else {
    options.multi_mapper->gt_path =
        std::filesystem::path(options.multi_mapper->write_path)
            .parent_path()
            .string() +
        "/GT/images.txt";
  }

  std::ofstream start_file("./evaluations.txt", std::ios::app);
  CHECK(start_file.is_open()) << "Failed to open evaluation file.";
  auto now = std::chrono::system_clock::now();
  std::time_t now_c = std::chrono::system_clock::to_time_t(now);
  start_file << "Time: "
             << std::ctime(&now_c);
  start_file << "Dataset: " << output_path << "\n";
  start_file << "retri_min_angle: " << options.multi_mapper->retri_min_angle
             << "; "
             << "num_final_ba: " << num_final_ba << "; "
             << "min_overlap_ratio: " << min_overlap_ratio << "; "
             << "leaf_max_num_images: " << leaf_max_num_images << "; \n";
  start_file.close();
  
  if(distribute_mode == 1)
  {
    colmap::Timer run_mgsfm_timer;
    run_mgsfm_timer.Start();
    std::vector<Eigen::Vector3ub> colors_list;
    
    // colors_list.push_back(Eigen::Vector3ub(230, 25, 75));    // 红
    colors_list.push_back(Eigen::Vector3ub(60, 180, 75));    // 绿
    colors_list.push_back(Eigen::Vector3ub(0, 130, 200));    // 蓝
    colors_list.push_back(Eigen::Vector3ub(245, 130, 48));   // 橙
    colors_list.push_back(Eigen::Vector3ub(145, 30, 180));   // 紫
    colors_list.push_back(Eigen::Vector3ub(70, 240, 240));   // 青
    colors_list.push_back(Eigen::Vector3ub(240, 50, 230));   // 品红
    colors_list.push_back(Eigen::Vector3ub(210, 245, 60));   // 黄绿
    colors_list.push_back(Eigen::Vector3ub(250, 190, 190));  // 浅粉
    colors_list.push_back(Eigen::Vector3ub(0, 128, 128));    // 蓝绿

    colors_list.push_back(Eigen::Vector3ub(230, 190, 255));  // 淡紫
    colors_list.push_back(Eigen::Vector3ub(170, 110, 40));   // 棕
    colors_list.push_back(Eigen::Vector3ub(255, 250, 200));  // 浅黄
    colors_list.push_back(Eigen::Vector3ub(128, 0, 0));      // 暗红
    colors_list.push_back(Eigen::Vector3ub(170, 255, 195));  // 薄荷绿
    colors_list.push_back(Eigen::Vector3ub(0, 0, 128));      // 深蓝
    colors_list.push_back(Eigen::Vector3ub(128, 128, 0));    // 橄榄
    colors_list.push_back(Eigen::Vector3ub(255, 215, 180));  // 肤色
    colors_list.push_back(Eigen::Vector3ub(80, 80, 80));     // 深灰
    colors_list.push_back(Eigen::Vector3ub(255, 225, 25));   // 亮黄

    colors_list.push_back(Eigen::Vector3ub(0, 191, 255));    // 深天蓝
    colors_list.push_back(Eigen::Vector3ub(255, 105, 180));  // 热粉
    colors_list.push_back(Eigen::Vector3ub(124, 252, 0));    // 草绿
    colors_list.push_back(Eigen::Vector3ub(255, 69, 0));     // 橙红
    colors_list.push_back(Eigen::Vector3ub(106, 90, 205));   // 石板蓝
    colors_list.push_back(Eigen::Vector3ub(154, 205, 50));   // 黄绿色
    colors_list.push_back(Eigen::Vector3ub(199, 21, 133));   // 中紫红
    colors_list.push_back(Eigen::Vector3ub(30, 144, 255));   // 道奇蓝
    colors_list.push_back(Eigen::Vector3ub(255, 160, 122));  // 浅鲑色
    colors_list.push_back(Eigen::Vector3ub(47, 79, 79));     // 暗青灰

    // Load the database
    const colmap::Database database(database_path);
    ViewGraph view_graph;
    std::unordered_map<camera_t, Camera> cameras;
    std::unordered_map<image_t, Image> images;
    std::unordered_map<track_t, Track> tracks_full;
    const colmap::Database database_cluster(database_path);
    ConvertDatabaseToGlomap(database_cluster, view_graph, cameras, images);

    colmap::Timer run_hma_timer;
    run_hma_timer.Start();

    MultiGlobalMapperOptions local_options = *options.multi_mapper;
    MultiGlobalMapper multi_global_mapper(local_options);
    multi_global_mapper.SolveRA(database_cluster, view_graph, cameras, images,
                              tracks_full, rig_path);
     
    // Split View-graph
    std::cout << "-------------------------------------" << std::endl;
    std::cout << "Running clustering ..." << std::endl;
    std::cout << "-------------------------------------" << std::endl;
    std::vector<std::set<std::string>> clusters;
    int num_of_overlap_images = 0;
    SplitDatabaseToClusters(database_cluster, view_graph, cameras,
                            images, clusters, 
                            min_overlap_ratio, 
                            cluster_overlap,
                            leaf_max_num_images,
                            num_of_overlap_images,
                            cluster_mode); 

    std::vector<std::string> output_paths;
    output_paths.resize(clusters.size());
    colmap::CreateDirIfNotExists(output_path, true);
    // LOG(INFO) << "Found " << clusters.size() << " clusters in the database." << tracks_full.size() << " tracks in total.";
    for (int cluster_id = 0; cluster_id < static_cast<int>(clusters.size());
         cluster_id++) {
      std::string output_cluster_path =
          output_path + "/cluster_" + std::to_string(cluster_id);
      output_paths[cluster_id] = output_cluster_path;
    }
    
    std::cout << "-------------------------------------" << std::endl;
    std::cout << "Running parallel translation averaging ..." << std::endl;
    std::cout << "-------------------------------------" << std::endl;
    int max_num_clusters_for_parallel = max_parallel_cluster;
    colmap::Timer run_hier_ta_timer;
    run_hier_ta_timer.Start();
    std::vector<std::shared_ptr<colmap::Reconstruction>> reconstructions_ptr(clusters.size());
    {
      // int ref_cluster = 0;
      int num_loops = clusters.size() / max_num_clusters_for_parallel + 1; 
      for(int loop_id = 0; loop_id < num_loops; loop_id++) {
        int start_cluster_id = loop_id * max_num_clusters_for_parallel;
        int end_cluster_id = std::min(static_cast<int>(clusters.size()), (loop_id + 1) * max_num_clusters_for_parallel);
        // LOG(INFO) << "Processing clusters from " << start_cluster_id << " to " << end_cluster_id - 1;
 #pragma omp parallel for schedule(dynamic)
      for (int cluster_id = start_cluster_id; cluster_id < end_cluster_id; cluster_id++) {
        LOG(INFO) << "Processing cluster " << cluster_id + 1 << " / "<< clusters.size();
        if (clusters[cluster_id].empty()) {
          LOG(WARNING) << "Cluster " << cluster_id + 1
                       << " is empty, skipping.";
          continue;
        } else {
          std::ofstream output_file(output_path + "/cluster_" +
                                    std::to_string(cluster_id) + ".txt");
          if (output_file.is_open()) {
            output_file << "Cluster " << cluster_id + 1
                        << " contains "
                        << clusters[cluster_id].size()
                        << " images.\n";
            for (const auto& image_name : clusters[cluster_id]) {
              output_file << image_name << "\n";
            }
            output_file.close();
          }
        }

        ViewGraph local_view_graph;
        for (const auto& [pair_id, image_pair] : view_graph.image_pairs) {
          if (image_pair.is_valid == false) continue;
          if (clusters[cluster_id].count(
                  images[image_pair.image_id1].file_name) == 0 ||
              clusters[cluster_id].count(
                  images[image_pair.image_id2].file_name) == 0) {
            continue;
          }
          else{
            local_view_graph.image_pairs.insert(std::make_pair(pair_id, image_pair));
          }
        }

        std::unordered_map<image_t, Image> local_images;
        for(auto& image_name : clusters[cluster_id]) {
          bool found = false;
          for(const auto& [image_id, image] : images) {
            if(image.file_name == image_name) {
              found = true;
              Image local_image = image;
              local_image.is_registered = true;
              local_images.insert(std::make_pair(image_id, local_image));
              break;
            }
          }
          if(!found) {
            LOG(WARNING) << "Image " << image_name << " not found in database.";
          }
        }

        std::unordered_map<camera_t, Camera> local_cameras = cameras;
        std::unordered_map<track_t, Track> local_tracks;
        MGSfM::MultiGlobalMapperOptions local_options = *options.multi_mapper;
        local_options.skip_preprocessing = true;
        local_options.skip_finding_new_pairs = false;
        local_options.skip_view_graph_calibration = true;
        local_options.skip_relative_pose_estimation = true;
        local_options.skip_translation_refinement = true;
        local_options.skip_rotation_averaging = true;
        local_options.skip_read_rotation_results = false;
        local_options.read_rotation_result_path = "two_stage_ra_result.txt";

        MultiGlobalMapper multi_global_mapper(local_options);
        // LOG(INFO) << "Cluster " << cluster_id + 1
        //           << ", # of edges: " << local_view_graph.image_pairs.size()
        //           << ", # of images: " << local_images.size();
        multi_global_mapper.Solve(database_cluster, local_view_graph, local_cameras, local_images,
                                  local_tracks, rig_path, clusters, cluster_id, output_path); 
#pragma omp critical
        {
          if(cluster_id < 16){
            for(auto& track : local_tracks){
              track.second.color = colors_list[cluster_id];
            }
          }

          if (write_cluster_result) {
            std::string output_cluster_path = output_paths[cluster_id];
            colmap::CreateDirIfNotExists(output_cluster_path, true);
            WriteMGSfMReconstruction(output_cluster_path, local_cameras,
                                     local_images, local_tracks, output_format,
                                     image_path);
          }

          // LOG(INFO) << "Cluster " << cluster_id + 1
          //           << " # of images: " << local_images.size()
          //           << " # of tracks: " << local_tracks.size();
          colmap::Reconstruction* reconstruction_ptr =
              new colmap::Reconstruction();
          reconstructions_ptr[cluster_id] =
              std::make_shared<colmap::Reconstruction>();
          ConvertGlomapToColmap(local_cameras, local_images, local_tracks,
                                *reconstructions_ptr[cluster_id], -1, true);
          // LOG(INFO) << "Cluster " << cluster_id + 1 << " # of images: "
          //           << reconstructions_ptr[cluster_id]->NumRegImages()
          //           << " # of points: "
          //           << reconstructions_ptr[cluster_id]->NumPoints3D();
          local_cameras.clear();
          local_images.clear();
          local_tracks.clear();
          local_view_graph.image_pairs.clear();
        }
      }
    }
  }

    // merge
    bool merge_all = false;
    int merge_id = 1;
    // colmap::Reconstruction reconstruction_merge;
    colmap::Reconstruction* reconstruction_merge = nullptr;
    std::string rig_path_merge;
    double merge_time = 0.0;
    if (output_paths.size() == 2) {
      colmap::Reconstruction* reconstruction1 = reconstructions_ptr[0].get();
      colmap::Reconstruction* reconstruction2 = reconstructions_ptr[1].get();
      LOG(INFO) << "Merging reconstructions";
      LOG(INFO) << "Reconstruction 1";
      LOG(INFO) << colmap::StringPrintf("Images: %d",
                                        reconstruction1->NumRegImages());
      LOG(INFO) << colmap::StringPrintf("Points: %d",
                                        reconstruction1->NumPoints3D());
      LOG(INFO) << "Reconstruction 2";
      LOG(INFO) << colmap::StringPrintf("Images: %d",
                                        reconstruction2->NumRegImages());
      LOG(INFO) << colmap::StringPrintf("Points: %d",
                                        reconstruction2->NumPoints3D());
      
      bool merge_suc = false;
      if (options.multi_mapper->skip_rotation_averaging &&
      options.multi_mapper->opt_ba.optimize_rotations == false) {
        merge_suc =
            MergeColmapReconstructions(*reconstruction1, *reconstruction2);
      } else {
        merge_suc = MergeAndFilterReconstructions(10.0, *reconstruction1,
                                                  *reconstruction2);
      }
      if (merge_suc) {
        merge_time = run_hier_ta_timer.ElapsedSeconds();
        LOG(INFO) << "HMCSfM-merge finished in "
                  << run_mgsfm_timer.ElapsedSeconds() << " seconds";
        LOG(INFO) << "Hierachical TA merge finished in "
                << run_hier_ta_timer.ElapsedSeconds() << " seconds";
        std::string output_merge_path = output_path + "/merge";
        colmap::CreateDirIfNotExists(output_merge_path, true);
        reconstruction2->Write(output_merge_path);
        merge_all = true;
        // reconstruction_merge = *reconstruction2;
         reconstruction_merge = reconstruction2;;
        merge_id = 1;
        rig_path_merge =
            output_path + "/rigs-" + std::to_string(merge_id) + ".txt";
      } else {
        LOG(INFO) << "=> Merge failed";
      }
    } else {
      // LOG(INFO) << "More than two clusters found, merging is in sequence.";
      std::vector<std::shared_ptr<colmap::Reconstruction>> reconstructions_ori;
      std::vector<std::string> rig_paths_ori;
      std::vector<std::pair<int, int>> reconstruction_weights;
      for (size_t output_dir = 0; output_dir < output_paths.size();
           ++output_dir) {
        std::string temp_path = output_paths[output_dir];
        std::string rig_path =
            output_path + "/rigs-" + std::to_string(output_dir) + ".txt";
        rig_paths_ori.push_back(rig_path);
        // if (reconstructions_ptr[output_dir] == nullptr) {
        //   std::string reconstruction_path = temp_path + "/0/";
        //   auto reconstruction = std::make_shared<colmap::Reconstruction>();
        //   reconstruction->Read(reconstruction_path);
        //   reconstructions_ptr[output_dir] = reconstruction;
        // }

        if (reconstructions_ptr[output_dir] == nullptr) {
          LOG(WARNING) << "No reconstruction found for cluster " << output_dir
                       << ", skipping.";
          continue;
        }
        LOG(INFO) << "Output path: " << temp_path << " # of images: "
                  << reconstructions_ptr[output_dir]->NumRegImages()
                  << " # of points: "
                  << reconstructions_ptr[output_dir]->NumPoints3D();

        reconstructions_ori.push_back(reconstructions_ptr[output_dir]);
        reconstruction_weights.emplace_back(
            output_dir, reconstructions_ptr[output_dir]->NumImages());
      }

      std::sort(
          reconstruction_weights.begin(), reconstruction_weights.end(),
          [](const auto& a, const auto& b) { return a.second > b.second; });

      std::vector<std::string> rig_paths;
      std::vector<std::shared_ptr<colmap::Reconstruction>> reconstructions;
      for (auto& rw : reconstruction_weights) {
        reconstructions.push_back(reconstructions_ori[rw.first]);
        rig_paths.push_back(rig_paths_ori[rw.first]);
      }

      // Try to merge all child cluster reconstruction.
      while (reconstructions.size() > 1) {
        bool merge_success = false;
        std::unordered_map<image_t, int> image_to_reconstruction;
        for (size_t i = 0; i < reconstructions.size(); ++i) {
          const int num_reg_images_i = reconstructions[i]->NumRegImages();
          for (size_t j = 0; j < i; ++j) {
            const int num_reg_images_j = reconstructions[j]->NumRegImages();

            bool merge_suc = false;
            if (options.multi_mapper->skip_rotation_averaging &&
                options.multi_mapper->opt_ba.optimize_rotations == false) {
              merge_suc = MergeColmapReconstructions(*reconstructions[j],
                                                     *reconstructions[i]);
            } else {
              merge_suc = MergeAndFilterReconstructions(
                  10.0, *reconstructions[j], *reconstructions[i]);
            }

            if (merge_suc) {
              LOG(INFO) << colmap::StringPrintf(
                  "=> Merging clusters with %d and %d images into %d images",
                  num_reg_images_i, num_reg_images_j,
                  reconstructions[i]->NumRegImages());
              
              
              reconstructions.erase(reconstructions.begin() + j);
              merge_success = true;
              rig_paths.erase(rig_paths.begin() + j);
              break;
            }
          }

          if (merge_success) {
            break;
          }
        }

        if (!merge_success) {
          break;
        }
      }

      std::string output_merge_path = output_path + "/merge";
      colmap::CreateDirIfNotExists(output_merge_path, true);
      if (reconstructions.size() == 1) {
        for (auto& reconstruction : reconstructions) {
          LOG(INFO) << "Final merged reconstruction, with "
                    << colmap::StringPrintf("Images: %d ",
                                            reconstruction->NumRegImages())
                    << colmap::StringPrintf("Points: %d",
                                            reconstruction->NumPoints3D());
          reconstruction->Write(output_merge_path);
          // reconstruction_merge = *reconstruction;
          reconstruction_merge = reconstruction.get();
          merge_all = true;
          rig_path_merge = rig_paths[0];
          LOG(INFO) << "reference rig is: " << rig_path_merge;
        }
      }
      merge_time = run_hier_ta_timer.ElapsedSeconds();
      LOG(INFO) << "HMCSfM-merge finished in "
                << run_mgsfm_timer.ElapsedSeconds() << " seconds";
      LOG(INFO) << "Hierachical TA merge finished in "
                << run_hier_ta_timer.ElapsedSeconds() << " seconds";
    }

    if (merge_all) {
      std::ofstream evaluation_start_file("./evaluations.txt", std::ios::app);
      CHECK(evaluation_start_file.is_open()) << "Failed to open evaluation file.";
      evaluation_start_file << "Before BA, Time-cost: " << run_mgsfm_timer.ElapsedSeconds() << "\n";
      evaluation_start_file.close();

      std::unordered_map<track_t, Track> tracks_merge;
      std::unordered_map<camera_t, Camera> cameras_merge;
      std::unordered_map<image_t, Image> images_merge;
      ConvertColmapToGlomap(*reconstruction_merge, cameras_merge, images_merge,
                            tracks_merge);
      
      OptionManager options_merge = options;
      options_merge.multi_mapper->skip_preprocessing = true;
      options_merge.multi_mapper->skip_view_graph_calibration = true;
      options_merge.multi_mapper->skip_relative_pose_estimation = true;
      options_merge.multi_mapper->skip_rotation_averaging = true;
      options_merge.multi_mapper->skip_single_stage_rotation_averaging = true;
      options_merge.multi_mapper->skip_track_establishment = true;
      options_merge.multi_mapper->skip_position_averaging = true;
      options_merge.multi_mapper->skip_bundle_adjustment = false;
      options_merge.multi_mapper->skip_retriangulation = true;
      options_merge.multi_mapper->skip_read_rotation_results = true;
      options_merge.multi_mapper->skip_rotation_refinement = true;
      options_merge.multi_mapper->skip_finding_new_pairs = true;
      options_merge.multi_mapper->skip_track_selection = true;
      options_merge.multi_mapper->opt_ba.optimize_rotations = true;
      options_merge.multi_mapper->num_iteration_bundle_adjustment = num_final_ba;
      if(num_of_overlap_images == 0 && cameras_merge.size() <= 2){
        options_merge.multi_mapper->opt_ba.optimize_rotations = false;
      }

      const std::string gt_path = options_merge.multi_mapper->gt_path;

      // std::string reconstruction_path = output_path + "/merge";
      // HETA::EvaluateModel(gt_path, reconstruction_path);

      // tracks_full contains all tracks from the original view graph, which can be used for evaluation and visualization.
      MultiGlobalMapper multi_global_mapper(*options_merge.multi_mapper); //view_graph_merge
      multi_global_mapper.Solve(database_cluster, view_graph,
                                cameras_merge, images_merge, tracks_merge,
                                rig_path_merge, {}, -1, output_path);
      run_mgsfm_timer.Pause();
      run_hma_timer.Pause();
      LOG(INFO) << "HMCSfM finished in " << run_mgsfm_timer.ElapsedSeconds()
                << " seconds";
      LOG(INFO) << "Hybrid Motion Averaging: " << merge_time << " " << run_hma_timer.ElapsedSeconds()
                << " seconds";
      LOG(INFO) << "######################################## Final Output "
                   "###########################################";

      std::ofstream evaluation_end_file("./evaluations.txt", std::ios::app);
      CHECK(evaluation_end_file.is_open()) << "Failed to open evaluation file.";
      evaluation_end_file << "After-BA, Time-cost: " << run_mgsfm_timer.ElapsedSeconds() << "\n";
      evaluation_end_file << "Hybrid Motion Averaging Spends " << merge_time << " " << run_hma_timer.ElapsedSeconds() << " seconds\n";
      evaluation_end_file << "################################################################################################################\n";
      evaluation_end_file.close();

      std::string output_cluster_path = output_path + "/cluster_merge";
      colmap::CreateDirIfNotExists(output_cluster_path, true);
      WriteMGSfMReconstruction(output_cluster_path, cameras_merge,
                                images_merge, tracks_merge, output_format,
                                image_path);

    }
  }
  else
  {
    LOG(INFO) << "The other HMCSfM mode is still under development.";
  }

  return EXIT_SUCCESS;
}

// -------------------------------------
// Mappers starting from COLMAP reconstruction
// -------------------------------------
int RunMGSfMResume(int argc, char** argv) {
  std::string input_path;
  std::string output_path;
  std::string image_path = "";
  std::string rig_path = "";
  std::string root_path = "";
  std::string output_format = "bin";

  OptionManager options;
  options.AddRequiredOption("input_path", &input_path);
  options.AddRequiredOption("output_path", &output_path);
  options.AddRequiredOption("rig_path", &rig_path);
  options.AddDefaultOption("root_path", &root_path);
  options.AddDefaultOption("image_path", &image_path);
  options.AddDefaultOption("output_format", &output_format, "{bin, txt}");
  options.AddMultiGlobalMapperResumeFullOptions();

  options.Parse(argc, argv);

  if (!colmap::ExistsDir(input_path)) {
    LOG(ERROR) << "`input_path` is not a directory";
    return EXIT_FAILURE;
  }

  LOG(INFO) << "image path: " << image_path;
  options.multi_mapper->write_path = colmap::GetParentDir(image_path);
  // Check whether output_format is valid
  if (output_format != "bin" && output_format != "txt") {
    LOG(ERROR) << "Invalid output format";
    return EXIT_FAILURE;
  }

  // Load the reconstruction
  ViewGraph view_graph;       // dummy variable
  colmap::Database database;  // dummy variable

  std::unordered_map<camera_t, Camera> cameras;
  std::unordered_map<image_t, Image> images;
  std::unordered_map<track_t, Track> tracks;
  colmap::Reconstruction reconstruction;
  reconstruction.Read(input_path);
  ConvertColmapToGlomap(reconstruction, cameras, images, tracks);

  MultiGlobalMapper multi_global_mapper(*options.multi_mapper);

  // Main solver
  colmap::Timer run_timer;
  run_timer.Start();
  multi_global_mapper.Solve(
      database, view_graph, cameras, images, tracks, rig_path);
  run_timer.Pause();

  LOG(INFO) << "Reconstruction done in " << run_timer.ElapsedSeconds()
            << " seconds";

  WriteMGSfMReconstruction(
      output_path, cameras, images, tracks, output_format, image_path);
  LOG(INFO) << "Export to HMCSfM reconstruction done";

  return EXIT_SUCCESS;
}

int Evaluation(int argc, char** argv) {
  std::string input_path;
  std::string image_path = "";
  std::string GT_path = "";

  OptionManager options;
  options.AddRequiredOption("input_path", &input_path);
  options.AddRequiredOption("GT_path", &GT_path);
  options.Parse(argc, argv);

  if (!colmap::ExistsDir(input_path)) {
    LOG(ERROR) << "`input_path` is not a directory";
    return EXIT_FAILURE;
  }

  // Load the reconstruction
  std::unordered_map<camera_t, Camera> cameras;
  std::unordered_map<image_t, Image> images;
  std::unordered_map<track_t, Track> tracks;
  colmap::Reconstruction reconstruction;
  reconstruction.Read(input_path);
  ConvertColmapToGlomap(reconstruction, cameras, images, tracks);
  LOG(INFO) << "Load images num: " << images.size();

  ViewGraph view_graph;  // dummy variable
  HETA::CalculateResiduals(GT_path, view_graph, images, HETA::Both);

  return EXIT_SUCCESS;
}
}  // namespace MGSfM
