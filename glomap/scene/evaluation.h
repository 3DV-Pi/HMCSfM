#pragma once
#include "glomap/scene/types_sfm.h"

#include <fstream>
#include <iomanip>
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>

#include <Eigen/Core>

namespace HETA {
template <typename T>
class Histogram {
 public:
  // Construct a histogram that can count
  // within a range of values.
  // All bins of the histogram are set to zero.
  Histogram(const T& Start = T(0),
            const T& End = T(1),
            const size_t& nBins = 10)
      : Start(Start),
        End(End),
        nBins_by_interval(nBins / (End - Start)),
        nBins(nBins),
        overflow(0),
        underflow(0) {
    freq.resize(nBins, 0);
  }

  // Construct a histogram from a sequence of data
  template <typename DataInputIterator>
  void Add(DataInputIterator begin, DataInputIterator end) {
    for (DataInputIterator iter = begin; iter != end; ++iter)
      Add(static_cast<T>(*iter));
  }

  void Clear() {
    // clear histogram
    freq.clear();
    freq.resize(nBins, 0);
    // clear under/over flow
    overflow = 0;
    underflow = 0;
  }

  // Increase the count for the bin that holds a
  // value that is in range for this histogram or
  // the under-/overflow count if it is not in range.
  void Add(const T& x) {
    if (x < Start)
      ++underflow;
    else {
      const size_t i(static_cast<size_t>((x - Start) * nBins_by_interval));
      if (i < nBins)
        ++freq[i];
      else
        ++overflow;
    }
  }
  // Get the sum of all counts in the histogram.
  size_t GetTotalCount() const {
    return std::accumulate(freq.begin(), freq.end(), 0.0);
  }
  // Get the overflow count.
  size_t GetOverflow() const { return overflow; }
  // Get the underflow count.
  size_t GetUnderflow() const { return underflow; }
  // Get frequencies
  const std::vector<size_t>& GetHist() const { return freq; }
  // Get XbinsValue
  std::vector<T> GetXbinsValue() const {
    std::vector<T> vec_XbinValue(nBins, T(0));
    double val = (End - Start) / static_cast<double>(nBins - 1);
    for (size_t i = 0; i < nBins; ++i)
      vec_XbinValue[i] = (val * static_cast<double>(i) + Start);
    return vec_XbinValue;
  }
  // Get start
  double GetStart() const { return Start; }
  // Get End
  double GetEnd() const { return End; }

  // Text display of the histogram
  std::string ToString(const std::string& sTitle = "") const {
    std::ostringstream os;
    if (!sTitle.empty()) os << "\n" << sTitle << "\n";
    os << "box\t|\tfreq\n";
    const size_t n = freq.size();
    for (size_t i = 0; i < n; ++i) {
      os << std::setprecision(3)
         << static_cast<float>(End - Start) / n * static_cast<float>(i)
         << "\t|\t" << freq[i] << "\n";
    }
    if (!freq.empty()) os << std::setprecision(3) << End << "\n";
    return os.str();
  }

 private:
  double Start, End, nBins_by_interval;
  size_t nBins;                // number of bins
  std::vector<size_t> freq;    // histogram
  size_t overflow, underflow;  // count under/over flow
};

enum DataType { colmap_type = 0, KITTI_type, SLAM_type, lamar_type, pose_type };
enum CalculateMode { OnlyRA = 0, OnlyTA, Both };

void EvaluateViewGraph(
    const std::string& gt_path,
    glomap::ViewGraph& view_graph,
    std::unordered_map<glomap::image_t, glomap::Image>& images,
    const std::string write_path = "");

void EvaluateRelRotForMultiCamera(
    const std::string& gt_path,
    glomap::ViewGraph& view_graph,
    std::unordered_map<glomap::image_t, glomap::Image>& images,
    const std::unordered_map<glomap::camera_t, glomap::Rigid3d>& rel_from_refs,
    const std::unordered_map<glomap::image_t, glomap::image_t>& image_ref_id,
    const std::string write_path = "");

void EvaluateSelectedPairs(
    const std::string& gt_path,
    glomap::ViewGraph& view_graph,
    std::unordered_map<glomap::image_t, glomap::Image>& images,
    const std::unordered_set<glomap::image_pair_t>& selected_pairs);
    
void EvaluateModel(const std::string& gt_path,
                        const std::string& reconstuction_path);
void CalculateResiduals(
    const std::string& gt_path,
    glomap::ViewGraph& view_graph,
    std::unordered_map<glomap::image_t, glomap::Image>& images,
    CalculateMode mode,
  std::vector<double>* errors= nullptr);

void LoadGTPoses(const std::string& gt_path,
                 glomap::ViewGraph& view_graph,
                 std::unordered_map<glomap::image_t, glomap::Image>& images,
                 bool is_load_rotation,
                 bool is_load_translation,
                 bool is_filter);

void CalculateAUC(const std::string& gt_path,
                  glomap::ViewGraph& view_graph,
                  std::unordered_map<glomap::image_t, glomap::Image>& images,
                  std::vector<double> angle_thres);

void LoadColmapPoses(
    const std::string& gt_path,
    std::unordered_map<glomap::image_t, glomap::Image>& images);
}  // namespace HETA