#pragma once
//
// Calibration and evaluation for the impact reader trainer
// (tools/impact_reader_train.cpp), all through broaudio's shipped reader
// (broaudio/reference/reader.h) so the numbers are the exported model's:
//
//   calibrateIntervals  per label, the sd multiplier that makes the 80%
//                       interval hold 80% of a held-out set's truths
//   fitEmbedding        the last hidden layer's mean and inverse covariance
//                       over (augmented) training rows, for the misfit
//   fitInputComponents  the leading principal components of (augmented)
//                       training inputs' grid part, for the input misfit
//   fitMisfitTable      held-out rows' embedding distances, input residuals
//                       and the larger of their two percentiles, each sorted
//   predictReader       the reader's estimates for every row of a dataset
//   predictNearest      the nearest-neighbour baseline: broaudio's bank
//                       query (k nearest by mean squared grid difference,
//                       plus the level difference squared times a weight;
//                       median and 10th / 90th percentiles of their labels)

#include "impact_reader_data.h"

#include <broaudio/reference/reader.h>

#include <vector>

namespace impact_reader {

// A dataset perturbed row by row (augmentRow with `seed`); trusted[i] says
// whether row i's level counts as trustworthy.
Dataset augmentDataset(const Dataset& d, const AugmentConfig& cfg, uint64_t seed, std::vector<char>& trusted,
                       int threads);

struct Estimates {
    int n = 0;
    std::vector<float> mean, low, high, sd;  // n x labelCount(), label units
    std::vector<float> misfit;               // n, percentile (reader only)
};

Estimates predictReader(const broaudio::reference::ImpactReader& r, const Dataset& d, const std::vector<char>& trusted,
                        int threads);
Estimates predictNearest(const Dataset& bank, const Dataset& queries, int k, double levelWeight, int threads);

void calibrateIntervals(broaudio::reference::ImpactReader& r, const Dataset& d, const std::vector<char>& trusted,
                        int threads);
// `shrink`: the covariance is shrunk that far toward a scaled identity before
// it is inverted, so directions the training rows hardly vary along do not
// dominate the distance.
void fitEmbedding(broaudio::reference::ImpactReader& r, const Dataset& d, const std::vector<char>& trusted, int threads,
                  double shrink = 0.01);
void fitInputComponents(broaudio::reference::ImpactReader& r, const Dataset& d, const std::vector<char>& trusted,
                        int components, int threads);
void fitMisfitTable(broaudio::reference::ImpactReader& r, const Dataset& d, const std::vector<char>& trusted,
                    int threads, int entries = 1000);

struct LabelScore {
    double rmse = 0;
    double coverage = 0;  // share of truths inside [low, high]
    int count = 0;
};
// Per label, over rows where the label is valid (and, for a level label, the
// row's level is trusted when `levelRows` is given).
std::vector<LabelScore> score(const Estimates& e, const Dataset& truth, const std::vector<char>* levelRows = nullptr);

} // namespace impact_reader
