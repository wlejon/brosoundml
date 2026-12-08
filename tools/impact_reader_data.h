#pragma once
//
// Data for the impact reader trainer (tools/impact_reader_train.cpp): the
// labels it predicts, reference banks (broaudio/reference/bank.h) loaded into
// flat arrays, and the feature-space augmentation that makes a simulated
// drop's feature grid look like game audio's.
//
// Banks come clean (pressure at 1 m) or heard (the same drops through
// broaudio's listening chains, reference/chain.h: distance, room, head, EQ,
// other sounds, a limiter, rendered as audio before the features were taken).
// A heard row's level is in no known scale, so it is never given as trusted
// and the labels that need the level are masked on it.
//
// On top of either, a feature-space augmentation drawn afresh each epoch.
// The bank keeps only features, not audio, so every perturbation works on
// the grid (24 critical bands x 16 log-spaced frames, dB under the largest
// cell, floored at -80) and is renormalised the way impactFeatures() would
// renormalise the perturbed audio:
//
//   level     the absolute level moves by a few dB (a level given as
//             trustworthy is still a little off); the grid is unchanged
//   tilt      a spectral slope, dB per octave about 1 kHz
//   noise     a white noise floor: per cell, energy proportional to the
//             band's width times the frame's duration
//   onset     the detected onset moved by a fraction of a millisecond to a
//             few: the energy re-binned along each band's cumulative energy
//             in time (and the first millisecond after the moved onset
//             silenced when the move is later, as a soft attack would)

#include <broaudio/reference/bank.h>

#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace impact_reader {

namespace ref = broaudio::reference;

constexpr int kCells = ref::kFeatureCells;
constexpr int kBands = ref::kFeatureBands;
constexpr int kFrames = ref::kFeatureFrames;
constexpr int kInputs = kCells + 2;  // grid, level, level flag
constexpr float kFloorDb = -80.0f;

// The grid's band and frame edges (the same tables as broaudio's ref_bank.cpp;
// the trainer test checks the augmentation against impactFeatures()).
extern const double kBandEdgesHz[kBands + 1];
extern const double kFrameEdgesMs[kFrames + 1];

struct LabelSpec {
    int bankLabel;      // ref::Label
    bool needsLevel;    // only predictable from a trusted absolute level
    bool logit;         // a share in 0..1 (piled up at an end), modelled as its logit
};
// The labels the reader predicts: the ones sounds pin down (bank identify),
// plus impact speed and energy, which need the level.
const std::vector<LabelSpec>& readerLabels();
int labelCount();
// A label value in the units the network models (the logit, clamped to
// 1e-4 .. 1 - 1e-4, for a logit label; else unchanged).
float toModel(int label, float v);

struct Dataset {
    int n = 0;
    std::vector<float> grid;     // n x kCells
    std::vector<float> level;    // n
    std::vector<float> labels;   // n x labelCount()
    std::vector<char> valid;     // n x labelCount(): false where the bank has no value (no mode found)
    std::vector<char> heard;     // n: from a heard bank (listening chains); the level is never trusted
};

bool loadDataset(const std::string& path, Dataset& out, std::string* error);
// Comma-separated bank paths, one dataset each (a clean bank and its heard
// bank, say).
bool loadDatasets(const std::string& paths, std::vector<Dataset>& out, std::string* error);
// Rows [from, to) of `d`.
Dataset sliceDataset(const Dataset& d, int from, int to);
// The rows of each in turn.
Dataset concatDatasets(const std::vector<Dataset>& parts);
// Of each dataset, the rows from `fromShare` to `toShare` of its length,
// concatenated: the same drops of a clean bank and of its heard bank (whose
// rows follow the clean bank's drops in order).
Dataset shareOf(const std::vector<Dataset>& parts, double fromShare, double toShare);
// `count` rows spread evenly over `d` (all of it when count >= d.n).
Dataset strideRows(const Dataset& d, int count);
inline bool isHeard(const Dataset& d, int i) { return !d.heard.empty() && d.heard[static_cast<size_t>(i)]; }
// Whether row i's level may be given as trusted: an augmentation's draw, and
// never for a heard row.
inline bool levelUsable(const Dataset& d, int i, bool drawn) { return drawn && !isHeard(d, i); }

struct AugmentConfig {
    double cleanShare = 0.2;      // rows left untouched
    double tiltShare = 0.7;
    double tiltMaxDbPerOctave = 3.0;
    double noiseShare = 0.6;
    double noiseMinDb = -110.0;   // white-noise energy per (1 kHz x 10 ms) cell, dB under the largest cell
    double noiseMaxDb = -45.0;
    double onsetShare = 0.6;
    double onsetMinMs = -0.5;
    double onsetMaxMs = 2.0;
    double levelJitterDb = 2.0;   // sd of the trusted level's error
    double levelTrustedShare = 0.5;
};

// The perturbations one at a time (on a grid in place, renormalised).
void tiltGrid(float* grid, double dbPerOctave);
void noiseGrid(float* grid, double noiseDb);
void shiftOnsetGrid(float* grid, double ms);
void renormaliseGrid(float* grid);

// A random mix of the above per AugmentConfig; returns whether the level is
// trusted and sets *levelOffsetDb to the level's error.
bool augmentRow(float* grid, std::mt19937_64& rng, const AugmentConfig& cfg, double* levelOffsetDb);
// augmentRow for row i of `d` (its grid copied into `grid`): a heard row is
// left as heard (its chain already tilted, filtered, noised and moved it)
// and its level is untrusted.
bool augmentDatasetRow(const Dataset& d, int i, float* grid, std::mt19937_64& rng, const AugmentConfig& cfg,
                       double* levelOffsetDb);

// Per-cell and level standardisation (training-set mean and sd; the level's
// over the rows that are not heard).
struct InputNorm {
    std::vector<float> mean, sd;  // kInputs (the flag's entries are 0 / 1)
};
InputNorm inputNorm(const Dataset& d);
void makeInput(const InputNorm& norm, const float* grid, float level, bool levelTrusted, float* x);

struct LabelNorm {
    std::vector<float> mean, sd;  // labelCount(), in the network's units (toModel)
};
LabelNorm labelNorm(const Dataset& d);

} // namespace impact_reader
