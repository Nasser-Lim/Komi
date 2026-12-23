// Komi - nnue.h : efficiently updatable neural network evaluation
// Architecture: (768 x king buckets -> HIDDEN) x 2 perspectives -> 1 per output bucket, SCReLU, int16 quantisation.
// File, old format: w1[768][H], b1[H], w2[2H], b2 (int16). New format: "KCN2", int16 H, king buckets K, output buckets
// O, mirror flag, int8 bucket[64] by the king's square as its owner sees it, w1[K][768][H], b1[H], w2[O][2H], b2[O].
// With the mirror flag a view is flipped left to right while its king is on files e-h.
#pragma once

#include <string>
#include <vector>

#include "position.h"

namespace NNUE {

constexpr int INPUTS = 768;
constexpr int HIDDEN = NNUE_HIDDEN;
constexpr int QA = 255;
constexpr int QB = 64;
constexpr int SCALE = 400;

struct Network {
    std::vector<int16_t> w1;            // [king bucket][input][HIDDEN]
    alignas(64) int16_t b1[HIDDEN];
    std::vector<int16_t> w2;            // [output bucket][2 * HIDDEN]
    std::vector<int16_t> b2;
    int kingBuckets = 1, outBuckets = 1;
    int view[2][64];                    // [persp][king square] -> bucket * 2 + flipped
};

// feature index of piece pc on square sq, seen from perspective `persp`
inline int feature(int persp, int pc, int sq) {
    int c = color_of(pc), pt = type_of(pc);
    int rel = (c == persp) ? 0 : 6;
    int s = persp == WHITE ? sq : (sq ^ 56);
    return (rel + pt) * 64 + s;
}

bool enabled();
void set_enabled(bool on);
int evaluate(const Position& pos);
bool load(const std::string& path);
bool load_embedded();

} // namespace NNUE
