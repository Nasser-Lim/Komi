// Komi - eval.h : hand-crafted evaluation (tunable, traceable)
#pragma once

#include "position.h"

// Parameter layout. Every evaluation term is (weight[idx] * count), so the evaluation is linear
// in its weights and can be tuned with logistic regression (see tools/tuner.cpp).
namespace EvalIdx {
enum : int {
    MATERIAL = 0,                    // 6
    PST = MATERIAL + 6,              // 6*64
    MOB_N = PST + 6 * 64,            // 9
    MOB_B = MOB_N + 9,               // 14
    MOB_R = MOB_B + 14,              // 15
    MOB_Q = MOB_R + 15,              // 28
    PASSED = MOB_Q + 28,             // 8  by relative rank
    PASSED_FREE = PASSED + 8,        // 8  stop square empty
    PASSED_SAFE = PASSED_FREE + 8,   // 8  path not attacked
    PASSED_OUR_KDIST = PASSED_SAFE + 8,   // 8 by rank, coef = distance
    PASSED_THEIR_KDIST = PASSED_OUR_KDIST + 8, // 8
    DOUBLED = PASSED_THEIR_KDIST + 8,
    ISOLATED,
    BACKWARD,
    SUPPORTED,                       // pawn defended by pawn, by rank
    PHALANX = SUPPORTED + 8,         // 8 by rank
    BISHOP_PAIR = PHALANX + 8,
    ROOK_OPEN,
    ROOK_SEMI,
    KNIGHT_OUTPOST,
    BISHOP_OUTPOST,
    SHIELD1,                         // pawn shield, 1 rank ahead
    SHIELD2,                         // 2 ranks ahead
    KING_OPEN_FILE,
    KATT_N, KATT_B, KATT_R, KATT_Q,  // attacked squares in enemy king zone, per piece type
    CHECK_N, CHECK_B, CHECK_R, CHECK_Q, // safe checks available
    KING_ATTACKERS,                  // coef = attackers^2 (bounded)
    THREAT_PAWN,                     // pawn attacks enemy piece
    THREAT_MINOR,                    // 6 by victim type
    THREAT_ROOK = THREAT_MINOR + 6,  // 6
    HANGING = THREAT_ROOK + 6,
    TEMPO,
    COUNT
};
}

extern S EvalParams[EvalIdx::COUNT];

// Optional trace for the tuner: per term, white count minus black count.
struct EvalTrace {
    int coef[EvalIdx::COUNT][2];
    int phase;
    int scale; // endgame scale factor /64 (white perspective)
};

int evaluate(const Position& pos);                 // from side to move's point of view
int evaluate_hce(const Position& pos, EvalTrace* trace = nullptr); // white POV if trace, else stm
void init_eval();
void print_params_header(const double* mg, const double* eg); // used by tuner
