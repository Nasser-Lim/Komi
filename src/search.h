// Komi - search.h
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <thread>
#include <vector>

#include "movegen.h"
#include "position.h"

struct SearchLimits {
    int64_t wtime = -1, btime = -1, winc = 0, binc = 0, movetime = -1;
    int movestogo = 0;
    int depth = 0;
    uint64_t nodes = 0;
    uint64_t softNodes = 0; // datagen: stop after iteration when exceeded
    bool infinite = false;
    bool clock = false; // wtime or btime was given
};

struct StackEntry {
    int staticEval;
    Move move;
    int movedPiece;
    Move excluded;
    Move killers[2];
    int16_t* contHist;   // continuation history slice for (movedPiece, to) of this ply's move
    bool inCheck;
    int doubleExt;
    int cutoffCnt;
    U64 threats;         // squares the opponent attacks in this ply's position
};

using PieceToHistory = int16_t[12][64];

struct SearchThread {
    int id = 0;
    Position pos;
    uint64_t nodes = 0;
    int selDepth = 0;
    int completedDepth = 0;
    Move bestMove = NO_MOVE;
    int bestScore = 0;
    int rootDepth = 0;

#ifdef X_THREAT
    int16_t history[2][2][2][64][64];  // [stm][from attacked][to attacked][from][to]
#else
    int16_t history[2][64][64];
#endif
    int16_t captureHist[12][64][6];
#ifdef X_PAWNHIST
    int16_t pawnHist[1024][12][64];  // quiet moves by pawn structure
#endif
    int16_t contHist[12][64][12][64];
    Move counterMoves[12][64];
    int corrHist[2][16384];   // static-eval correction keyed by pawn structure
    int npCorrHist[2][2][16384]; // [stm][colour] keyed by that colour's non-pawn pieces
#ifdef X_CORR
    int contCorr[2][768 * 768];  // [stm][last two moves (piece, to)]
#endif
    Move pv[MAX_PLY + 1][MAX_PLY + 1];
    int pvLen[MAX_PLY + 1];
    StackEntry stack[MAX_PLY + 10];
    uint64_t rootMoveNodes[64 * 64];

    void clear_history();
};

struct SearchResult {
    Move best = NO_MOVE;
    int score = 0;
    uint64_t nodes = 0;
};

namespace Search {
void init();
void set_threads(int n);
void clear();
// Runs the search synchronously on the calling thread (helpers are spawned internally).
SearchResult think(Position& pos, const SearchLimits& limits, bool printInfo, bool resetStop = true);
void reset_stop(); // the UCI thread calls this before it starts a search, so that a stop sent right after go is not lost
void stop();
extern std::atomic<bool> stopFlag;
extern int moveOverhead;
}
