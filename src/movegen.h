// Komi - movegen.h : pseudo-legal move generation
#pragma once

#include "position.h"

struct MoveList {
    Move moves[MAX_MOVES];
    int scores[MAX_MOVES];
    int size = 0;
    void add(Move m) { moves[size++] = m; }
};

enum GenType { GEN_ALL, GEN_NOISY, GEN_QUIET };

void generate_moves(const Position& pos, MoveList& list, GenType type);
// legal moves only (slow; for root / UCI)
void generate_legal(Position& pos, MoveList& list);
uint64_t perft(Position& pos, int depth);
void perft_divide(Position& pos, int depth);
Move parse_uci_move(Position& pos, const std::string& s);
