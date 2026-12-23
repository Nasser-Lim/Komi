// Komi - tt.h : transposition table (shared between threads, lock-free with key check)
#pragma once

#include <algorithm>
#include <cstring>
#include <vector>

#include "types.h"

enum Bound : uint8_t { BOUND_NONE = 0, BOUND_UPPER = 1, BOUND_LOWER = 2, BOUND_EXACT = 3 };

struct TTEntry {
    uint16_t key16;
    Move move;
    int16_t score;
    int16_t eval;
    uint8_t depth;
    uint8_t genBound; // generation (6 bits) | bound (2 bits)
    Bound bound() const { return Bound(genBound & 3); }
};

struct TTCluster {
    TTEntry entries[3];
    uint16_t pad;
};
static_assert(sizeof(TTCluster) == 32, "cluster must be 32 bytes");

class TranspositionTable {
public:
    void resize(size_t mb);
    void clear();
    void new_search() { generation = (generation + 4) & 0xFC; if (!generation) generation = 4; }
    TTEntry* probe(U64 key, bool& found);
    void store(TTEntry* e, U64 key, int score, int eval, int depth, Bound b, Move m, bool pv);
    void prefetch(U64 key) const {
#if defined(__GNUC__)
        __builtin_prefetch(&table[index(key)]);
#endif
    }
    int hashfull() const;

private:
    size_t index(U64 key) const {
#if defined(_MSC_VER)
        return size_t(__umulh(key, (U64)count));
#else
        return size_t(((unsigned __int128)key * (unsigned __int128)count) >> 64);
#endif
    }
    std::vector<TTCluster> table;
    size_t count = 0;
    uint8_t generation = 0;
};

extern TranspositionTable TT;

inline int score_to_tt(int s, int ply) {
    if (s >= MATE_IN_MAX) return s + ply;
    if (s <= -MATE_IN_MAX) return s - ply;
    return s;
}
inline int score_from_tt(int s, int ply, int rule50) {
    if (s == NO_SCORE) return s;
    if (s >= MATE_IN_MAX) {
        if (MATE - s > 99 - rule50) return MATE_IN_MAX - 1; // mate might be invalidated by 50-move rule
        return s - ply;
    }
    if (s <= -MATE_IN_MAX) {
        if (MATE + s > 99 - rule50) return -MATE_IN_MAX + 1;
        return s + ply;
    }
    return s;
}
