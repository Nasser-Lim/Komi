// Komi - tt.cpp
#include "tt.h"

TranspositionTable TT;

void TranspositionTable::resize(size_t mb) {
    count = std::max<size_t>(1, mb * 1024 * 1024 / sizeof(TTCluster));
    table.assign(count, TTCluster{});
    generation = 0;
}

void TranspositionTable::clear() {
    std::memset(table.data(), 0, table.size() * sizeof(TTCluster));
    generation = 0;
}

TTEntry* TranspositionTable::probe(U64 key, bool& found) {
    TTCluster& c = table[index(key)];
    uint16_t k = uint16_t(key);
    for (int i = 0; i < 3; i++) {
        if (c.entries[i].key16 == k && c.entries[i].genBound) {
            found = true;
            return &c.entries[i];
        }
    }
    found = false;
    // replacement: lowest (depth - 8*age)
    TTEntry* rep = &c.entries[0];
    for (int i = 1; i < 3; i++) {
        TTEntry* e = &c.entries[i];
        int ageR = (generation - (rep->genBound & 0xFC)) & 0xFC;
        int ageE = (generation - (e->genBound & 0xFC)) & 0xFC;
        if (e->depth - 2 * ageE < rep->depth - 2 * ageR) rep = e;
    }
    return rep;
}

void TranspositionTable::store(TTEntry* e, U64 key, int score, int eval, int depth, Bound b, Move m, bool pv) {
    uint16_t k = uint16_t(key);
    if (m != NO_MOVE || k != e->key16) e->move = m;
    if (b == BOUND_EXACT || k != e->key16 || depth + 4 + 2 * pv > e->depth || (e->genBound & 0xFC) != generation) {
        e->key16 = k;
        e->score = int16_t(score);
        e->eval = int16_t(eval);
        e->depth = uint8_t(std::max(0, depth));
        e->genBound = uint8_t(generation | b);
    }
}

int TranspositionTable::hashfull() const {
    int n = 0;
    for (size_t i = 0; i < 1000 && i < table.size(); i++)
        for (int j = 0; j < 3; j++)
            if (table[i].entries[j].genBound && (table[i].entries[j].genBound & 0xFC) == generation) n++;
    return n / 3;
}
