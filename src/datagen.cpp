// Komi - datagen.cpp : self-play training data generator for NNUE.
// Usage: komi datagen <out file> <games> [soft nodes=5000] [seed]
// Output lines: "<fen> | <score cp, white POV> | <result 1.0/0.5/0.0, white POV>"
// All data comes from Komi's own games (no external engine is used).
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "movegen.h"
#include "search.h"
#include "tt.h"

namespace {
struct Rng {
    uint64_t s;
    uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
};
}

int datagen_main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "usage: komi datagen <out> <games> [softnodes] [seed]\n";
        return 1;
    }
    std::string out = argv[2];
    int games = std::atoi(argv[3]);
    uint64_t softNodes = argc > 4 ? std::strtoull(argv[4], nullptr, 10) : 5000;
    uint64_t seed = argc > 5 ? std::strtoull(argv[5], nullptr, 10) : (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count();
    Rng rng{seed * 0x9E3779B97F4A7C15ULL + 1};

    TT.resize(16);
    Search::set_threads(1);
    std::ofstream f(out, std::ios::app);
    uint64_t positions = 0;
    auto t0 = std::chrono::steady_clock::now();

    for (int g = 0; g < games; g++) {
        Position pos;
        Search::clear();
        // random opening: 8 or 9 random legal plies
        int randomPlies = 8 + int(rng.next() % 2);
        bool ok = true;
        for (int i = 0; i < randomPlies; i++) {
            MoveList legal;
            generate_legal(pos, legal);
            if (legal.size == 0) { ok = false; break; }
            pos.make_move(legal.moves[rng.next() % legal.size]);
        }
        if (!ok) continue;
        {
            MoveList legal;
            generate_legal(pos, legal);
            if (legal.size == 0) continue;
            SearchLimits lim;
            lim.depth = 10;
            lim.nodes = 200000;
            SearchResult r = Search::think(pos, lim, false);
            if (std::abs(r.score) > 600) continue; // unbalanced opening
        }

        std::vector<std::pair<std::string, int>> recs;
        double result = 0.5;
        int winPlies = 0, drawPlies = 0;
        for (int ply = 0;; ply++) {
            MoveList legal;
            generate_legal(pos, legal);
            if (legal.size == 0) {
                result = pos.in_check() ? (pos.stm == WHITE ? 0.0 : 1.0) : 0.5;
                break;
            }
            if (pos.is_draw(0) || ply > 400) { result = 0.5; break; }

            SearchLimits lim;
            lim.softNodes = softNodes;
            lim.nodes = softNodes * 20;
            SearchResult r = Search::think(pos, lim, false);
            int whiteScore = pos.stm == WHITE ? r.score : -r.score;

            // adjudication
            if (std::abs(r.score) >= 2000) {
                if (++winPlies >= 6) { result = whiteScore > 0 ? 1.0 : 0.0; break; }
            } else winPlies = 0;
            if (ply >= 80 && std::abs(r.score) <= 8) {
                if (++drawPlies >= 12) { result = 0.5; break; }
            } else drawPlies = 0;

            bool quiet = !pos.in_check() && !is_tactical(r.best) && std::abs(r.score) < MATE_IN_MAX;
            if (quiet) recs.emplace_back(pos.fen(), whiteScore);
            if (!pos.make_move(r.best)) break; // should not happen
        }
        char rbuf[8];
        std::snprintf(rbuf, sizeof(rbuf), "%.1f", result);
        for (auto& rec : recs) f << rec.first << " | " << rec.second << " | " << rbuf << "\n";
        positions += recs.size();
        if ((g + 1) % 20 == 0) {
            f.flush();
            double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::cerr << "games " << (g + 1) << " positions " << positions << " pos/s " << positions / s << std::endl;
        }
    }
    return 0;
}
