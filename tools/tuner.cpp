// Komi - tools/tuner.cpp : Texel-style logistic regression tuner for the HCE weights.
// Usage: tuner <epd file> [epochs] > src/eval_params.cpp
// EPD lines: "<fen> ... "1-0";" / "0-1" / "1/2-1/2"  (zurichess quiet-labeled format), or
//            "<fen> | <score> | <wdl 0/0.5/1>" (Komi datagen format; uses wdl only)
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include "../src/eval.h"
#include "../src/position.h"

using namespace EvalIdx;

struct Entry {
    float result;
    float score;     // search score (white POV) from datagen, NAN if absent
    uint8_t phase;
    uint8_t scale;
    uint32_t start;  // into coef arrays
    uint16_t count;
};

static std::vector<Entry> entries;
static std::vector<uint16_t> cidx;
static std::vector<int16_t> cval;

static double mg[COUNT], eg[COUNT];

static double entry_eval(const Entry& e) {
    double m = 0, g = 0;
    for (uint32_t i = e.start; i < e.start + e.count; i++) {
        m += mg[cidx[i]] * cval[i];
        g += eg[cidx[i]] * cval[i];
    }
    return (m * e.phase + g * (24 - e.phase) * e.scale / 64.0) / 24.0;
}

static inline double sigmoid(double K, double v) { return 1.0 / (1.0 + std::exp(-K * v / 400.0)); }

static double total_error(double K, int threads) {
    std::vector<double> part(threads, 0.0);
    std::vector<std::thread> ts;
    size_t n = entries.size();
    for (int t = 0; t < threads; t++)
        ts.emplace_back([&, t]() {
            double s = 0;
            for (size_t i = t; i < n; i += threads) {
                double d = entries[i].result - sigmoid(K, entry_eval(entries[i]));
                s += d * d;
            }
            part[t] = s;
        });
    for (auto& t : ts) t.join();
    double s = 0;
    for (double p : part) s += p;
    return s / n;
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: tuner <epd> [epochs]\n"); return 1; }
    int epochs = argc > 2 ? atoi(argv[2]) : 3000;
    int threads = std::max(1u, std::thread::hardware_concurrency());
    init_bitboards();
    Zobrist::init();
    init_eval();
    for (int i = 0; i < COUNT; i++) { mg[i] = EvalParams[i].mg; eg[i] = EvalParams[i].eg; }

    std::ifstream in(argv[1]);
    std::string line;
    Position pos;
    EvalTrace tr;
    size_t lines = 0;
    while (std::getline(in, line)) {
        float res;
        int dgScore = 0;
        bool hasScore = false;
        std::string fen;
        size_t bar = line.find('|');
        if (bar != std::string::npos) {
            fen = line.substr(0, bar);
            size_t bar2 = line.find('|', bar + 1);
            res = std::stof(line.substr(bar2 + 1));
            dgScore = std::stoi(line.substr(bar + 1, bar2 - bar - 1));
            hasScore = true;
        } else {
            if (line.find("\"1-0\"") != std::string::npos) res = 1.0f;
            else if (line.find("\"0-1\"") != std::string::npos) res = 0.0f;
            else if (line.find("\"1/2-1/2\"") != std::string::npos) res = 0.5f;
            else continue;
            // first 4 fields
            size_t p = 0;
            for (int f = 0; f < 4; f++) p = line.find(' ', p + 1);
            fen = line.substr(0, p);
        }
        if (!pos.set_fen(fen)) continue;
        evaluate_hce(pos, &tr);
        Entry e;
        e.result = res;
        e.score = hasScore ? (float)dgScore : NAN;
        e.phase = (uint8_t)tr.phase;
        e.scale = (uint8_t)tr.scale;
        e.start = (uint32_t)cidx.size();
        e.count = 0;
        for (int i = 0; i < COUNT; i++) {
            int d = tr.coef[i][WHITE] - tr.coef[i][BLACK];
            if (d) { cidx.push_back((uint16_t)i); cval.push_back((int16_t)d); e.count++; }
        }
        entries.push_back(e);
        if (++lines % 200000 == 0) fprintf(stderr, "loaded %zu\n", lines);
    }
    fprintf(stderr, "positions: %zu, coefficients: %zu\n", entries.size(), cidx.size());

    // fit K
    double K = 1.0, best = total_error(K, threads);
    for (double step = 0.5; step > 0.001; step /= 2) {
        for (int dir : {-1, 1}) {
            while (true) {
                double k2 = K + dir * step;
                double e2 = total_error(k2, threads);
                if (e2 < best) { best = e2; K = k2; } else break;
            }
        }
    }
    fprintf(stderr, "K = %.4f  initial error = %.6f\n", K, best);
    const char* lam = getenv("KC_LAMBDA");
    double lambda = lam ? atof(lam) : 0.0;
    if (lambda > 0) {
        for (auto& e : entries)
            if (!std::isnan(e.score)) e.result = float(lambda * sigmoid(K, e.score) + (1 - lambda) * e.result);
        fprintf(stderr, "blended targets with lambda %.2f, error now %.6f\n", lambda, total_error(K, threads));
    }

    // Adam
    std::vector<double> mM(COUNT, 0), vM(COUNT, 0), mE(COUNT, 0), vE(COUNT, 0);
    const double lr = 1.0, b1 = 0.9, b2 = 0.999, eps = 1e-8;
    size_t n = entries.size();
    for (int ep = 1; ep <= epochs; ep++) {
        std::vector<std::vector<double>> gM(threads, std::vector<double>(COUNT, 0)), gE(threads, std::vector<double>(COUNT, 0));
        std::vector<std::thread> ts;
        for (int t = 0; t < threads; t++)
            ts.emplace_back([&, t]() {
                for (size_t i = t; i < n; i += threads) {
                    const Entry& e = entries[i];
                    double s = sigmoid(K, entry_eval(e));
                    double g = (s - e.result) * s * (1 - s); // d(err)/d(eval) up to constant
                    double gm = g * e.phase / 24.0;
                    double ge = g * (24 - e.phase) * e.scale / (64.0 * 24.0);
                    for (uint32_t j = e.start; j < e.start + e.count; j++) {
                        gM[t][cidx[j]] += gm * cval[j];
                        gE[t][cidx[j]] += ge * cval[j];
                    }
                }
            });
        for (auto& t : ts) t.join();
        for (int i = 0; i < COUNT; i++) {
            double gm = 0, ge = 0;
            for (int t = 0; t < threads; t++) { gm += gM[t][i]; ge += gE[t][i]; }
            gm /= n; ge /= n;
            mM[i] = b1 * mM[i] + (1 - b1) * gm; vM[i] = b2 * vM[i] + (1 - b2) * gm * gm;
            mE[i] = b1 * mE[i] + (1 - b1) * ge; vE[i] = b2 * vE[i] + (1 - b2) * ge * ge;
            double mh = mM[i] / (1 - std::pow(b1, ep)), vh = vM[i] / (1 - std::pow(b2, ep));
            double eh = mE[i] / (1 - std::pow(b1, ep)), wh = vE[i] / (1 - std::pow(b2, ep));
            mg[i] -= lr * mh / (std::sqrt(vh) + eps);
            eg[i] -= lr * eh / (std::sqrt(wh) + eps);
        }
        // keep king material at zero (it is not used) and pawn PST on back ranks at zero
        if (ep % 100 == 0 || ep == epochs) fprintf(stderr, "epoch %d error %.6f\n", ep, total_error(K, threads));
    }
    print_params_header(mg, eg);
    return 0;
}
