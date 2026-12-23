// Komi - tools/trainer.cpp : CPU trainer for the Komi NNUE (768 -> H)x2 -> 1, SCReLU.
// Usage: trainer <data.txt> <out.bin> [epochs=20] [lambda=0.7] [evalscale=110]
// Data lines: "<fen> | <score cp white POV> | <result white POV 1.0/0.5/0.0>"  (komi datagen)
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifndef KC_HIDDEN
#define KC_HIDDEN 256
#endif
constexpr int IN = 768, H = KC_HIDDEN, QA = 255, QB = 64, SCALE = 400;

struct Sample {
    uint32_t start;   // index into pieces
    uint8_t count;
    uint8_t stm;
    int16_t score;    // white POV
    uint8_t wdl;      // 0,1,2 (white POV)
};
static std::vector<Sample> samples;
static std::vector<uint16_t> pieces; // (pc << 6) | sq, pc = color*6+pt

static int pc_index(char c) {
    const char* s = "PNBRQKpnbrqk";
    const char* p = strchr(s, c);
    return p ? int(p - s) : -1;
}

static bool gMirror = false;

static bool parse_line(const std::string& line) {
    size_t b1 = line.find('|');
    if (b1 == std::string::npos) return false;
    size_t b2 = line.find('|', b1 + 1);
    if (b2 == std::string::npos) return false;
    std::istringstream fs(line.substr(0, b1));
    std::string board, side, castling;
    fs >> board >> side >> castling;
    int score = std::stoi(line.substr(b1 + 1, b2 - b1 - 1));
    double res = std::stod(line.substr(b2 + 1));
    Sample s;
    s.start = (uint32_t)pieces.size();
    s.count = 0;
    int sq = 56;
    for (char c : board) {
        if (c == '/') sq -= 16;
        else if (c >= '1' && c <= '8') sq += c - '0';
        else {
            int pc = pc_index(c);
            if (pc < 0) return false;
            pieces.push_back(uint16_t((pc << 6) | sq));
            s.count++;
            sq++;
        }
    }
    s.stm = side == "b" ? 1 : 0;
    s.score = (int16_t)std::clamp(score, -4000, 4000);
    s.wdl = res > 0.75 ? 2 : res < 0.25 ? 0 : 1;
    samples.push_back(s);
    // left-right mirror augmentation (exact symmetry when no castling rights remain)
    if (gMirror && castling == "-") {
        Sample m = s;
        m.start = (uint32_t)pieces.size();
        for (int k = 0; k < s.count; k++) {
            uint16_t pk = pieces[s.start + k];
            pieces.push_back(uint16_t((pk & ~63) | ((pk & 63) ^ 7)));
        }
        samples.push_back(m);
    }
    return true;
}

static inline int feat(int persp, int pc, int sq) {
    int c = pc / 6, pt = pc % 6;
    int rel = (c == persp) ? 0 : 6;
    int s = persp == 0 ? sq : (sq ^ 56);
    return (rel + pt) * 64 + s;
}

struct Params {
    std::vector<float> w1, b1, w2;
    float b2 = 0;
    Params() : w1(IN * H), b1(H), w2(2 * H) {}
};

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: trainer <data> <out.bin> [epochs] [lambda] [evalscale]\n"); return 1; }
    int epochs = argc > 3 ? atoi(argv[3]) : 20;
    float lambda = argc > 4 ? (float)atof(argv[4]) : 0.7f;
    float evalScale = argc > 5 ? (float)atof(argv[5]) : 110.0f;
    int threads = std::max(1u, std::thread::hardware_concurrency());
    const int BATCH = 16384;

    gMirror = getenv("KC_MIRROR") != nullptr;
    {
        std::ifstream in(argv[1]);
        std::string line;
        while (std::getline(in, line)) parse_line(line);
    }
    size_t N = samples.size();
    fprintf(stderr, "samples: %zu\n", N);
    if (N < BATCH) return 1;

    Params P, M, V; // weights, adam m, adam v
    std::mt19937 rng(1234);
    {
        std::normal_distribution<float> d1(0.0f, std::sqrt(1.0f / 32.0f));
        for (auto& w : P.w1) w = d1(rng);
        for (auto& b : P.b1) b = 0.0f;
        std::normal_distribution<float> d2(0.0f, std::sqrt(1.0f / H));
        for (auto& w : P.w2) w = d2(rng);
    }

    std::vector<uint32_t> order(N);
    for (size_t i = 0; i < N; i++) order[i] = (uint32_t)i;
    // hold out 1% for validation
    std::shuffle(order.begin(), order.end(), rng);
    size_t valN = std::max<size_t>(N / 100, 1000);
    std::vector<uint32_t> val(order.begin(), order.begin() + valN);
    order.erase(order.begin(), order.begin() + valN);
    size_t trainN = order.size();

    struct Grad { std::vector<float> w1, b1, w2; double b2; double loss; std::vector<uint8_t> touched; };
    std::vector<Grad> grads(threads);
    for (auto& g : grads) { g.w1.assign(IN * H, 0); g.b1.assign(H, 0); g.w2.assign(2 * H, 0); g.touched.assign(IN, 0); }

    auto forward_backward = [&](const Sample& s, Grad* g, double& lossOut) {
        float accW[H], accB[H];
        for (int i = 0; i < H; i++) accW[i] = accB[i] = P.b1[i];
        int fw[32], fb[32];
        for (int k = 0; k < s.count; k++) {
            uint16_t pk = pieces[s.start + k];
            int pc = pk >> 6, sq = pk & 63;
            fw[k] = feat(0, pc, sq);
            fb[k] = feat(1, pc, sq);
            const float* ww = &P.w1[fw[k] * H];
            const float* wb = &P.w1[fb[k] * H];
            for (int i = 0; i < H; i++) { accW[i] += ww[i]; accB[i] += wb[i]; }
        }
        float* us = s.stm == 0 ? accW : accB;
        float* them = s.stm == 0 ? accB : accW;
        float out = P.b2;
        float aUs[H], aThem[H];
        for (int i = 0; i < H; i++) {
            float c = std::clamp(us[i], 0.0f, 1.0f); aUs[i] = c * c;
            float d = std::clamp(them[i], 0.0f, 1.0f); aThem[i] = d * d;
            out += aUs[i] * P.w2[i] + aThem[i] * P.w2[H + i];
        }
        // targets from side-to-move POV
        float score = s.stm == 0 ? s.score : -s.score;
        float wdl = s.wdl * 0.5f;
        if (s.stm == 1) wdl = 1.0f - wdl;
        float tScore = 1.0f / (1.0f + std::exp(-score / evalScale));
        float target = lambda * tScore + (1.0f - lambda) * wdl;
        float pred = 1.0f / (1.0f + std::exp(-out * SCALE / evalScale));
        float err = pred - target;
        lossOut += err * err;
        if (!g) return;
        float dOut = 2.0f * err * pred * (1.0f - pred) * SCALE / evalScale;
        g->b2 += dOut;
        float dUs[H], dThem[H];
        for (int i = 0; i < H; i++) {
            g->w2[i] += dOut * aUs[i];
            g->w2[H + i] += dOut * aThem[i];
            dUs[i] = (us[i] > 0.0f && us[i] < 1.0f) ? dOut * P.w2[i] * 2.0f * us[i] : 0.0f;
            dThem[i] = (them[i] > 0.0f && them[i] < 1.0f) ? dOut * P.w2[H + i] * 2.0f * them[i] : 0.0f;
        }
        float* dW = s.stm == 0 ? dUs : dThem;   // gradient wrt white-perspective accumulator
        float* dB = s.stm == 0 ? dThem : dUs;
        for (int i = 0; i < H; i++) g->b1[i] += dW[i] + dB[i];
        for (int k = 0; k < s.count; k++) {
            float* gw = &g->w1[fw[k] * H];
            float* gb = &g->w1[fb[k] * H];
            g->touched[fw[k]] = g->touched[fb[k]] = 1;
            for (int i = 0; i < H; i++) { gw[i] += dW[i]; gb[i] += dB[i]; }
        }
    };

    auto validate = [&]() {
        std::vector<double> part(threads, 0.0);
        std::vector<std::thread> ts;
        for (int t = 0; t < threads; t++)
            ts.emplace_back([&, t]() { for (size_t i = t; i < val.size(); i += threads) forward_backward(samples[val[i]], nullptr, part[t]); });
        for (auto& t : ts) t.join();
        double s = 0; for (double p : part) s += p;
        return s / val.size();
    };

    const float b1c = 0.9f, b2c = 0.999f, eps = 1e-8f;
    long step = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (int ep = 1; ep <= epochs; ep++) {
        float lr = 0.001f;
        if (ep > epochs * 0.6) lr *= 0.3f;
        if (ep > epochs * 0.85) lr *= 0.3f;
        std::shuffle(order.begin(), order.end(), rng);
        double epLoss = 0;
        for (size_t bs = 0; bs + BATCH <= trainN; bs += BATCH) {
            std::vector<std::thread> ts;
            for (int t = 0; t < threads; t++)
                ts.emplace_back([&, t]() {
                    Grad& g = grads[t];
                    g.b2 = 0; g.loss = 0;
                    std::fill(g.b1.begin(), g.b1.end(), 0.0f);
                    std::fill(g.w2.begin(), g.w2.end(), 0.0f);
                    for (int f = 0; f < IN; f++) if (g.touched[f]) { std::fill(&g.w1[f * H], &g.w1[f * H] + H, 0.0f); g.touched[f] = 0; }
                    for (size_t i = bs + t; i < bs + BATCH; i += threads) forward_backward(samples[order[i]], &g, g.loss);
                });
            for (auto& t : ts) t.join();
            step++;
            float bc1 = 1.0f - std::pow(b1c, (float)step), bc2 = 1.0f - std::pow(b2c, (float)step);
            auto adam = [&](float& w, float& m, float& v, float gsum) {
                float gr = gsum / BATCH;
                m = b1c * m + (1 - b1c) * gr;
                v = b2c * v + (1 - b2c) * gr * gr;
                w -= lr * (m / bc1) / (std::sqrt(v / bc2) + eps);
            };
            // w1 update split across threads by feature rows
            {
                std::vector<std::thread> ts2;
                for (int t = 0; t < threads; t++)
                    ts2.emplace_back([&, t]() {
                        for (int f = t; f < IN; f += threads) {
                            bool any = false;
                            for (int k = 0; k < threads; k++) any |= grads[k].touched[f] != 0;
                            for (int i = 0; i < H; i++) {
                                int idx = f * H + i;
                                float gs = 0;
                                if (any) for (int k = 0; k < threads; k++) gs += grads[k].w1[idx];
                                adam(P.w1[idx], M.w1[idx], V.w1[idx], gs);
                            }
                        }
                    });
                for (auto& t : ts2) t.join();
            }
            for (int i = 0; i < H; i++) {
                float gs = 0; for (int k = 0; k < threads; k++) gs += grads[k].b1[i];
                adam(P.b1[i], M.b1[i], V.b1[i], gs);
            }
            for (int i = 0; i < 2 * H; i++) {
                float gs = 0; for (int k = 0; k < threads; k++) gs += grads[k].w2[i];
                adam(P.w2[i], M.w2[i], V.w2[i], gs);
                P.w2[i] = std::clamp(P.w2[i], -1.98f, 1.98f);
            }
            {
                double gs = 0; for (int k = 0; k < threads; k++) gs += grads[k].b2;
                adam(P.b2, M.b2, V.b2, (float)gs);
            }
            for (int k = 0; k < threads; k++) epLoss += grads[k].loss;
        }
        double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "epoch %d  train %.6f  val %.6f  lr %.5f  %.0fs\n", ep, epLoss / trainN, validate(), lr, secs);
    }

    // quantise and write
    std::ofstream out(argv[2], std::ios::binary);
    auto q = [](float v, float s) { return (int16_t)std::clamp<long>(std::lround(v * s), -32767, 32767); };
    for (int i = 0; i < IN * H; i++) { int16_t x = q(P.w1[i], QA); out.write((char*)&x, 2); }
    for (int i = 0; i < H; i++) { int16_t x = q(P.b1[i], QA); out.write((char*)&x, 2); }
    for (int i = 0; i < 2 * H; i++) { int16_t x = q(P.w2[i], QB); out.write((char*)&x, 2); }
    { int16_t x = q(P.b2, (float)QA * QB); out.write((char*)&x, 2); }
    fprintf(stderr, "wrote %s\n", argv[2]);
    return 0;
}
