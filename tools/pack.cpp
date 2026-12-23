// Komi - tools/pack.cpp : packs datagen text files for tools/train_gpu.py.
// Usage: kc-pack <a.txt> [b.txt ...]   writes a.bin, b.bin ... (36 bytes per position)
// Record: 32 bytes board (4 bits per square, a1 first, 0 = empty, 1..12 = PNBRQKpnbrqk),
//         int16 score (cp, white POV), uint8 result (0, 1, 2 = white loss, draw, win), uint8 flags (1 = black to move, 2 = castling rights left)
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#pragma pack(push, 1)
struct Rec { uint8_t board[32]; int16_t score; uint8_t wdl, flags; };
#pragma pack(pop)
static_assert(sizeof(Rec) == 36, "record size");

static bool parse(const std::string& line, Rec& r) {
    std::memset(&r, 0, sizeof(r));
    const char* p = line.c_str();
    int sq = 56;
    for (; *p && *p != ' '; p++) {
        if (*p == '/') sq -= 16;
        else if (*p >= '1' && *p <= '8') sq += *p - '0';
        else {
            const char* s = "PNBRQKpnbrqk";
            const char* q = std::strchr(s, *p);
            if (!q || sq < 0 || sq > 63) return false;
            r.board[sq >> 1] |= uint8_t((q - s + 1) << ((sq & 1) * 4));
            sq++;
        }
    }
    if (*p != ' ' || (p[1] != 'w' && p[1] != 'b') || p[2] != ' ') return false;
    r.flags = (p[1] == 'b' ? 1 : 0) | (p[3] != '-' ? 2 : 0);
    const char* b1 = std::strchr(p, '|');
    const char* b2 = b1 ? std::strchr(b1 + 1, '|') : nullptr;
    if (!b2) return false;
    r.score = (int16_t)std::clamp(std::atoi(b1 + 1), -4000, 4000);
    double res = std::atof(b2 + 1);
    r.wdl = res > 0.75 ? 2 : res < 0.25 ? 0 : 1;
    return true;
}

int main(int argc, char** argv) {
    size_t total = 0, bad = 0;
    for (int i = 1; i < argc; i++) {
        std::string in = argv[i], out = in.substr(0, in.rfind('.')) + ".bin";
        std::ifstream f(in, std::ios::binary);
        if (!f) { std::fprintf(stderr, "cannot open %s\n", in.c_str()); return 1; }
        std::vector<Rec> recs;
        std::string line;
        Rec r;
        while (std::getline(f, line)) { if (parse(line, r)) recs.push_back(r); else bad++; }
        std::ofstream o(out, std::ios::binary);
        o.write((const char*)recs.data(), recs.size() * sizeof(Rec));
        if (!o) { std::fprintf(stderr, "cannot write %s\n", out.c_str()); return 1; }
        total += recs.size();
    }
    std::printf("positions %zu bad lines %zu\n", total, bad);
    return bad ? 2 : 0;
}
