// Komi - bitboard.cpp : attack table generation (magic bitboards found at startup)
#include "bitboard.h"

#include <cstdlib>

U64 PawnAttacks[2][64];
U64 KnightAttacks[64];
U64 KingAttacks[64];
U64 BetweenBB[64][64];
U64 LineBB[64][64];
U64 PassedMask[2][64];
U64 AdjacentFiles[8];
U64 ForwardFile[2][64];

Magic BishopMagics[64];
Magic RookMagics[64];

static U64 RookTable[0x19000];
static U64 BishopTable[0x1480];

static U64 slide_attacks(int sq, U64 occ, const int dirs[4][2]) {
    U64 att = 0;
    for (int d = 0; d < 4; d++) {
        int f = file_of(sq) + dirs[d][0], r = rank_of(sq) + dirs[d][1];
        while (f >= 0 && f < 8 && r >= 0 && r < 8) {
            int s = make_sq(f, r);
            att |= sq_bb(s);
            if (occ & sq_bb(s)) break;
            f += dirs[d][0]; r += dirs[d][1];
        }
    }
    return att;
}

static const int RookDirs[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
static const int BishopDirs[4][2] = {{1, 1}, {1, -1}, {-1, 1}, {-1, -1}};

// xorshift64* PRNG, fixed seed so start-up is deterministic
struct PRNG {
    U64 s;
    explicit PRNG(U64 seed) : s(seed) {}
    U64 rand64() { s ^= s >> 12; s ^= s << 25; s ^= s >> 27; return s * 2685821657736338717ULL; }
    U64 sparse() { return rand64() & rand64() & rand64(); }
};

static void init_magics(Magic* magics, U64* table, const int dirs[4][2]) {
    PRNG rng(0x9E3779B97F4A7C15ULL);
    U64 occs[4096], refs[4096];
    int epoch[4096] = {0}, cnt = 0;
    U64* ptr = table;
    for (int sq = 0; sq < 64; sq++) {
        U64 edges = ((RANK_1 | RANK_8) & ~rank_bb(rank_of(sq))) | ((FILE_A | FILE_H) & ~file_bb(file_of(sq)));
        Magic& m = magics[sq];
        m.mask = slide_attacks(sq, 0, dirs) & ~edges;
        int bits = popcount(m.mask);
        m.shift = 64 - bits;
        m.attacks = ptr;
        int size = 0;
        U64 b = 0;
        do { // Carry-Rippler enumeration of subsets
            occs[size] = b;
            refs[size] = slide_attacks(sq, b, dirs);
            size++;
            b = (b - m.mask) & m.mask;
        } while (b);
        for (int i = 0; i < size;) {
            do { m.magic = rng.sparse(); } while (popcount((m.magic * m.mask) >> 56) < 6);
            cnt++;
            for (i = 0; i < size; i++) {
                unsigned idx = m.index(occs[i]);
                if (epoch[idx] < cnt) { epoch[idx] = cnt; m.attacks[idx] = refs[i]; }
                else if (m.attacks[idx] != refs[i]) break;
            }
        }
        ptr += size;
    }
}

U64 piece_attacks(int pt, int sq, U64 occ) {
    switch (pt) {
    case KNIGHT: return KnightAttacks[sq];
    case BISHOP: return bishop_attacks(sq, occ);
    case ROOK: return rook_attacks(sq, occ);
    case QUEEN: return queen_attacks(sq, occ);
    case KING: return KingAttacks[sq];
    default: return 0;
    }
}

void init_bitboards() {
    for (int sq = 0; sq < 64; sq++) {
        U64 b = sq_bb(sq);
        PawnAttacks[WHITE][sq] = pawn_attacks_bb(WHITE, b);
        PawnAttacks[BLACK][sq] = pawn_attacks_bb(BLACK, b);
        U64 k = shift_east(b) | shift_west(b);
        k |= shift_north(k | b) | shift_south(k | b);
        KingAttacks[sq] = k & ~b;
        U64 n = 0;
        int f = file_of(sq), r = rank_of(sq);
        const int kn[8][2] = {{1, 2}, {2, 1}, {2, -1}, {1, -2}, {-1, -2}, {-2, -1}, {-2, 1}, {-1, 2}};
        for (auto& d : kn) {
            int ff = f + d[0], rr = r + d[1];
            if (ff >= 0 && ff < 8 && rr >= 0 && rr < 8) n |= sq_bb(make_sq(ff, rr));
        }
        KnightAttacks[sq] = n;
    }
    init_magics(RookMagics, RookTable, RookDirs);
    init_magics(BishopMagics, BishopTable, BishopDirs);

    for (int a = 0; a < 64; a++)
        for (int b = 0; b < 64; b++) {
            BetweenBB[a][b] = LineBB[a][b] = 0;
            if (a == b) continue;
            if (slide_attacks(a, 0, RookDirs) & sq_bb(b)) {
                LineBB[a][b] = (slide_attacks(a, 0, RookDirs) & slide_attacks(b, 0, RookDirs)) | sq_bb(a) | sq_bb(b);
                BetweenBB[a][b] = slide_attacks(a, sq_bb(b), RookDirs) & slide_attacks(b, sq_bb(a), RookDirs);
            }
            if (slide_attacks(a, 0, BishopDirs) & sq_bb(b)) {
                LineBB[a][b] = (slide_attacks(a, 0, BishopDirs) & slide_attacks(b, 0, BishopDirs)) | sq_bb(a) | sq_bb(b);
                BetweenBB[a][b] = slide_attacks(a, sq_bb(b), BishopDirs) & slide_attacks(b, sq_bb(a), BishopDirs);
            }
        }

    for (int f = 0; f < 8; f++)
        AdjacentFiles[f] = (f > 0 ? file_bb(f - 1) : 0) | (f < 7 ? file_bb(f + 1) : 0);

    for (int sq = 0; sq < 64; sq++) {
        int f = file_of(sq), r = rank_of(sq);
        U64 fwdW = 0, fwdB = 0;
        for (int rr = r + 1; rr < 8; rr++) fwdW |= rank_bb(rr);
        for (int rr = r - 1; rr >= 0; rr--) fwdB |= rank_bb(rr);
        ForwardFile[WHITE][sq] = fwdW & file_bb(f);
        ForwardFile[BLACK][sq] = fwdB & file_bb(f);
        PassedMask[WHITE][sq] = fwdW & (file_bb(f) | AdjacentFiles[f]);
        PassedMask[BLACK][sq] = fwdB & (file_bb(f) | AdjacentFiles[f]);
    }
}
