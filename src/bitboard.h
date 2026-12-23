// Komi - bitboard.h : bitboard utilities and attack tables
#pragma once

#include "types.h"

constexpr U64 FILE_A = 0x0101010101010101ULL;
constexpr U64 FILE_H = FILE_A << 7;
constexpr U64 RANK_1 = 0xFFULL;
constexpr U64 RANK_8 = RANK_1 << 56;

inline U64 sq_bb(int sq) { return 1ULL << sq; }
inline U64 file_bb(int f) { return FILE_A << f; }
inline U64 rank_bb(int r) { return RANK_1 << (8 * r); }

inline int popcount(U64 b) {
#if defined(_MSC_VER)
    return (int)__popcnt64(b);
#else
    return __builtin_popcountll(b);
#endif
}

inline int lsb(U64 b) {
#if defined(_MSC_VER)
    unsigned long idx; _BitScanForward64(&idx, b); return (int)idx;
#else
    return __builtin_ctzll(b);
#endif
}

inline int msb(U64 b) {
#if defined(_MSC_VER)
    unsigned long idx; _BitScanReverse64(&idx, b); return (int)idx;
#else
    return 63 ^ __builtin_clzll(b);
#endif
}

inline int pop_lsb(U64& b) { int s = lsb(b); b &= b - 1; return s; }
inline bool more_than_one(U64 b) { return (b & (b - 1)) != 0; }

inline U64 shift_north(U64 b) { return b << 8; }
inline U64 shift_south(U64 b) { return b >> 8; }
inline U64 shift_east(U64 b) { return (b & ~FILE_H) << 1; }
inline U64 shift_west(U64 b) { return (b & ~FILE_A) >> 1; }
inline U64 pawn_push(int c, U64 b) { return c == WHITE ? b << 8 : b >> 8; }
inline U64 pawn_attacks_bb(int c, U64 b) {
    return c == WHITE ? (shift_east(b) | shift_west(b)) << 8 : (shift_east(b) | shift_west(b)) >> 8;
}

extern U64 PawnAttacks[2][64];
extern U64 KnightAttacks[64];
extern U64 KingAttacks[64];
extern U64 BetweenBB[64][64];
extern U64 LineBB[64][64];
extern U64 PassedMask[2][64];
extern U64 AdjacentFiles[8];
extern U64 ForwardFile[2][64];

struct Magic {
    U64 mask;
    U64 magic;
    U64* attacks;
    int shift;
    unsigned index(U64 occ) const { return unsigned(((occ & mask) * magic) >> shift); }
};

extern Magic BishopMagics[64];
extern Magic RookMagics[64];

inline U64 bishop_attacks(int sq, U64 occ) { const Magic& m = BishopMagics[sq]; return m.attacks[m.index(occ)]; }
inline U64 rook_attacks(int sq, U64 occ) { const Magic& m = RookMagics[sq]; return m.attacks[m.index(occ)]; }
inline U64 queen_attacks(int sq, U64 occ) { return bishop_attacks(sq, occ) | rook_attacks(sq, occ); }

U64 piece_attacks(int pt, int sq, U64 occ);

void init_bitboards();
