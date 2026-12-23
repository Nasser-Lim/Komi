// Komi - original UCI chess engine
// types.h : basic types, moves, helpers
#pragma once

#include <cstdint>
#include <string>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

using U64 = uint64_t;
using Move = uint16_t;

constexpr int MAX_PLY = 128;
constexpr int MAX_MOVES = 256;
#ifndef KC_HIDDEN
#define KC_HIDDEN 512
#endif
constexpr int NNUE_HIDDEN = KC_HIDDEN;

enum Color : int { WHITE = 0, BLACK = 1 };
enum PieceType : int { PAWN = 0, KNIGHT, BISHOP, ROOK, QUEEN, KING, NO_PT };
constexpr int NO_PIECE = 12;
constexpr int NO_SQ = 64;

inline int make_piece(int c, int pt) { return c * 6 + pt; }
inline int type_of(int pc) { return pc % 6; }
inline int color_of(int pc) { return pc / 6; }

inline int file_of(int sq) { return sq & 7; }
inline int rank_of(int sq) { return sq >> 3; }
inline int make_sq(int f, int r) { return r * 8 + f; }
inline int relative_rank(int c, int sq) { return c == WHITE ? rank_of(sq) : 7 - rank_of(sq); }
inline int flip_sq(int sq) { return sq ^ 56; }

// Castling rights
enum : int { WK = 1, WQ = 2, BK = 4, BQ = 8 };

// ---------------- Moves ----------------
// bits 0-5 from, 6-11 to, 12-15 flags
enum MoveFlag : int {
    QUIET = 0, DOUBLE_PUSH = 1, KING_CASTLE = 2, QUEEN_CASTLE = 3,
    CAPTURE = 4, EP_CAPTURE = 5,
    PR_KNIGHT = 8, PR_BISHOP = 9, PR_ROOK = 10, PR_QUEEN = 11,
    PC_KNIGHT = 12, PC_BISHOP = 13, PC_ROOK = 14, PC_QUEEN = 15
};

constexpr Move NO_MOVE = 0;
constexpr Move NULL_MOVE = 65; // from=1,to=1 : never a legal move

inline Move make_move(int from, int to, int flag) { return Move(from | (to << 6) | (flag << 12)); }
inline int move_from(Move m) { return m & 63; }
inline int move_to(Move m) { return (m >> 6) & 63; }
inline int move_flag(Move m) { return m >> 12; }
inline bool is_capture(Move m) { return (move_flag(m) & 4) != 0; }
inline bool is_promo(Move m) { return (move_flag(m) & 8) != 0; }
inline int promo_type(Move m) { return (move_flag(m) & 3) + KNIGHT; }
inline bool is_castle(Move m) { int f = move_flag(m); return f == KING_CASTLE || f == QUEEN_CASTLE; }
inline bool is_tactical(Move m) { return is_capture(m) || is_promo(m); }

// ---------------- Scores ----------------
constexpr int INF = 32001;
constexpr int MATE = 32000;
constexpr int MATE_IN_MAX = MATE - MAX_PLY;
constexpr int DRAW = 0;
constexpr int NO_SCORE = -32500;

// Tapered score packing (mg in high half, eg in low half)
struct S {
    int mg, eg;
    constexpr S() : mg(0), eg(0) {}
    constexpr S(int m, int e) : mg(m), eg(e) {}
    S operator+(const S& o) const { return S(mg + o.mg, eg + o.eg); }
    S operator-(const S& o) const { return S(mg - o.mg, eg - o.eg); }
    S operator*(int k) const { return S(mg * k, eg * k); }
    S& operator+=(const S& o) { mg += o.mg; eg += o.eg; return *this; }
    S& operator-=(const S& o) { mg -= o.mg; eg -= o.eg; return *this; }
    S operator-() const { return S(-mg, -eg); }
};

std::string move_to_uci(Move m);
std::string sq_to_str(int sq);
