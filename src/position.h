// Komi - position.h : board representation
#pragma once

#include <string>
#include <vector>

#include "bitboard.h"

namespace Zobrist {
extern U64 psq[12][64];
extern U64 castle[16];
extern U64 ep[8];
extern U64 side;
void init();
}

struct StateInfo {
    U64 key;
    U64 pawnKey;
    U64 nonPawnKey[2];  // per colour, non-pawn pieces incl. king
    U64 checkers;
    int castle;
    int ep;
    int rule50;
    int pliesFromNull;
    int captured;   // captured piece (NO_PIECE if none)
    int moved;      // moved piece (as it was before the move)
    Move move;
    uint8_t accValid;  // bit c: the NNUE accumulator of colour c's view is up to date
};

struct alignas(64) Accumulator {
    int16_t v[2][NNUE_HIDDEN];
};

class Position {
public:
    U64 pieces[12];   // by piece
    U64 byColor[2];
    U64 occupied;
    int board[64];
    int stm;
    int gamePly;
    std::vector<StateInfo> states;
    mutable std::vector<Accumulator> accs; // parallel to states (NNUE)

    Position() { set_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"); }

    bool set_fen(const std::string& fen);
    std::string fen() const;

    const StateInfo& st() const { return states.back(); }
    StateInfo& st() { return states.back(); }

    U64 bb(int c, int pt) const { return pieces[make_piece(c, pt)]; }
    U64 type_bb(int pt) const { return pieces[pt] | pieces[pt + 6]; }
    int king_sq(int c) const { return lsb(pieces[make_piece(c, KING)]); }
    U64 checkers() const { return st().checkers; }
    bool in_check() const { return st().checkers != 0; }

    U64 attackers_to(int sq, U64 occ) const;
    bool attacked(int sq, int byColor_) const;
    U64 compute_checkers() const;

    // returns false (and leaves the position unchanged) if the move leaves own king in check
    bool make_move(Move m);
    void unmake_move();
    void make_null();
    void unmake_null();

    bool is_pseudo_legal(Move m) const;
    bool gives_check_approx(Move m) const;
    bool is_repetition(int ply) const;
    bool is_draw(int ply) const;
    bool insufficient_material() const;
    bool non_pawn_material(int c) const;
    int see_value(Move m) const;
    bool see_ge(Move m, int threshold) const;

    void print() const;
    U64 key() const { return st().key; }

private:
    void put_piece(int pc, int sq);
    void remove_piece(int sq);
    void move_piece(int from, int to);
    U64 compute_key() const;
    U64 compute_pawn_key() const;
};

extern const int SeeValue[7];
