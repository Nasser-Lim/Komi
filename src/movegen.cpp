// Komi - movegen.cpp
#include "movegen.h"

#include <chrono>
#include <iostream>

static inline void add_promos(MoveList& list, int from, int to, bool capture, GenType type) {
    int base = capture ? PC_KNIGHT : PR_KNIGHT;
    // queen promotions (and captures) count as noisy; underpromotions as quiet
    if (type != GEN_QUIET) list.add(make_move(from, to, base + 3));
    if (type != GEN_NOISY) {
        list.add(make_move(from, to, base + 0));
        list.add(make_move(from, to, base + 1));
        list.add(make_move(from, to, base + 2));
    }
}

static void gen_pawn_moves(const Position& pos, MoveList& list, GenType type) {
    const int us = pos.stm, them = us ^ 1;
    const U64 pawns = pos.bb(us, PAWN);
    const U64 empty = ~pos.occupied;
    const U64 enemies = pos.byColor[them];
    const U64 promoRank = us == WHITE ? RANK_8 : RANK_1;
    const U64 thirdRank = us == WHITE ? rank_bb(2) : rank_bb(5);
    const int up = us == WHITE ? 8 : -8;

    U64 push1 = pawn_push(us, pawns) & empty;
    U64 push2 = pawn_push(us, push1 & thirdRank) & empty;

    if (type != GEN_NOISY) {
        U64 b = push1 & ~promoRank;
        while (b) { int to = pop_lsb(b); list.add(make_move(to - up, to, QUIET)); }
        b = push2;
        while (b) { int to = pop_lsb(b); list.add(make_move(to - 2 * up, to, DOUBLE_PUSH)); }
    }
    U64 promos = push1 & promoRank;
    while (promos) { int to = pop_lsb(promos); add_promos(list, to - up, to, false, type); }

    U64 capL, capR;
    int dl, dr;
    if (us == WHITE) { capL = shift_west(pawns) << 8; dl = 7; capR = shift_east(pawns) << 8; dr = 9; }
    else { capL = shift_west(pawns) >> 8; dl = -9; capR = shift_east(pawns) >> 8; dr = -7; }
    capL &= enemies; capR &= enemies;

    U64 b = capL & promoRank;
    while (b) { int to = pop_lsb(b); add_promos(list, to - dl, to, true, type); }
    b = capR & promoRank;
    while (b) { int to = pop_lsb(b); add_promos(list, to - dr, to, true, type); }
    if (type != GEN_QUIET) {
        b = capL & ~promoRank;
        while (b) { int to = pop_lsb(b); list.add(make_move(to - dl, to, CAPTURE)); }
        b = capR & ~promoRank;
        while (b) { int to = pop_lsb(b); list.add(make_move(to - dr, to, CAPTURE)); }
        int ep = pos.st().ep;
        if (ep != NO_SQ) {
            U64 att = PawnAttacks[them][ep] & pawns;
            while (att) { int from = pop_lsb(att); list.add(make_move(from, ep, EP_CAPTURE)); }
        }
    }
}

void generate_moves(const Position& pos, MoveList& list, GenType type) {
    const int us = pos.stm, them = us ^ 1;
    const U64 own = pos.byColor[us], enemies = pos.byColor[them];
    U64 targets = type == GEN_ALL ? ~own : type == GEN_NOISY ? enemies : ~pos.occupied;

    gen_pawn_moves(pos, list, type);

    for (int pt = KNIGHT; pt <= KING; pt++) {
        U64 pcs = pos.bb(us, pt);
        while (pcs) {
            int from = pop_lsb(pcs);
            U64 att = piece_attacks(pt, from, pos.occupied) & targets;
            while (att) {
                int to = pop_lsb(att);
                list.add(make_move(from, to, (enemies & sq_bb(to)) ? CAPTURE : QUIET));
            }
        }
    }

    if (type != GEN_NOISY && !pos.in_check()) {
        int castle = pos.st().castle;
        if (us == WHITE) {
            if ((castle & WK) && !(pos.occupied & 0x60ULL) && pos.board[7] == make_piece(WHITE, ROOK) &&
                !pos.attacked(5, BLACK) && !pos.attacked(6, BLACK))
                list.add(make_move(4, 6, KING_CASTLE));
            if ((castle & WQ) && !(pos.occupied & 0x0EULL) && pos.board[0] == make_piece(WHITE, ROOK) &&
                !pos.attacked(3, BLACK) && !pos.attacked(2, BLACK))
                list.add(make_move(4, 2, QUEEN_CASTLE));
        } else {
            if ((castle & BK) && !(pos.occupied & (0x60ULL << 56)) && pos.board[63] == make_piece(BLACK, ROOK) &&
                !pos.attacked(61, WHITE) && !pos.attacked(62, WHITE))
                list.add(make_move(60, 62, KING_CASTLE));
            if ((castle & BQ) && !(pos.occupied & (0x0EULL << 56)) && pos.board[56] == make_piece(BLACK, ROOK) &&
                !pos.attacked(59, WHITE) && !pos.attacked(58, WHITE))
                list.add(make_move(60, 58, QUEEN_CASTLE));
        }
    }
}

void generate_legal(Position& pos, MoveList& list) {
    MoveList pl;
    generate_moves(pos, pl, GEN_ALL);
    list.size = 0;
    for (int i = 0; i < pl.size; i++) {
        if (pos.make_move(pl.moves[i])) {
            pos.unmake_move();
            list.add(pl.moves[i]);
        }
    }
}

uint64_t perft(Position& pos, int depth) {
    MoveList list;
    generate_moves(pos, list, GEN_ALL);
    uint64_t n = 0;
    for (int i = 0; i < list.size; i++) {
        if (!pos.make_move(list.moves[i])) continue;
        n += depth <= 1 ? 1 : perft(pos, depth - 1);
        pos.unmake_move();
    }
    return n;
}

void perft_divide(Position& pos, int depth) {
    auto t0 = std::chrono::steady_clock::now();
    MoveList list;
    generate_moves(pos, list, GEN_ALL);
    uint64_t total = 0;
    for (int i = 0; i < list.size; i++) {
        if (!pos.make_move(list.moves[i])) continue;
        uint64_t n = depth <= 1 ? 1 : perft(pos, depth - 1);
        pos.unmake_move();
        std::cout << move_to_uci(list.moves[i]) << ": " << n << "\n";
        total += n;
    }
    double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "\nNodes: " << total << "  Time: " << s << "s  NPS: " << uint64_t(total / (s > 0 ? s : 1e-9)) << std::endl;
}

Move parse_uci_move(Position& pos, const std::string& s) {
    MoveList list;
    generate_legal(pos, list);
    for (int i = 0; i < list.size; i++)
        if (move_to_uci(list.moves[i]) == s) return list.moves[i];
    return NO_MOVE;
}
