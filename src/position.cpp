// Komi - position.cpp
#include "position.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <sstream>

namespace Zobrist {
U64 psq[12][64];
U64 castle[16];
U64 ep[8];
U64 side;
void init() {
    U64 s = 0x2545F4914F6CDD1DULL;
    auto rnd = [&]() { s ^= s >> 12; s ^= s << 25; s ^= s >> 27; return s * 2685821657736338717ULL; };
    for (int p = 0; p < 12; p++)
        for (int q = 0; q < 64; q++) psq[p][q] = rnd();
    for (int i = 0; i < 16; i++) castle[i] = rnd();
    for (int i = 0; i < 8; i++) ep[i] = rnd();
    side = rnd();
}
} // namespace Zobrist

const int SeeValue[7] = {100, 320, 330, 500, 950, 20000, 0};

static const char* PieceChars = "PNBRQKpnbrqk";

// Castling rights that remain after a move touches a square
static int CastleMask[64];
static bool castleMaskInit = false;
static void init_castle_mask() {
    for (int i = 0; i < 64; i++) CastleMask[i] = 15;
    CastleMask[0] &= ~WQ; CastleMask[7] &= ~WK; CastleMask[4] &= ~(WK | WQ);
    CastleMask[56] &= ~BQ; CastleMask[63] &= ~BK; CastleMask[60] &= ~(BK | BQ);
    castleMaskInit = true;
}

std::string sq_to_str(int sq) {
    std::string s;
    s += char('a' + file_of(sq));
    s += char('1' + rank_of(sq));
    return s;
}

std::string move_to_uci(Move m) {
    if (m == NO_MOVE) return "0000";
    std::string s = sq_to_str(move_from(m)) + sq_to_str(move_to(m));
    if (is_promo(m)) s += "nbrq"[promo_type(m) - KNIGHT];
    return s;
}

void Position::put_piece(int pc, int sq) {
    U64 b = sq_bb(sq);
    pieces[pc] |= b; byColor[color_of(pc)] |= b; occupied |= b; board[sq] = pc;
}
void Position::remove_piece(int sq) {
    int pc = board[sq]; U64 b = sq_bb(sq);
    pieces[pc] ^= b; byColor[color_of(pc)] ^= b; occupied ^= b; board[sq] = NO_PIECE;
}
void Position::move_piece(int from, int to) {
    int pc = board[from]; U64 b = sq_bb(from) | sq_bb(to);
    pieces[pc] ^= b; byColor[color_of(pc)] ^= b; occupied ^= b;
    board[to] = pc; board[from] = NO_PIECE;
}

U64 Position::compute_key() const {
    U64 k = 0;
    for (int sq = 0; sq < 64; sq++)
        if (board[sq] != NO_PIECE) k ^= Zobrist::psq[board[sq]][sq];
    k ^= Zobrist::castle[st().castle];
    if (st().ep != NO_SQ) k ^= Zobrist::ep[file_of(st().ep)];
    if (stm == BLACK) k ^= Zobrist::side;
    return k;
}

U64 Position::compute_pawn_key() const {
    U64 k = 0;
    for (int sq = 0; sq < 64; sq++)
        if (board[sq] != NO_PIECE && type_of(board[sq]) == PAWN) k ^= Zobrist::psq[board[sq]][sq];
    return k;
}

bool Position::set_fen(const std::string& fen) {
    if (!castleMaskInit) init_castle_mask();
    for (int i = 0; i < 12; i++) pieces[i] = 0;
    byColor[0] = byColor[1] = occupied = 0;
    for (int i = 0; i < 64; i++) board[i] = NO_PIECE;
    states.clear();
    states.reserve(1024);
    states.push_back(StateInfo{});
    StateInfo& s = states.back();

    std::istringstream ss(fen);
    std::string placement, side, castling, ep;
    int r50 = 0, fullmove = 1;
    ss >> placement >> side >> castling >> ep;
    if (!(ss >> r50)) r50 = 0;
    if (!(ss >> fullmove)) fullmove = 1;

    int sq = 56;
    for (char c : placement) {
        if (c == '/') sq -= 16;
        else if (c >= '1' && c <= '8') sq += c - '0';
        else {
            const char* p = strchr(PieceChars, c);
            if (!p || sq < 0 || sq > 63) return false;
            put_piece(int(p - PieceChars), sq++);
        }
    }
    stm = (side == "b") ? BLACK : WHITE;
    s.castle = 0;
    for (char c : castling) {
        if (c == 'K') s.castle |= WK;
        else if (c == 'Q') s.castle |= WQ;
        else if (c == 'k') s.castle |= BK;
        else if (c == 'q') s.castle |= BQ;
    }
    s.ep = NO_SQ;
    if (ep.size() == 2 && ep[0] >= 'a' && ep[0] <= 'h') {
        int e = make_sq(ep[0] - 'a', ep[1] - '1');
        // only keep ep square if a capture is actually possible (keeps hashes canonical)
        if (PawnAttacks[stm ^ 1][e] & bb(stm, PAWN)) s.ep = e;
    }
    s.rule50 = r50;
    s.pliesFromNull = 0;
    s.captured = NO_PIECE;
    s.moved = NO_PIECE;
    s.move = NO_MOVE;
    s.accValid = 0;
    gamePly = 2 * (fullmove - 1) + (stm == BLACK);
    s.key = compute_key();
    s.pawnKey = compute_pawn_key();
    s.nonPawnKey[0] = s.nonPawnKey[1] = 0;
    for (int q = 0; q < 64; q++)
        if (board[q] != NO_PIECE && type_of(board[q]) != PAWN) s.nonPawnKey[color_of(board[q])] ^= Zobrist::psq[board[q]][q];
    s.checkers = compute_checkers();
    return true;
}

std::string Position::fen() const {
    std::string f;
    for (int r = 7; r >= 0; r--) {
        int empty = 0;
        for (int fl = 0; fl < 8; fl++) {
            int pc = board[make_sq(fl, r)];
            if (pc == NO_PIECE) { empty++; continue; }
            if (empty) { f += char('0' + empty); empty = 0; }
            f += PieceChars[pc];
        }
        if (empty) f += char('0' + empty);
        if (r) f += '/';
    }
    f += stm == WHITE ? " w " : " b ";
    std::string c;
    if (st().castle & WK) c += 'K';
    if (st().castle & WQ) c += 'Q';
    if (st().castle & BK) c += 'k';
    if (st().castle & BQ) c += 'q';
    f += c.empty() ? "-" : c;
    f += " ";
    f += st().ep == NO_SQ ? "-" : sq_to_str(st().ep);
    f += " " + std::to_string(st().rule50) + " " + std::to_string(gamePly / 2 + 1);
    return f;
}

U64 Position::attackers_to(int sq, U64 occ) const {
    return (PawnAttacks[BLACK][sq] & pieces[make_piece(WHITE, PAWN)]) |
           (PawnAttacks[WHITE][sq] & pieces[make_piece(BLACK, PAWN)]) |
           (KnightAttacks[sq] & type_bb(KNIGHT)) |
           (bishop_attacks(sq, occ) & (type_bb(BISHOP) | type_bb(QUEEN))) |
           (rook_attacks(sq, occ) & (type_bb(ROOK) | type_bb(QUEEN))) |
           (KingAttacks[sq] & type_bb(KING));
}

bool Position::attacked(int sq, int c) const {
    if (PawnAttacks[c ^ 1][sq] & bb(c, PAWN)) return true;
    if (KnightAttacks[sq] & bb(c, KNIGHT)) return true;
    if (KingAttacks[sq] & bb(c, KING)) return true;
    U64 bq = bb(c, BISHOP) | bb(c, QUEEN);
    if (bq && (bishop_attacks(sq, occupied) & bq)) return true;
    U64 rq = bb(c, ROOK) | bb(c, QUEEN);
    if (rq && (rook_attacks(sq, occupied) & rq)) return true;
    return false;
}

U64 Position::compute_checkers() const {
    return attackers_to(king_sq(stm), occupied) & byColor[stm ^ 1];
}

bool Position::make_move(Move m) {
    const int us = stm, them = us ^ 1;
    const int from = move_from(m), to = move_to(m), flag = move_flag(m);
    const int pc = board[from];

    states.push_back(states.back());
    StateInfo& s = states.back();
    s.move = m;
    s.accValid = 0;
    s.moved = pc;
    s.captured = NO_PIECE;
    s.rule50++;
    s.pliesFromNull++;
    U64 key = s.key ^ Zobrist::side;
    if (s.ep != NO_SQ) { key ^= Zobrist::ep[file_of(s.ep)]; s.ep = NO_SQ; }

    if (flag == EP_CAPTURE) {
        int capSq = to + (us == WHITE ? -8 : 8);
        s.captured = board[capSq];
        key ^= Zobrist::psq[s.captured][capSq];
        s.pawnKey ^= Zobrist::psq[s.captured][capSq];
        remove_piece(capSq);
        s.rule50 = 0;
    } else if (is_capture(m)) {
        s.captured = board[to];
        key ^= Zobrist::psq[s.captured][to];
        if (type_of(s.captured) == PAWN) s.pawnKey ^= Zobrist::psq[s.captured][to];
        else s.nonPawnKey[them] ^= Zobrist::psq[s.captured][to];
        remove_piece(to);
        s.rule50 = 0;
    }

    move_piece(from, to);
    key ^= Zobrist::psq[pc][from] ^ Zobrist::psq[pc][to];
    if (type_of(pc) != PAWN) s.nonPawnKey[us] ^= Zobrist::psq[pc][from] ^ Zobrist::psq[pc][to];

    if (type_of(pc) == PAWN) {
        s.rule50 = 0;
        s.pawnKey ^= Zobrist::psq[pc][from];
        if (is_promo(m)) {
            int np = make_piece(us, promo_type(m));
            remove_piece(to);
            put_piece(np, to);
            key ^= Zobrist::psq[pc][to] ^ Zobrist::psq[np][to];
            s.nonPawnKey[us] ^= Zobrist::psq[np][to];
        } else {
            s.pawnKey ^= Zobrist::psq[pc][to];
            if (flag == DOUBLE_PUSH) {
                int epSq = to + (us == WHITE ? -8 : 8);
                if (PawnAttacks[us][epSq] & bb(them, PAWN)) {
                    s.ep = epSq;
                    key ^= Zobrist::ep[file_of(epSq)];
                }
            }
        }
    } else if (flag == KING_CASTLE || flag == QUEEN_CASTLE) {
        int rf, rt;
        if (flag == KING_CASTLE) { rf = to + 1; rt = to - 1; }
        else { rf = to - 2; rt = to + 1; }
        int rook = board[rf];
        move_piece(rf, rt);
        key ^= Zobrist::psq[rook][rf] ^ Zobrist::psq[rook][rt];
        s.nonPawnKey[us] ^= Zobrist::psq[rook][rf] ^ Zobrist::psq[rook][rt];
    }

    int oldCastle = s.castle;
    s.castle &= CastleMask[from] & CastleMask[to];
    if (oldCastle != s.castle) key ^= Zobrist::castle[oldCastle] ^ Zobrist::castle[s.castle];

    s.key = key;
    stm = them;
    gamePly++;

    // legality: own king must not be attacked
    if (attacked(king_sq(us), them)) {
        unmake_move();
        return false;
    }
    s.checkers = compute_checkers();
    return true;
}

void Position::unmake_move() {
    const StateInfo& s = states.back();
    const Move m = s.move;
    const int from = move_from(m), to = move_to(m), flag = move_flag(m);
    stm ^= 1;
    gamePly--;
    const int us = stm;

    if (is_promo(m)) {
        remove_piece(to);
        put_piece(make_piece(us, PAWN), to);
    }
    move_piece(to, from);
    if (flag == KING_CASTLE || flag == QUEEN_CASTLE) {
        int rf, rt;
        if (flag == KING_CASTLE) { rf = to + 1; rt = to - 1; }
        else { rf = to - 2; rt = to + 1; }
        move_piece(rt, rf);
    }
    if (s.captured != NO_PIECE) {
        int capSq = (flag == EP_CAPTURE) ? to + (us == WHITE ? -8 : 8) : to;
        put_piece(s.captured, capSq);
    }
    states.pop_back();
}

void Position::make_null() {
    states.push_back(states.back());
    StateInfo& s = states.back();
    s.move = NULL_MOVE;
    s.accValid = 0;
    s.moved = NO_PIECE;
    s.captured = NO_PIECE;
    s.rule50++;
    s.pliesFromNull = 0;
    s.key ^= Zobrist::side;
    if (s.ep != NO_SQ) { s.key ^= Zobrist::ep[file_of(s.ep)]; s.ep = NO_SQ; }
    stm ^= 1;
    gamePly++;
    s.checkers = 0;
}

void Position::unmake_null() {
    states.pop_back();
    stm ^= 1;
    gamePly--;
}

bool Position::is_pseudo_legal(Move m) const {
    if (m == NO_MOVE || m == NULL_MOVE) return false;
    const int us = stm, them = us ^ 1;
    const int from = move_from(m), to = move_to(m), flag = move_flag(m);
    const int pc = board[from];
    if (pc == NO_PIECE || color_of(pc) != us) return false;
    if (byColor[us] & sq_bb(to)) return false;
    const int pt = type_of(pc);
    const int target = board[to];

    if (flag == KING_CASTLE || flag == QUEEN_CASTLE) {
        if (pt != KING || in_check()) return false;
        int ksq = us == WHITE ? 4 : 60;
        if (from != ksq) return false;
        if (flag == KING_CASTLE) {
            if (!(st().castle & (us == WHITE ? WK : BK)) || to != ksq + 2) return false;
            if (occupied & (sq_bb(ksq + 1) | sq_bb(ksq + 2))) return false;
            if (board[ksq + 3] != make_piece(us, ROOK)) return false;
            return !attacked(ksq + 1, them) && !attacked(ksq + 2, them);
        } else {
            if (!(st().castle & (us == WHITE ? WQ : BQ)) || to != ksq - 2) return false;
            if (occupied & (sq_bb(ksq - 1) | sq_bb(ksq - 2) | sq_bb(ksq - 3))) return false;
            if (board[ksq - 4] != make_piece(us, ROOK)) return false;
            return !attacked(ksq - 1, them) && !attacked(ksq - 2, them);
        }
    }

    if (pt == PAWN) {
        int lastRank = us == WHITE ? 7 : 0;
        bool promoRank = rank_of(to) == lastRank;
        if (promoRank != is_promo(m)) return false;
        int fwd = us == WHITE ? 8 : -8;
        if (flag == EP_CAPTURE) return to == st().ep && (PawnAttacks[us][from] & sq_bb(to));
        if (is_capture(m)) return target != NO_PIECE && color_of(target) == them && (PawnAttacks[us][from] & sq_bb(to));
        if (target != NO_PIECE) return false;
        if (flag == DOUBLE_PUSH) {
            int startRank = us == WHITE ? 1 : 6;
            return rank_of(from) == startRank && to == from + 2 * fwd && board[from + fwd] == NO_PIECE;
        }
        return to == from + fwd && (flag == QUIET || is_promo(m));
    }

    if (flag != QUIET && flag != CAPTURE) return false;
    if (flag == CAPTURE) { if (target == NO_PIECE) return false; }
    else if (target != NO_PIECE) return false;
    return (piece_attacks(pt, from, occupied) & sq_bb(to)) != 0;
}

// cheap check detection (direct checks + discovered checks by sliders)
bool Position::gives_check_approx(Move m) const {
    const int us = stm, them = us ^ 1;
    const int from = move_from(m), to = move_to(m);
    int pt = is_promo(m) ? promo_type(m) : type_of(board[from]);
    int ksq = king_sq(them);
    U64 occ = (occupied ^ sq_bb(from)) | sq_bb(to);
    if (move_flag(m) == EP_CAPTURE) occ ^= sq_bb(to + (us == WHITE ? -8 : 8));
    if (pt == PAWN) { if (PawnAttacks[us][to] & sq_bb(ksq)) return true; }
    else if (pt != KING && (piece_attacks(pt, to, occ) & sq_bb(ksq))) return true;
    // discovered
    U64 bq = (bb(us, BISHOP) | bb(us, QUEEN)) & ~sq_bb(from);
    U64 rq = (bb(us, ROOK) | bb(us, QUEEN)) & ~sq_bb(from);
    if ((bishop_attacks(ksq, occ) & bq) || (rook_attacks(ksq, occ) & rq)) return true;
    if (is_castle(m)) {
        int rt = move_flag(m) == KING_CASTLE ? to - 1 : to + 1;
        if (rook_attacks(rt, occ) & sq_bb(ksq)) return true;
    }
    return false;
}

bool Position::is_repetition(int ply) const {
    const StateInfo& cur = st();
    int n = (int)states.size() - 1;
    int maxBack = std::min(cur.rule50, cur.pliesFromNull);
    int count = 0;
    for (int i = 4; i <= maxBack; i += 2) {
        if (states[n - i].key == cur.key) {
            // a repetition inside the search tree counts once; otherwise need a third occurrence
            if (i < ply) return true;
            if (++count == 2) return true;
        }
    }
    return false;
}

bool Position::insufficient_material() const {
    if (type_bb(PAWN) | type_bb(ROOK) | type_bb(QUEEN)) return false;
    int minors = popcount(type_bb(KNIGHT) | type_bb(BISHOP));
    return minors <= 1;
}

bool Position::is_draw(int ply) const {
    if (st().rule50 >= 100) {
        if (!in_check()) return true;
        // checkmate takes precedence over the 50 move rule; let the search find it
    }
    return insufficient_material() || is_repetition(ply);
}

bool Position::non_pawn_material(int c) const {
    return (bb(c, KNIGHT) | bb(c, BISHOP) | bb(c, ROOK) | bb(c, QUEEN)) != 0;
}

// Static exchange evaluation: is the exchange on move_to(m) worth at least threshold?
bool Position::see_ge(Move m, int threshold) const {
    if (is_castle(m) || is_promo(m) || move_flag(m) == EP_CAPTURE) return 0 >= threshold;
    int from = move_from(m), to = move_to(m);
    int swap = (board[to] == NO_PIECE ? 0 : SeeValue[type_of(board[to])]) - threshold;
    if (swap < 0) return false;
    swap = SeeValue[type_of(board[from])] - swap;
    if (swap <= 0) return true;

    U64 occ = occupied ^ sq_bb(from) ^ sq_bb(to);
    int side = stm;
    U64 attackers = attackers_to(to, occ);
    U64 bishops = type_bb(BISHOP) | type_bb(QUEEN);
    U64 rooks = type_bb(ROOK) | type_bb(QUEEN);
    int res = 1;
    while (true) {
        side ^= 1;
        attackers &= occ;
        U64 my = attackers & byColor[side];
        if (!my) break;
        res ^= 1;
        U64 b;
        if ((b = my & pieces[make_piece(side, PAWN)])) {
            if ((swap = SeeValue[PAWN] - swap) < res) break;
            occ ^= sq_bb(lsb(b));
            attackers |= bishop_attacks(to, occ) & bishops;
        } else if ((b = my & pieces[make_piece(side, KNIGHT)])) {
            if ((swap = SeeValue[KNIGHT] - swap) < res) break;
            occ ^= sq_bb(lsb(b));
        } else if ((b = my & pieces[make_piece(side, BISHOP)])) {
            if ((swap = SeeValue[BISHOP] - swap) < res) break;
            occ ^= sq_bb(lsb(b));
            attackers |= bishop_attacks(to, occ) & bishops;
        } else if ((b = my & pieces[make_piece(side, ROOK)])) {
            if ((swap = SeeValue[ROOK] - swap) < res) break;
            occ ^= sq_bb(lsb(b));
            attackers |= rook_attacks(to, occ) & rooks;
        } else if ((b = my & pieces[make_piece(side, QUEEN)])) {
            if ((swap = SeeValue[QUEEN] - swap) < res) break;
            occ ^= sq_bb(lsb(b));
            attackers |= (bishop_attacks(to, occ) & bishops) | (rook_attacks(to, occ) & rooks);
        } else { // king
            return (attackers & ~byColor[side]) ? res ^ 1 : res;
        }
    }
    return res != 0;
}

int Position::see_value(Move m) const {
    // coarse: victim - attacker, used only for ordering ties
    int victim = board[move_to(m)] == NO_PIECE ? 0 : SeeValue[type_of(board[move_to(m)])];
    return victim - SeeValue[type_of(board[move_from(m)])];
}

void Position::print() const {
    for (int r = 7; r >= 0; r--) {
        std::cout << " " << (r + 1) << "  ";
        for (int f = 0; f < 8; f++) {
            int pc = board[make_sq(f, r)];
            std::cout << (pc == NO_PIECE ? '.' : PieceChars[pc]) << ' ';
        }
        std::cout << "\n";
    }
    std::cout << "\n    a b c d e f g h\n\nFen: " << fen() << "\nKey: " << std::hex << key() << std::dec << "\n";
}
