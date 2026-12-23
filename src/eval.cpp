// Komi - eval.cpp : hand-crafted evaluation
#include "eval.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

#include "nnue.h"

using namespace EvalIdx;

static const int PhaseInc[6] = {0, 1, 1, 2, 4, 0};

static int Distance[64][64];

void init_eval() {
    for (int a = 0; a < 64; a++)
        for (int b = 0; b < 64; b++)
            Distance[a][b] = std::max(std::abs(file_of(a) - file_of(b)), std::abs(rank_of(a) - rank_of(b)));
}

namespace {

struct EvalCtx {
    const Position& pos;
    EvalTrace* tr;
    S score[2];
    U64 attacked[2];        // all squares attacked by a side
    U64 attackedBy[2][6];   // by piece type
    U64 attacked2[2];       // attacked at least twice
    U64 kingZone[2];
    int kingAttackers[2];   // number of pieces of side c attacking enemy king zone
    U64 mobilityArea[2];
    EvalCtx(const Position& p, EvalTrace* t) : pos(p), tr(t) {
        score[0] = score[1] = S();
        for (int c = 0; c < 2; c++) {
            attacked[c] = attacked2[c] = 0;
            kingAttackers[c] = 0;
            for (int i = 0; i < 6; i++) attackedBy[c][i] = 0;
        }
    }
    inline void add(int c, int idx, int count = 1) {
        score[c] += EvalParams[idx] * count;
        if (tr) tr->coef[idx][c] += count;
    }
    inline void add_attacks(int c, int pt, U64 att) {
        attacked2[c] |= attacked[c] & att;
        attacked[c] |= att;
        attackedBy[c][pt] |= att;
    }
};

void eval_pawns(EvalCtx& e, int c) {
    const Position& pos = e.pos;
    const int them = c ^ 1;
    U64 ours = pos.bb(c, PAWN), theirs = pos.bb(them, PAWN);
    U64 b = ours;
    while (b) {
        int sq = pop_lsb(b);
        int f = file_of(sq), rr = relative_rank(c, sq);
        U64 adj = AdjacentFiles[f];
        bool isolated = !(ours & adj);
        bool doubled = (ForwardFile[c][sq] & ours) != 0;
        bool supported = (PawnAttacks[them][sq] & ours) != 0;
        bool phalanx = (ours & adj & rank_bb(rank_of(sq))) != 0;
        if (isolated) e.add(c, ISOLATED);
        if (doubled) e.add(c, DOUBLED);
        if (supported) e.add(c, SUPPORTED + rr);
        if (phalanx) e.add(c, PHALANX + rr);
        // backward: no friendly pawns behind/adjacent able to support, and stop square controlled by enemy pawn
        if (!isolated && !supported && !phalanx) {
            int stop = sq + (c == WHITE ? 8 : -8);
            U64 behind = PassedMask[them][sq + (c == WHITE ? 8 : -8)] & adj;
            if (!(ours & behind) && (PawnAttacks[c][stop] & theirs)) e.add(c, BACKWARD);
        }
        if (!(PassedMask[c][sq] & theirs) && !doubled) {
            e.add(c, PASSED + rr);
            int stop = sq + (c == WHITE ? 8 : -8);
            if (pos.board[stop] == NO_PIECE) e.add(c, PASSED_FREE + rr);
            e.add(c, PASSED_OUR_KDIST + rr, Distance[stop][pos.king_sq(c)]);
            e.add(c, PASSED_THEIR_KDIST + rr, Distance[stop][pos.king_sq(them)]);
        }
    }
}

void eval_pieces(EvalCtx& e, int c) {
    const Position& pos = e.pos;
    const int them = c ^ 1;
    const U64 occ = pos.occupied;
    const U64 ourPawns = pos.bb(c, PAWN), theirPawns = pos.bb(them, PAWN);
    const int theirKing = pos.king_sq(them);
    const U64 enemyPawnAtt = e.attackedBy[them][PAWN];
    // outpost squares: ranks 4-6 (relative), cannot be attacked by enemy pawns, supported by own pawn
    U64 outpostRanks = c == WHITE ? (rank_bb(3) | rank_bb(4) | rank_bb(5)) : (rank_bb(2) | rank_bb(3) | rank_bb(4));

    for (int pt = KNIGHT; pt <= QUEEN; pt++) {
        U64 pcs = pos.bb(c, pt);
        while (pcs) {
            int sq = pop_lsb(pcs);
            U64 att;
            if (pt == BISHOP) att = bishop_attacks(sq, occ ^ pos.bb(c, QUEEN));
            else if (pt == ROOK) att = rook_attacks(sq, occ ^ pos.bb(c, QUEEN) ^ pos.bb(c, ROOK));
            else if (pt == QUEEN) att = queen_attacks(sq, occ);
            else att = KnightAttacks[sq];
            e.add_attacks(c, pt, att);

            int mob = popcount(att & e.mobilityArea[c]);
            static const int MobBase[6] = {0, MOB_N, MOB_B, MOB_R, MOB_Q, 0};
            e.add(c, MobBase[pt] + mob);

            if (att & e.kingZone[them]) {
                e.kingAttackers[c]++;
                static const int KAtt[6] = {0, KATT_N, KATT_B, KATT_R, KATT_Q, 0};
                e.add(c, KAtt[pt], popcount(att & e.kingZone[them]));
            }

            if (pt == KNIGHT || pt == BISHOP) {
                U64 sqb = sq_bb(sq);
                if ((sqb & outpostRanks) && !(PassedMask[c][sq] & AdjacentFiles[file_of(sq)] & theirPawns) &&
                    (PawnAttacks[them][sq] & ourPawns))
                    e.add(c, pt == KNIGHT ? KNIGHT_OUTPOST : BISHOP_OUTPOST);
            }
            if (pt == ROOK) {
                U64 f = file_bb(file_of(sq));
                if (!(f & ourPawns)) e.add(c, (f & theirPawns) ? ROOK_SEMI : ROOK_OPEN);
            }
        }
    }
    (void)theirKing;
    (void)enemyPawnAtt;
}

void eval_king(EvalCtx& e, int c) {
    const Position& pos = e.pos;
    const int them = c ^ 1;
    const int ksq = pos.king_sq(c);
    const U64 ourPawns = pos.bb(c, PAWN);
    // pawn shield (only relevant when king is on its back ranks)
    if (relative_rank(c, ksq) <= 1) {
        int kf = std::clamp(file_of(ksq), 1, 6);
        for (int f = kf - 1; f <= kf + 1; f++) {
            U64 fp = ourPawns & file_bb(f);
            int r1 = rank_of(ksq) + (c == WHITE ? 1 : -1);
            int r2 = rank_of(ksq) + (c == WHITE ? 2 : -2);
            if (r1 >= 0 && r1 < 8 && (fp & rank_bb(r1))) e.add(c, SHIELD1);
            else if (r2 >= 0 && r2 < 8 && (fp & rank_bb(r2))) e.add(c, SHIELD2);
            if (!(pos.type_bb(PAWN) & file_bb(f))) e.add(c, KING_OPEN_FILE);
        }
    }
    // safe checks by the enemy
    const U64 occ = pos.occupied;
    U64 safe = ~pos.byColor[them] & (~e.attacked[c] | (e.attacked2[them] & ~e.attacked2[c] & ~e.attackedBy[c][PAWN]));
    safe &= ~e.attackedBy[c][PAWN];
    U64 rookChecks = rook_attacks(ksq, occ) & safe;
    U64 bishopChecks = bishop_attacks(ksq, occ) & safe;
    U64 knightChecks = KnightAttacks[ksq] & safe;
    int n;
    if ((n = popcount(knightChecks & e.attackedBy[them][KNIGHT]))) e.add(them, CHECK_N, n);
    if ((n = popcount(bishopChecks & e.attackedBy[them][BISHOP]))) e.add(them, CHECK_B, n);
    if ((n = popcount(rookChecks & e.attackedBy[them][ROOK]))) e.add(them, CHECK_R, n);
    if ((n = popcount((rookChecks | bishopChecks) & e.attackedBy[them][QUEEN]))) e.add(them, CHECK_Q, n);
    int a = std::min(e.kingAttackers[them], 4);
    if (a > 1 && pos.bb(them, QUEEN)) e.add(them, KING_ATTACKERS, a * a);
}

void eval_threats_passers(EvalCtx& e, int c) {
    const Position& pos = e.pos;
    const int them = c ^ 1;
    // threats by c against them
    U64 nonPawnEnemies = pos.byColor[them] & ~pos.type_bb(PAWN) & ~pos.type_bb(KING);
    int n = popcount(e.attackedBy[c][PAWN] & nonPawnEnemies);
    if (n) e.add(c, THREAT_PAWN, n);
    U64 minorAtt = e.attackedBy[c][KNIGHT] | e.attackedBy[c][BISHOP];
    U64 rookAtt = e.attackedBy[c][ROOK];
    U64 targets = pos.byColor[them] & ~pos.type_bb(KING);
    U64 defended = e.attacked[them];
    for (int pt = PAWN; pt <= QUEEN; pt++) {
        U64 vict = pos.bb(them, pt);
        // pawns only count as targets when undefended
        if (pt == PAWN) vict &= ~defended;
        if ((n = popcount(minorAtt & vict))) e.add(c, THREAT_MINOR + pt, n);
        if ((n = popcount(rookAtt & vict))) e.add(c, THREAT_ROOK + pt, n);
    }
    U64 hanging = targets & ~defended & e.attacked[c];
    if ((n = popcount(hanging))) e.add(c, HANGING, n);

    // passed pawn path safety (needs full attack maps)
    U64 b = pos.bb(c, PAWN);
    while (b) {
        int sq = pop_lsb(b);
        if ((PassedMask[c][sq] & pos.bb(them, PAWN)) || (ForwardFile[c][sq] & pos.bb(c, PAWN))) continue;
        if (!(ForwardFile[c][sq] & (e.attacked[them] | pos.byColor[them])))
            e.add(c, PASSED_SAFE + relative_rank(c, sq));
    }
}

int endgame_scale(const Position& pos, int strong) {
    // returns scale /64 for the endgame score of the stronger side
    int weak = strong ^ 1;
    U64 sp = pos.bb(strong, PAWN);
    int npmStrong = 3 * popcount(pos.bb(strong, KNIGHT) | pos.bb(strong, BISHOP)) + 5 * popcount(pos.bb(strong, ROOK)) + 9 * popcount(pos.bb(strong, QUEEN));
    int npmWeak = 3 * popcount(pos.bb(weak, KNIGHT) | pos.bb(weak, BISHOP)) + 5 * popcount(pos.bb(weak, ROOK)) + 9 * popcount(pos.bb(weak, QUEEN));
    if (!sp && npmStrong - npmWeak <= 3) return npmStrong < 5 ? 0 : 16; // can't win without pawns
    // opposite coloured bishops
    U64 bw = pos.bb(WHITE, BISHOP), bbk = pos.bb(BLACK, BISHOP);
    const U64 DARK = 0xAA55AA55AA55AA55ULL;
    if (popcount(bw) == 1 && popcount(bbk) == 1 && ((bw & DARK) != 0) != ((bbk & DARK) != 0)) {
        bool onlyBishops = !(pos.type_bb(KNIGHT) | pos.type_bb(ROOK) | pos.type_bb(QUEEN));
        return onlyBishops ? 22 : 46;
    }
    return 64;
}

} // namespace

int evaluate_hce(const Position& pos, EvalTrace* tr) {
    EvalCtx e(pos, tr);
    if (tr) {
        for (int i = 0; i < COUNT; i++) tr->coef[i][0] = tr->coef[i][1] = 0;
    }
    int phase = 0;
    // material + PST
    for (int sq = 0; sq < 64; sq++) {
        int pc = pos.board[sq];
        if (pc == NO_PIECE) continue;
        int c = color_of(pc), pt = type_of(pc);
        phase += PhaseInc[pt];
        if (pt != KING) e.add(c, MATERIAL + pt);
        e.add(c, PST + pt * 64 + (c == WHITE ? sq : flip_sq(sq)));
    }
    phase = std::min(phase, 24);

    for (int c = 0; c < 2; c++) {
        int them = c ^ 1;
        int ksq = pos.king_sq(c);
        e.add_attacks(c, PAWN, pawn_attacks_bb(c, pos.bb(c, PAWN)));
        e.add_attacks(c, KING, KingAttacks[ksq]);
        e.kingZone[c] = KingAttacks[ksq] | sq_bb(ksq);
        e.kingZone[c] |= c == WHITE ? shift_north(e.kingZone[c]) : shift_south(e.kingZone[c]);
        (void)them;
    }
    for (int c = 0; c < 2; c++) {
        int them = c ^ 1;
        U64 blockedPawns = pos.bb(c, PAWN) & pawn_push(them, pos.occupied);
        e.mobilityArea[c] = ~(e.attackedBy[them][PAWN] | blockedPawns | pos.bb(c, KING));
    }
    for (int c = 0; c < 2; c++) eval_pawns(e, c);
    for (int c = 0; c < 2; c++) eval_pieces(e, c);
    for (int c = 0; c < 2; c++) eval_king(e, c);
    for (int c = 0; c < 2; c++) eval_threats_passers(e, c);
    for (int c = 0; c < 2; c++)
        if (popcount(pos.bb(c, BISHOP)) >= 2) e.add(c, BISHOP_PAIR);
    e.add(pos.stm, TEMPO);

    S total = e.score[WHITE] - e.score[BLACK];
    int strong = total.eg >= 0 ? WHITE : BLACK;
    int scale = endgame_scale(pos, strong);
    if (tr) { tr->phase = phase; tr->scale = scale; }
    int v = (total.mg * phase + total.eg * (24 - phase) * scale / 64) / 24;
    if (tr) return v;
    return pos.stm == WHITE ? v : -v;
}

int evaluate(const Position& pos) {
    int v;
    if (NNUE::enabled()) v = NNUE::evaluate(pos);
    else v = evaluate_hce(pos);
    // damp towards zero as the 50-move counter grows
    v = v * (200 - pos.st().rule50) / 200;
    return std::clamp(v, -MATE_IN_MAX + 1, MATE_IN_MAX - 1);
}

void print_params_header(const double* mg, const double* eg) {
    printf("// Generated by tools/tuner.cpp\n#include \"eval.h\"\n\nS EvalParams[EvalIdx::COUNT] = {\n");
    for (int i = 0; i < COUNT; i++) {
        printf("S(%d, %d),", (int)(mg[i] + (mg[i] >= 0 ? 0.5 : -0.5)), (int)(eg[i] + (eg[i] >= 0 ? 0.5 : -0.5)));
        if (i % 8 == 7) printf("\n");
    }
    printf("\n};\n");
}
