// Komi - search.cpp : PVS alpha-beta with modern pruning, Lazy SMP
#include "search.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <memory>
#include <sstream>

#include "eval.h"
#include "tt.h"
#include "tune.h"

#ifdef X_THREAT
#define HIST(stm, thr, f, t_) history[stm][((thr) >> (f)) & 1][((thr) >> (t_)) & 1][f][t_]
static U64 threats_of(const Position& pos, int them) {
    U64 occ = pos.occupied, b = pawn_attacks_bb(them, pos.bb(them, PAWN));
    for (int pt = KNIGHT; pt <= KING; pt++)
        for (U64 x = pos.bb(them, pt); x;) b |= piece_attacks(pt, pop_lsb(x), occ);
    return b;
}
#else
#define HIST(stm, thr, f, t_) history[stm][f][t_]
#endif

#ifdef KC_TUNE
std::vector<Tunable*>& tunables() { static std::vector<Tunable*> v; return v; }
#endif

using Clock = std::chrono::steady_clock;

namespace Search {
std::atomic<bool> stopFlag{false};
int moveOverhead = 30;
}

namespace {

std::vector<std::unique_ptr<SearchThread>> threads;
int numThreads = 1;

SearchLimits limits;
Clock::time_point startTime;
int64_t softTime = 0, hardTime = 0;
bool useTime = false;
bool printInfo = true;

int Reductions[64][64];

inline int64_t elapsed_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - startTime).count();
}

uint64_t total_nodes() {
    uint64_t n = 0;
    for (auto& t : threads) n += t->nodes;
    return n;
}

inline void check_time(SearchThread& t) {
    if (t.id != 0 || (t.nodes & 1023)) return;
    if (limits.nodes && total_nodes() >= limits.nodes) Search::stopFlag = true;
    if (useTime && elapsed_ms() >= hardTime) Search::stopFlag = true;
}

constexpr int CORR_GRAIN = 256, CORR_WSCALE = 256, CORR_MAX = CORR_GRAIN * 32;

#ifdef X_CORR
// index of the last two moves for the continuation correction, or -1
inline int cont_corr_index(const Position& pos) {
    int n = (int)pos.states.size() - 1;
    if (n < 2) return -1;
    const StateInfo &a = pos.states[n], &b = pos.states[n - 1];
    if (a.move == NO_MOVE || a.move == NULL_MOVE || b.move == NO_MOVE || b.move == NULL_MOVE) return -1;
    return (a.moved * 64 + move_to(a.move)) * 768 + b.moved * 64 + move_to(b.move);
}
#endif

inline int corrected_eval(const SearchThread& t, int raw) {
    const Position& pos = t.pos;
    int c = t.corrHist[pos.stm][pos.st().pawnKey & 16383];
#ifdef X_CORR
    const StateInfo& st = pos.st();
    c += (t.npCorrHist[pos.stm][WHITE][st.nonPawnKey[WHITE] & 16383] + t.npCorrHist[pos.stm][BLACK][st.nonPawnKey[BLACK] & 16383]) * 5 / 8;
    int ci = cont_corr_index(pos);
    if (ci >= 0) c += t.contCorr[pos.stm][ci] * 5 / 8;
#endif
    return std::clamp(raw + c / CORR_GRAIN, -MATE_IN_MAX + 1, MATE_IN_MAX - 1);
}

inline void update_corr(SearchThread& t, int raw, int best, int depth) {
    const StateInfo& st = t.pos.st();
    int stm = t.pos.stm;
    int target = (best - raw) * CORR_GRAIN;
    int w = std::min(depth + 1, 16);
    auto upd = [&](int& e) { e = std::clamp((e * (CORR_WSCALE - w) + target * w) / CORR_WSCALE, -CORR_MAX, CORR_MAX); };
    upd(t.corrHist[stm][st.pawnKey & 16383]);
#ifdef X_CORR
    upd(t.npCorrHist[stm][WHITE][st.nonPawnKey[WHITE] & 16383]);
    upd(t.npCorrHist[stm][BLACK][st.nonPawnKey[BLACK] & 16383]);
    int ci = cont_corr_index(t.pos);
    if (ci >= 0) upd(t.contCorr[stm][ci]);
#endif
    // non-pawn keyed correction (npCorrHist) tested neutral: +6 +/- 29 Elo in 220 games, not used
}

inline int stat_bonus(int d) { return std::min(P(BonusMul) * (d * d + 2 * d + 1), P(BonusMax)); }

inline void update_stat(int16_t& e, int bonus) {
    bonus = std::clamp(bonus, -16000, 16000);
    e += int16_t(bonus - int(e) * std::abs(bonus) / 16384);
}

std::string score_str(int s) {
    if (s >= MATE_IN_MAX) return "mate " + std::to_string((MATE - s + 1) / 2);
    if (s <= -MATE_IN_MAX) return "mate " + std::to_string(-(MATE + s) / 2);
    return "cp " + std::to_string(s);
}

// ------------------------------------------------------------------ move picker
enum Stage {
    ST_TT, ST_GEN_NOISY, ST_GOOD_NOISY, ST_KILLER1, ST_KILLER2, ST_COUNTER, ST_GEN_QUIET, ST_QUIET, ST_BAD_NOISY, ST_DONE,
    QS_TT, QS_GEN, QS_NOISY
};

struct MovePicker {
    SearchThread& t;
    const Position& pos;
    StackEntry* ss;
    Move ttMove, killer1, killer2, counter;
    int stage;
    MoveList list;
    int idx = 0;
    Move bad[MAX_MOVES];
    int badCount = 0, badIdx = 0;

    MovePicker(SearchThread& th, Move tt, StackEntry* s, bool qs)
        : t(th), pos(th.pos), ss(s) {
        ttMove = (tt != NO_MOVE && pos.is_pseudo_legal(tt)) ? tt : NO_MOVE;
        killer1 = ss->killers[0];
        killer2 = ss->killers[1];
        Move prev = (ss - 1)->move;
        counter = (prev != NO_MOVE && prev != NULL_MOVE) ? t.counterMoves[(ss - 1)->movedPiece][move_to(prev)] : NO_MOVE;
        if (qs) {
            stage = QS_TT;
            if (ttMove && !is_tactical(ttMove)) ttMove = NO_MOVE;
        } else stage = ST_TT;
    }

    void score_noisy() {
        for (int i = 0; i < list.size; i++) {
            Move m = list.moves[i];
            int victim = move_flag(m) == EP_CAPTURE ? PAWN : (pos.board[move_to(m)] == NO_PIECE ? NO_PT : type_of(pos.board[move_to(m)]));
            int pc = pos.board[move_from(m)];
            int s = (victim == NO_PT ? 0 : SeeValue[victim] * 16);
            if (victim != NO_PT) s += t.captureHist[pc][move_to(m)][victim];
            if (is_promo(m) && promo_type(m) == QUEEN) s += 15000;
            list.scores[i] = s;
        }
    }

    void score_quiet() {
        int16_t* c1 = (ss - 1)->contHist;
        int16_t* c2 = (ss - 2)->contHist;
        int16_t* c4 = (ss - 4)->contHist;
        for (int i = 0; i < list.size; i++) {
            Move m = list.moves[i];
            int pc = pos.board[move_from(m)], to = move_to(m);
            int s = t.HIST(pos.stm, ss->threats, move_from(m), to);
#ifdef X_PAWNHIST
            s += t.pawnHist[pos.st().pawnKey & 1023][pc][to];
#endif
            int ci = pc * 64 + to;
            if (c1) s += c1[ci];
            if (c2) s += c2[ci];
            if (c4) s += c4[ci] / 2;
            if (is_promo(m)) s -= 30000; // underpromotions last
            list.scores[i] = s;
        }
    }

    Move pick_best() {
        int best = idx;
        for (int i = idx + 1; i < list.size; i++)
            if (list.scores[i] > list.scores[best]) best = i;
        std::swap(list.moves[idx], list.moves[best]);
        std::swap(list.scores[idx], list.scores[best]);
        return list.moves[idx++];
    }

    Move next(bool skipQuiets) {
        switch (stage) {
        case ST_TT:
            stage = ST_GEN_NOISY;
            if (ttMove) return ttMove;
            [[fallthrough]];
        case ST_GEN_NOISY:
            list.size = 0; idx = 0;
            generate_moves(pos, list, GEN_NOISY);
            score_noisy();
            stage = ST_GOOD_NOISY;
            [[fallthrough]];
        case ST_GOOD_NOISY:
            while (idx < list.size) {
                Move m = pick_best();
                if (m == ttMove) continue;
                if (!pos.see_ge(m, -list.scores[idx - 1] / 64)) { bad[badCount++] = m; continue; }
                return m;
            }
            stage = ST_KILLER1;
            [[fallthrough]];
        case ST_KILLER1:
            stage = ST_KILLER2;
            if (!skipQuiets && killer1 && killer1 != ttMove && !is_tactical(killer1) && pos.is_pseudo_legal(killer1)) return killer1;
            [[fallthrough]];
        case ST_KILLER2:
            stage = ST_COUNTER;
            if (!skipQuiets && killer2 && killer2 != ttMove && !is_tactical(killer2) && pos.is_pseudo_legal(killer2)) return killer2;
            [[fallthrough]];
        case ST_COUNTER:
            stage = ST_GEN_QUIET;
            if (!skipQuiets && counter && counter != ttMove && counter != killer1 && counter != killer2 &&
                !is_tactical(counter) && pos.is_pseudo_legal(counter)) return counter;
            [[fallthrough]];
        case ST_GEN_QUIET:
            stage = ST_QUIET;
            list.size = 0; idx = 0;
            if (!skipQuiets) {
                generate_moves(pos, list, GEN_QUIET);
                score_quiet();
            }
            [[fallthrough]];
        case ST_QUIET:
            while (!skipQuiets && idx < list.size) {
                Move m = pick_best();
                if (m == ttMove || m == killer1 || m == killer2 || m == counter) continue;
                return m;
            }
            stage = ST_BAD_NOISY;
            [[fallthrough]];
        case ST_BAD_NOISY:
            while (badIdx < badCount) {
                Move m = bad[badIdx++];
                if (m != ttMove) return m;
            }
            stage = ST_DONE;
            return NO_MOVE;
        case QS_TT:
            stage = QS_GEN;
            if (ttMove) return ttMove;
            [[fallthrough]];
        case QS_GEN:
            list.size = 0; idx = 0;
            generate_moves(pos, list, GEN_NOISY);
            score_noisy();
            stage = QS_NOISY;
            [[fallthrough]];
        case QS_NOISY:
            while (idx < list.size) {
                Move m = pick_best();
                if (m == ttMove) continue;
                return m;
            }
            stage = ST_DONE;
            return NO_MOVE;
        default:
            return NO_MOVE;
        }
    }
};

// ------------------------------------------------------------------ search
void update_pv(SearchThread& t, int ply, Move m) {
    t.pv[ply][ply] = m;
    for (int i = ply + 1; i < t.pvLen[ply + 1]; i++) t.pv[ply][i] = t.pv[ply + 1][i];
    t.pvLen[ply] = std::max(t.pvLen[ply + 1], ply + 1);
}

int qsearch(SearchThread& t, int alpha, int beta, int ply) {
    Position& pos = t.pos;
    StackEntry* ss = &t.stack[ply + 4];
    const bool pvNode = beta - alpha > 1;
    t.pvLen[ply] = ply;
    if (ply > t.selDepth) t.selDepth = ply;

    check_time(t);
    if (Search::stopFlag) return 0;

    if (pos.is_draw(ply)) return 1 - int(t.nodes & 2);
    const bool inCheck = pos.in_check();
    if (ply >= MAX_PLY - 1) return inCheck ? 0 : evaluate(pos);

    bool ttHit;
    TTEntry* tte = TT.probe(pos.key(), ttHit);
    int ttScore = ttHit ? score_from_tt(tte->score, ply, pos.st().rule50) : NO_SCORE;
    Move ttMove = ttHit ? tte->move : NO_MOVE;
    Bound ttBound = ttHit ? tte->bound() : BOUND_NONE;
    if (!pvNode && ttScore != NO_SCORE && (ttBound & (ttScore >= beta ? BOUND_LOWER : BOUND_UPPER))) return ttScore;

    int bestScore, standPat, rawEval = NO_SCORE;
    if (inCheck) {
        bestScore = standPat = -INF;
    } else {
        rawEval = (ttHit && tte->eval != NO_SCORE) ? tte->eval : evaluate(pos);
        standPat = corrected_eval(t, rawEval);
        if (ttScore != NO_SCORE && (ttBound & (ttScore > standPat ? BOUND_LOWER : BOUND_UPPER))) standPat = ttScore;
        if (standPat >= beta) {
            if (!ttHit) TT.store(tte, pos.key(), score_to_tt(standPat, ply), rawEval, 0, BOUND_LOWER, NO_MOVE, false);
            return standPat;
        }
        if (standPat > alpha) alpha = standPat;
        bestScore = standPat;
    }
    ss->inCheck = inCheck;

    MovePicker mp(t, ttMove, ss, !inCheck);
    Move bestMove = NO_MOVE, m;
    int legal = 0;
    const int origAlpha = alpha;
    while ((m = mp.next(false)) != NO_MOVE) {
        if (!inCheck && bestScore > -MATE_IN_MAX) {
            if (!is_promo(m)) {
                int victim = move_flag(m) == EP_CAPTURE ? PAWN : type_of(pos.board[move_to(m)]);
                int fut = standPat + P(QsFutMargin) + SeeValue[victim];
                if (fut <= alpha && !pos.gives_check_approx(m)) { bestScore = std::max(bestScore, fut); continue; }
            }
            if (!pos.see_ge(m, -P(QsSee))) continue;
        }
        ss->move = m;
        ss->movedPiece = pos.board[move_from(m)];
        ss->contHist = &t.contHist[ss->movedPiece][move_to(m)][0][0];
        if (!pos.make_move(m)) continue;
        legal++;
        t.nodes++;
        int v = -qsearch(t, -beta, -alpha, ply + 1);
        pos.unmake_move();
        if (Search::stopFlag) return 0;
        if (v > bestScore) {
            bestScore = v;
            if (v > alpha) {
                bestMove = m;
                if (pvNode) update_pv(t, ply, m);
                if (v >= beta) break;
                alpha = v;
            }
        }
    }
    if (inCheck && legal == 0) return -MATE + ply;

    Bound b = bestScore >= beta ? BOUND_LOWER : (pvNode && bestScore > origAlpha) ? BOUND_EXACT : BOUND_UPPER;
    TT.store(tte, pos.key(), score_to_tt(bestScore, ply), rawEval, 0, b, bestMove, pvNode);
    return bestScore;
}

int negamax(SearchThread& t, int alpha, int beta, int depth, int ply, bool cutNode) {
    Position& pos = t.pos;
    const bool pvNode = beta - alpha > 1;
    const bool root = ply == 0;
    StackEntry* ss = &t.stack[ply + 4];
    const bool inCheck = pos.in_check();

    if (inCheck && depth < MAX_PLY - 1 && !root) depth++;  // check extension
    if (depth <= 0) return qsearch(t, alpha, beta, ply);
    depth = std::min(depth, MAX_PLY - 1);

    t.pvLen[ply] = ply;
    if (ply > t.selDepth) t.selDepth = ply;
    check_time(t);
    if (Search::stopFlag) return 0;

    if (!root) {
        if (pos.is_draw(ply)) return 1 - int(t.nodes & 2);
        if (ply >= MAX_PLY - 1) return inCheck ? 0 : evaluate(pos);
        alpha = std::max(alpha, -MATE + ply);
        beta = std::min(beta, MATE - ply - 1);
        if (alpha >= beta) return alpha;
    }

    const Move excluded = ss->excluded;
    bool ttHit = false;
    TTEntry* tte = TT.probe(pos.key(), ttHit);
    if (excluded) ttHit = false;
    int ttScore = ttHit ? score_from_tt(tte->score, ply, pos.st().rule50) : NO_SCORE;
    Move ttMove = root ? t.bestMove : (ttHit ? tte->move : NO_MOVE);
    if (root && ttMove == NO_MOVE && ttHit) ttMove = tte->move;
    Bound ttBound = ttHit ? tte->bound() : BOUND_NONE;
    int ttDepth = ttHit ? tte->depth : 0;
    bool ttPv = pvNode;
#ifdef X_THREAT
    ss->threats = threats_of(pos, pos.stm ^ 1);
#endif

    if (!pvNode && !excluded && ttScore != NO_SCORE && ttDepth >= depth && pos.st().rule50 < 90 &&
        (ttBound & (ttScore >= beta ? BOUND_LOWER : BOUND_UPPER))) {
        // reward quiet tt move that causes a cutoff
        if (ttMove && ttScore >= beta && !is_tactical(ttMove) && pos.is_pseudo_legal(ttMove))
            update_stat(t.HIST(pos.stm, ss->threats, move_from(ttMove), move_to(ttMove)), stat_bonus(depth));
        return ttScore;
    }

    // ---- static evaluation
    int eval, rawEval = NO_SCORE;
    bool improving = false;
    (ss + 1)->killers[0] = (ss + 1)->killers[1] = NO_MOVE;
    (ss + 1)->cutoffCnt = 0;
    (ss + 1)->excluded = NO_MOVE;
    ss->inCheck = inCheck;

    if (inCheck) {
        ss->staticEval = eval = NO_SCORE;
    } else {
        if (excluded) {
            eval = rawEval = ss->staticEval;
        } else if (ttHit) {
            rawEval = tte->eval != NO_SCORE ? tte->eval : evaluate(pos);
            eval = ss->staticEval = corrected_eval(t, rawEval);
            if (ttScore != NO_SCORE && (ttBound & (ttScore > eval ? BOUND_LOWER : BOUND_UPPER))) eval = ttScore;
        } else {
            rawEval = evaluate(pos);
            eval = ss->staticEval = corrected_eval(t, rawEval);
            TT.store(tte, pos.key(), NO_SCORE, rawEval, 0, BOUND_NONE, NO_MOVE, pvNode);
        }
        if ((ss - 2)->staticEval != NO_SCORE) improving = ss->staticEval > (ss - 2)->staticEval;
        else if ((ss - 4)->staticEval != NO_SCORE) improving = ss->staticEval > (ss - 4)->staticEval;
        else improving = true;

        // history bonus for the previous quiet move from the eval swing
        Move prev = (ss - 1)->move;
        if (prev && prev != NULL_MOVE && !(ss - 1)->inCheck && (ss - 1)->staticEval != NO_SCORE && !is_tactical(prev)) {
            int bonus = std::clamp(-P(EvalHistMul) * ((ss - 1)->staticEval + ss->staticEval), -1000, 1000);
            update_stat(t.HIST(pos.stm ^ 1, (ss - 1)->threats, move_from(prev), move_to(prev)), bonus);
        }
    }

    if (!pvNode && !inCheck && !excluded) {
        // reverse futility pruning
        if (depth <= P(RfpDepth) && eval - P(RfpMargin) * (depth - improving) >= beta && eval < MATE_IN_MAX && beta > -MATE_IN_MAX)
            return (eval + beta) / 2;

        // razoring
        if (depth <= 4 && eval + P(RazorMargin) * depth < alpha) {
            int v = qsearch(t, alpha, alpha + 1, ply);
            if (v <= alpha) return v;
        }

        // null move pruning
        if (depth >= 3 && eval >= beta && ss->staticEval >= beta - P(NmpStaticMul) * depth + P(NmpStaticBase) && (ss - 1)->move != NULL_MOVE &&
            pos.non_pawn_material(pos.stm) && beta > -MATE_IN_MAX) {
            int R = P(NmpBase) + depth / P(NmpDepthDiv) + std::min((eval - beta) / P(NmpEvalDiv), 3);
            ss->move = NULL_MOVE;
            ss->movedPiece = NO_PIECE;
            ss->contHist = nullptr;
            pos.make_null();
            t.nodes++;
            int v = -negamax(t, -beta, -beta + 1, depth - R, ply + 1, !cutNode);
            pos.unmake_null();
            if (Search::stopFlag) return 0;
            if (v >= beta) return v >= MATE_IN_MAX ? beta : v;
        }

        // probcut
        int pcBeta = beta + P(ProbcutMargin);
        if (depth >= 5 && std::abs(beta) < MATE_IN_MAX &&
            !(ttScore != NO_SCORE && ttDepth >= depth - 3 && ttScore < pcBeta)) {
            MovePicker mp(t, ttMove, ss, true);
            Move m;
            while ((m = mp.next(false)) != NO_MOVE) {
                if (!pos.see_ge(m, pcBeta - ss->staticEval)) continue;
                ss->move = m;
                ss->movedPiece = pos.board[move_from(m)];
                ss->contHist = &t.contHist[ss->movedPiece][move_to(m)][0][0];
                if (!pos.make_move(m)) continue;
                t.nodes++;
                int v = -qsearch(t, -pcBeta, -pcBeta + 1, ply + 1);
                if (v >= pcBeta) v = -negamax(t, -pcBeta, -pcBeta + 1, depth - 4, ply + 1, !cutNode);
                pos.unmake_move();
                if (Search::stopFlag) return 0;
                if (v >= pcBeta) {
                    TT.store(tte, pos.key(), score_to_tt(v, ply), rawEval, depth - 3, BOUND_LOWER, m, false);
                    return v;
                }
            }
        }
    }

    // internal iterative reduction
    if (!ttMove && depth >= 4 && (pvNode || cutNode)) depth--;

    MovePicker mp(t, ttMove, ss, false);
    Move bestMove = NO_MOVE, m;
    int bestScore = -INF;
    int moveCount = 0;
    Move quiets[64], noisies[32];
    int quietCount = 0, noisyCount = 0;
    bool skipQuiets = false;
    const int origAlpha = alpha;
    int16_t* c1 = (ss - 1)->contHist;
    int16_t* c2 = (ss - 2)->contHist;

    while ((m = mp.next(skipQuiets)) != NO_MOVE) {
        if (m == excluded) continue;
        const bool quiet = !is_tactical(m);
        const int from = move_from(m), to = move_to(m);
        const int pc = pos.board[from];
        int hist;
        if (quiet) {
            hist = t.HIST(pos.stm, ss->threats, from, to) + (c1 ? c1[pc * 64 + to] : 0) + (c2 ? c2[pc * 64 + to] : 0);
#ifdef X_PAWNHIST
            hist += t.pawnHist[pos.st().pawnKey & 1023][pc][to];
#endif
        } else {
            int victim = move_flag(m) == EP_CAPTURE ? PAWN : (pos.board[to] == NO_PIECE ? NO_PT : type_of(pos.board[to]));
            hist = victim == NO_PT ? 0 : t.captureHist[pc][to][victim];
        }

        // ---- move-count / futility / SEE pruning
        if (!root && bestScore > -MATE_IN_MAX && pos.non_pawn_material(pos.stm)) {
            int lmrDepth = std::max(0, depth - 1 - Reductions[std::min(depth, 63)][std::min(moveCount + 1, 63)]);
            if (quiet) {
                if (depth <= 8 && moveCount >= (3 + depth * depth) / (2 - improving)) { skipQuiets = true; continue; }
                if (!inCheck && lmrDepth <= 8 && ss->staticEval + P(FutBase) + P(FutMul) * lmrDepth <= alpha &&
                    !pos.gives_check_approx(m)) { skipQuiets = true; continue; }
                if (lmrDepth <= 5 && hist < -P(HistPrune) * depth) continue;
                if (!pos.see_ge(m, -P(SeeQuiet) * lmrDepth * lmrDepth)) continue;
            } else {
                if (depth <= 8 && !pos.see_ge(m, -P(SeeNoisy) * depth)) continue;
            }
        }

        // ---- singular extension
        int ext = 0;
        if (!root && depth >= 7 && m == ttMove && !excluded && ttHit && (ttBound & BOUND_LOWER) &&
            ttDepth >= depth - 3 && std::abs(ttScore) < MATE_IN_MAX && ply < 2 * t.rootDepth) {
            int sBeta = ttScore - depth * P(SeMul16) / 16;
            ss->excluded = m;
            int v = negamax(t, sBeta - 1, sBeta, (depth - 1) / 2, ply, cutNode);
            ss->excluded = NO_MOVE;
            if (Search::stopFlag) return 0;
            if (v < sBeta) {
                ext = 1;
                if (!pvNode && v < sBeta - P(DextMargin) && ss->doubleExt <= 8) ext = 2;
            } else if (sBeta >= beta) {
                return sBeta; // multi-cut
            } else if (ttScore >= beta) {
                ext = -1;
            } else if (cutNode) {
                ext = -1;
            }
        }

        ss->move = m;
        ss->movedPiece = pc;
        ss->contHist = &t.contHist[pc][to][0][0];
        uint64_t nodesBefore = t.nodes;
        if (!pos.make_move(m)) continue;
        moveCount++;
        t.nodes++;
        (ss + 1)->doubleExt = ss->doubleExt + (ext >= 2);
        const bool givesCheck = pos.in_check();

        if (root && t.id == 0 && printInfo && elapsed_ms() > 3000) {
            std::cout << "info depth " << depth << " currmove " << move_to_uci(m) << " currmovenumber " << moveCount << std::endl;
        }

        int newDepth = depth - 1 + ext;
        int v;
        if (depth >= 2 && moveCount > 1 + (root ? 1 : 0)) {
            int r = Reductions[std::min(depth, 63)][std::min(moveCount, 63)];
            if (quiet) {
                r += !improving;
                r += cutNode ? 2 : 0;
                r -= hist / P(LmrHistQuiet);
                if (m == ss->killers[0] || m == ss->killers[1]) r--;
                if (ttMove && is_tactical(ttMove)) r++;
            } else {
                r = r / 2 + (cutNode ? 1 : 0);
                r -= hist / P(LmrHistNoisy);
            }
            if (ttPv) r--;
            if (pvNode) r--;
            if ((ss + 1)->cutoffCnt > 3) r++;
            if (givesCheck) r--;
            int d = std::clamp(newDepth - r, 1, newDepth + 1);
            v = -negamax(t, -alpha - 1, -alpha, d, ply + 1, true);
            if (v > alpha && d < newDepth) {
#ifdef X_DEEPER
                newDepth += (v > bestScore + 40 + 2 * newDepth) - (v < bestScore + newDepth);
#endif
                v = -negamax(t, -alpha - 1, -alpha, newDepth, ply + 1, !cutNode);
            }
        } else if (!pvNode || moveCount > 1) {
            v = -negamax(t, -alpha - 1, -alpha, newDepth, ply + 1, !cutNode);
        } else {
            v = alpha + 1; // force full window for first move in PV
        }
        if (pvNode && (moveCount == 1 || v > alpha)) {
            v = -negamax(t, -beta, -alpha, newDepth, ply + 1, false);
        }
        pos.unmake_move();
        if (root) t.rootMoveNodes[from * 64 + to] += t.nodes - nodesBefore;
        if (Search::stopFlag) return 0;

        if (v > bestScore) {
            bestScore = v;
            if (v > alpha) {
                bestMove = m;
                if (pvNode) update_pv(t, ply, m);
                if (v >= beta) {
                    ss->cutoffCnt += 1 + !ttMove - (ext >= 2);
                    break;
                }
                alpha = v;
            }
        }
        if (m != bestMove) {
            if (quiet && quietCount < 64) quiets[quietCount++] = m;
            else if (!quiet && noisyCount < 32) noisies[noisyCount++] = m;
        }
    }

    if (moveCount == 0) {
        if (excluded) return alpha;
        return inCheck ? -MATE + ply : 0;
    }

    // ---- history updates
    if (bestScore >= beta && bestMove) {
        int bonus = stat_bonus(depth + (bestScore > beta + 100));
        auto noisy_hist = [&](Move mv) -> int16_t* {
            int tt2 = move_to(mv);
            int victim = move_flag(mv) == EP_CAPTURE ? PAWN : (pos.board[tt2] == NO_PIECE ? NO_PT : type_of(pos.board[tt2]));
            if (victim == NO_PT) return nullptr;
            return &t.captureHist[pos.board[move_from(mv)]][tt2][victim];
        };
        if (!is_tactical(bestMove)) {
            int from = move_from(bestMove), to = move_to(bestMove), pc = pos.board[from];
            update_stat(t.HIST(pos.stm, ss->threats, from, to), bonus);
#ifdef X_PAWNHIST
            update_stat(t.pawnHist[pos.st().pawnKey & 1023][pc][to], bonus);
#endif
            if (c1) update_stat(c1[pc * 64 + to], bonus);
            if (c2) update_stat(c2[pc * 64 + to], bonus);
            if ((ss - 4)->contHist) update_stat((ss - 4)->contHist[pc * 64 + to], bonus / 2);
            if (ss->killers[0] != bestMove) { ss->killers[1] = ss->killers[0]; ss->killers[0] = bestMove; }
            Move prev = (ss - 1)->move;
            if (prev && prev != NULL_MOVE) t.counterMoves[(ss - 1)->movedPiece][move_to(prev)] = bestMove;
            for (int i = 0; i < quietCount; i++) {
                Move q = quiets[i];
                int qf = move_from(q), qt = move_to(q), qp = pos.board[qf];
                update_stat(t.HIST(pos.stm, ss->threats, qf, qt), -bonus);
#ifdef X_PAWNHIST
                update_stat(t.pawnHist[pos.st().pawnKey & 1023][qp][qt], -bonus);
#endif
                if (c1) update_stat(c1[qp * 64 + qt], -bonus);
                if (c2) update_stat(c2[qp * 64 + qt], -bonus);
                if ((ss - 4)->contHist) update_stat((ss - 4)->contHist[qp * 64 + qt], -bonus / 2);
            }
        } else {
            if (int16_t* h = noisy_hist(bestMove)) update_stat(*h, bonus);
        }
        for (int i = 0; i < noisyCount; i++)
            if (int16_t* h = noisy_hist(noisies[i])) update_stat(*h, -bonus);
    }

    if (!excluded) {
        Bound b = bestScore >= beta ? BOUND_LOWER : (pvNode && bestScore > origAlpha) ? BOUND_EXACT : BOUND_UPPER;
        if (!inCheck && rawEval != NO_SCORE && (!bestMove || !is_tactical(bestMove)) &&
            !(b == BOUND_LOWER && bestScore <= ss->staticEval) && !(b == BOUND_UPPER && bestScore >= ss->staticEval) &&
            std::abs(bestScore) < MATE_IN_MAX)
            update_corr(t, rawEval, bestScore, depth);
        TT.store(tte, pos.key(), score_to_tt(bestScore, ply), rawEval, depth, b, bestMove, ttPv);
    }
    return bestScore;
}

void print_info(SearchThread& t, int depth, int score, Bound b) {
    int64_t ms = std::max<int64_t>(1, elapsed_ms());
    uint64_t n = total_nodes();
    std::ostringstream ss;
    ss << "info depth " << depth << " seldepth " << t.selDepth << " score " << score_str(score);
    if (b == BOUND_LOWER) ss << " lowerbound";
    else if (b == BOUND_UPPER) ss << " upperbound";
    ss << " nodes " << n << " nps " << n * 1000 / ms << " hashfull " << TT.hashfull() << " time " << ms << " pv";
    for (int i = 0; i < t.pvLen[0]; i++) ss << " " << move_to_uci(t.pv[0][i]);
    std::cout << ss.str() << std::endl;
}

void iterative_deepening(SearchThread& t) {
    Position& pos = t.pos;
    for (int i = 0; i < MAX_PLY + 10; i++) {
        StackEntry& s = t.stack[i];
        s.staticEval = NO_SCORE; s.move = NO_MOVE; s.movedPiece = NO_PIECE; s.excluded = NO_MOVE;
        s.killers[0] = s.killers[1] = NO_MOVE; s.contHist = nullptr; s.inCheck = false; s.doubleExt = 0; s.cutoffCnt = 0;
    }
    std::memset(t.rootMoveNodes, 0, sizeof(t.rootMoveNodes));
    t.bestMove = NO_MOVE;
    t.completedDepth = 0;
    int score = 0, prevScore = 0;
    int stability = 0;
    Move prevBest = NO_MOVE;
    int maxDepth = limits.depth > 0 ? std::min(limits.depth, MAX_PLY - 1) : MAX_PLY - 1;

    MoveList legal;
    generate_legal(pos, legal);
    if (legal.size == 0) return;

    for (int depth = 1; depth <= maxDepth; depth++) {
        // helper threads skip some depths for diversity
        if (t.id > 0 && depth > 1 && ((depth + t.id) % 3 == 0) && depth < maxDepth) continue;
        t.rootDepth = depth;
        t.selDepth = 0;
        int delta = P(AspDelta), alpha = -INF, beta = INF;
        if (depth >= 4) {
            alpha = std::max(score - delta, -INF);
            beta = std::min(score + delta, INF);
        }
        int failHigh = 0;
        while (true) {
            int d = std::max(1, depth - failHigh);
            int v = negamax(t, alpha, beta, d, 0, false);
            if (Search::stopFlag) break;
            if (v <= alpha) {
                beta = (alpha + beta) / 2;
                alpha = std::max(v - delta, -INF);
                failHigh = 0;
                if (t.id == 0 && printInfo && elapsed_ms() > 2000) print_info(t, depth, v, BOUND_UPPER);
            } else if (v >= beta) {
                beta = std::min(v + delta, INF);
                if (std::abs(v) < MATE_IN_MAX) failHigh = std::min(failHigh + 1, 3);
                if (t.pvLen[0] > 0) t.bestMove = t.pv[0][0];
                if (t.id == 0 && printInfo && elapsed_ms() > 2000) print_info(t, depth, v, BOUND_LOWER);
            } else {
                score = v;
                break;
            }
            delta += delta / 2;
        }
        if (Search::stopFlag && t.completedDepth > 0) break;
        if (t.pvLen[0] > 0) t.bestMove = t.pv[0][0];
        t.bestScore = score;
        t.completedDepth = depth;
        if (Search::stopFlag) break;

        if (t.id != 0) continue;
        if (printInfo) print_info(t, depth, score, BOUND_EXACT);

        if (limits.softNodes && t.nodes >= limits.softNodes) break;

        if (useTime) {
            stability = (t.bestMove == prevBest) ? std::min(stability + 1, 8) : 0;
            prevBest = t.bestMove;
            static const double stabF[9] = {1.45, 1.25, 1.12, 1.03, 0.97, 0.92, 0.88, 0.85, 0.82};
            double frac = double(t.rootMoveNodes[move_from(t.bestMove) * 64 + move_to(t.bestMove)]) / std::max<uint64_t>(1, t.nodes);
            double nodeF = std::clamp(1.55 - frac, 0.55, 1.5);
            double scoreF = std::clamp(1.0 + (prevScore - score) / 120.0, 0.85, 1.4);
            prevScore = score;
            if (elapsed_ms() >= softTime * stabF[stability] * nodeF * scoreF) break;
        }
    }
}

void init_reductions() {
    for (int d = 0; d < 64; d++)
        for (int m = 0; m < 64; m++)
            Reductions[d][m] = (d == 0 || m == 0) ? 0 : int(P(LmrBase100) / 100.0 + std::log(d) * std::log(m) / (P(LmrDiv100) / 100.0));
}

} // namespace

void SearchThread::clear_history() {
    std::memset(history, 0, sizeof(history));
    std::memset(captureHist, 0, sizeof(captureHist));
    std::memset(contHist, 0, sizeof(contHist));
    std::memset(counterMoves, 0, sizeof(counterMoves));
    std::memset(corrHist, 0, sizeof(corrHist));
    std::memset(npCorrHist, 0, sizeof(npCorrHist));
#ifdef X_CORR
    std::memset(contCorr, 0, sizeof(contCorr));
#endif
#ifdef X_PAWNHIST
    std::memset(pawnHist, 0, sizeof(pawnHist));
#endif
}

namespace Search {

void init() {
    init_reductions();
    set_threads(1);
}

void set_threads(int n) {
    numThreads = std::max(1, n);
    threads.clear();
    for (int i = 0; i < numThreads; i++) {
        threads.emplace_back(std::make_unique<SearchThread>());
        threads.back()->id = i;
        threads.back()->clear_history();
    }
}

void clear() {
    for (auto& t : threads) t->clear_history();
    TT.clear();
}

void stop() { stopFlag = true; }
void reset_stop() { stopFlag = false; }

SearchResult think(Position& pos, const SearchLimits& lim, bool info, bool resetStop) {
    startTime = Clock::now();
    limits = lim;
    printInfo = info;
    if (resetStop) stopFlag = false;
    TT.new_search();

    useTime = false;
    int64_t myTime = pos.stm == WHITE ? lim.wtime : lim.btime;
    int64_t myInc = pos.stm == WHITE ? lim.winc : lim.binc;
    if (lim.movetime > 0) {
        useTime = true;
        softTime = hardTime = std::max<int64_t>(1, lim.movetime - moveOverhead);
    } else if ((lim.clock || myTime >= 0) && !lim.infinite) { // the clock can arrive as 0 or below
        useTime = true;
        int64_t avail = std::max<int64_t>(1, myTime - moveOverhead);
        int mtg = lim.movestogo > 0 ? std::min(lim.movestogo, 50) : 25;
        double base = double(avail) / mtg + myInc * 0.8;
        softTime = int64_t(std::min(base * 0.65, avail * 0.45));
        hardTime = int64_t(std::min(base * 2.6, avail * 0.75));
        softTime = std::max<int64_t>(1, softTime);
        hardTime = std::max<int64_t>(1, hardTime);
    }

    for (auto& t : threads) {
        t->pos = pos;
        t->nodes = 0;
    }
    std::vector<std::thread> helpers;
    for (size_t i = 1; i < threads.size(); i++)
        helpers.emplace_back([i]() { iterative_deepening(*threads[i]); });
    iterative_deepening(*threads[0]);
    stopFlag = true;
    for (auto& h : helpers) h.join();

    SearchThread& main = *threads[0];
    SearchResult r;
    r.best = main.bestMove;
    r.score = main.bestScore;
    r.nodes = total_nodes();
    if (r.best == NO_MOVE) {
        MoveList legal;
        generate_legal(pos, legal);
        if (legal.size) r.best = legal.moves[0];
    }
    return r;
}

} // namespace Search
