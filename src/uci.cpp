// Komi - uci.cpp : UCI protocol front-end
#include "uci.h"

#include <chrono>
#include <iostream>
#include <sstream>
#include <thread>

#include "eval.h"
#include "movegen.h"
#include "nnue.h"
#include "tune.h"
#include "search.h"
#include "tt.h"

#ifndef KC_VERSION
#define KC_VERSION "1.0.1"
#endif

namespace {

const char* StartFEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

std::thread searchThread;

void wait_search() {
    if (searchThread.joinable()) searchThread.join();
}

void cmd_position(Position& pos, std::istringstream& is) {
    std::string token, fen;
    is >> token;
    if (token == "startpos") {
        fen = StartFEN;
        is >> token; // "moves" (optional)
    } else if (token == "fen") {
        while (is >> token && token != "moves") fen += token + " ";
    } else return;
    pos.set_fen(fen);
    while (is >> token) {
        Move m = parse_uci_move(pos, token);
        if (m == NO_MOVE) break;
        pos.make_move(m);
    }
}

void cmd_go(Position& pos, std::istringstream& is) {
    SearchLimits lim;
    std::string token;
    int perftDepth = 0;
    while (is >> token) {
        if (token == "wtime") { is >> lim.wtime; lim.clock = true; }
        else if (token == "btime") { is >> lim.btime; lim.clock = true; }
        else if (token == "winc") is >> lim.winc;
        else if (token == "binc") is >> lim.binc;
        else if (token == "movestogo") is >> lim.movestogo;
        else if (token == "depth") is >> lim.depth;
        else if (token == "nodes") is >> lim.nodes;
        else if (token == "movetime") is >> lim.movetime;
        else if (token == "infinite") lim.infinite = true;
        else if (token == "perft") is >> perftDepth;
    }
    if (perftDepth) { perft_divide(pos, perftDepth); return; }
    wait_search();
    Position copy = pos;
    Search::reset_stop();
    searchThread = std::thread([copy, lim]() mutable {
        SearchResult r = Search::think(copy, lim, true, false);
        std::cout << "bestmove " << move_to_uci(r.best) << std::endl;
    });
}

} // namespace

void bench(int depth) {
    static const char* fens[] = {
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
        "r2q1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP3PPP/R2QKB1R w KQ - 0 9",
        "2rq1rk1/pb1nbppp/1p2pn2/2pp4/2PP4/1PNBPN2/PB3PPP/2RQ1RK1 w - - 2 12",
        "8/8/4k3/3p4/3P4/4K3/8/8 w - - 0 1",
        "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1",
        "r1b1k2r/ppppnppp/2n2q2/2b5/3NP3/2P1B3/PP3PPP/RN1QKB1R w KQkq - 0 1",
        "3r1rk1/p4ppp/1qp1pn2/8/1PP5/P2Q1N2/5PPP/3R1RK1 b - - 0 20",
        "4rrk1/pp1n3p/3q2pQ/2p1pb2/2PP4/2P3N1/P2B2PP/4RRK1 b - - 7 19",
        "r3r1k1/2p2ppp/p1p1bn2/8/1q2P3/2NPQN2/PPP3PP/R4RK1 b - - 2 15",
        "8/4kp2/2p3p1/1p1pP2p/1P1P1P1P/2P1K1P1/8/8 w - - 0 40",
    };
    uint64_t total = 0;
    auto t0 = std::chrono::steady_clock::now();
    Search::clear();
    for (const char* f : fens) {
        Position pos;
        pos.set_fen(f);
        SearchLimits lim;
        lim.depth = depth;
        SearchResult r = Search::think(pos, lim, false);
        total += r.nodes;
    }
    double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << total << " nodes " << uint64_t(total / std::max(s, 1e-6)) << " nps" << std::endl;
}

void uci_loop(int argc, char** argv) {
    Position pos;
    pos.set_fen(StartFEN);
    std::string line, token;

    // command-line mode, e.g. "komi bench"
    if (argc > 1) {
        std::string cmd = argv[1];
        if (cmd == "bench") { bench(argc > 2 ? std::atoi(argv[2]) : 13); return; }
    }

    while (std::getline(std::cin, line)) {
        std::istringstream is(line);
        token.clear();
        is >> token;
        if (token == "uci") {
            std::cout << "id name Komi " << KC_VERSION << "\n"
                      << "id author Taewoo Lim\n"
                      << "option name Hash type spin default 256 min 1 max 65536\n"
                      << "option name Threads type spin default 1 min 1 max 512\n"
                      << "option name Move Overhead type spin default 30 min 0 max 5000\n"
                      << "option name EvalFile type string default <internal>\n"
                      << "option name UseNNUE type check default true\n";
#ifdef KC_TUNE
            for (Tunable* p : tunables())
                std::cout << "option name " << p->name << " type spin default " << p->value << " min " << p->min << " max " << p->max << "\n";
#endif
            std::cout << "uciok" << std::endl;
        } else if (token == "isready") {
            std::cout << "readyok" << std::endl;
        } else if (token == "ucinewgame") {
            wait_search();
            Search::clear();
        } else if (token == "setoption") {
            std::string name, value, t;
            is >> t; // name
            while (is >> t && t != "value") name += (name.empty() ? "" : " ") + t;
            while (is >> t) value += (value.empty() ? "" : " ") + t;
            wait_search();
            if (name == "Hash") TT.resize(std::max(1, std::atoi(value.c_str())));
            else if (name == "Threads") Search::set_threads(std::max(1, std::atoi(value.c_str())));
            else if (name == "Move Overhead") Search::moveOverhead = std::atoi(value.c_str());
            else if (name == "EvalFile") { if (value != "<internal>") NNUE::load(value); }
            else if (name == "UseNNUE") NNUE::set_enabled(value == "true");
#ifdef KC_TUNE
            else
                for (Tunable* p : tunables())
                    if (name == p->name) { p->value = std::atoi(value.c_str()); Search::init(); }
#endif
        } else if (token == "position") {
            wait_search();
            cmd_position(pos, is);
        } else if (token == "go") {
            cmd_go(pos, is);
        } else if (token == "stop") {
            Search::stop();
            wait_search();
        } else if (token == "ponderhit") {
            // pondering is not used; nothing to do
        } else if (token == "quit") {
            Search::stop();
            wait_search();
            break;
        } else if (token == "d") {
            pos.print();
        } else if (token == "eval") {
            std::cout << "eval (stm): " << evaluate(pos) << "  hce: " << evaluate_hce(pos) << std::endl;
        } else if (token == "perft") {
            int d = 1; is >> d;
            perft_divide(pos, d);
        } else if (token == "bench") {
            int d = 13; is >> d;
            bench(d);
        }
    }
    Search::stop(); // end of input: the GUI is gone
    wait_search();
}
