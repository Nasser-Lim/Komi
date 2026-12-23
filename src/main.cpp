// Komi - main.cpp
#include <iostream>

#include "bitboard.h"
#include "eval.h"
#include "nnue.h"
#include "position.h"
#include "search.h"
#include "tt.h"
#include "uci.h"

int datagen_main(int argc, char** argv);

int main(int argc, char** argv) {
    std::ios::sync_with_stdio(false);
    init_bitboards();
    Zobrist::init();
    init_eval();
    TT.resize(256);
    Search::init();
    NNUE::load_embedded();
    if (argc > 1 && std::string(argv[1]) == "datagen") return datagen_main(argc, argv);
    uci_loop(argc, argv);
    return 0;
}
