// Komi - tune.h : search constants that SPSA can tune. A normal build makes them compile-time constants;
// a build with -DKC_TUNE turns each into a UCI spin option of the same name.
#pragma once

#ifdef KC_TUNE
#include <vector>
struct Tunable { const char* name; int value, min, max; };
std::vector<Tunable*>& tunables();
struct TuneReg { explicit TuneReg(Tunable* t) { tunables().push_back(t); } };
#define TUNE(n, v, lo, hi) inline Tunable tp_##n{#n, v, lo, hi}; inline TuneReg tr_##n(&tp_##n);
#define P(n) (tp_##n.value)
#else
#define TUNE(n, v, lo, hi) constexpr int tp_##n = v;
#define P(n) (tp_##n)
#endif

TUNE(RfpMargin, 64, 30, 140)
TUNE(RfpDepth, 7, 4, 12)
TUNE(RazorMargin, 273, 120, 500)
TUNE(NmpBase, 4, 2, 6)
TUNE(NmpDepthDiv, 3, 2, 6)
TUNE(NmpEvalDiv, 197, 100, 400)
TUNE(NmpStaticMul, 21, 5, 40)
TUNE(NmpStaticBase, 140, 50, 300)
TUNE(ProbcutMargin, 200, 100, 350)
TUNE(FutBase, 108, 40, 220)
TUNE(FutMul, 94, 40, 180)
TUNE(HistPrune, 3070, 1000, 5000)
TUNE(SeeQuiet, 28, 10, 60)
TUNE(SeeNoisy, 97, 40, 160)
TUNE(SeMul16, 30, 12, 64)
TUNE(DextMargin, 19, 5, 40)
TUNE(LmrBase100, 78, 30, 120)
TUNE(LmrDiv100, 220, 150, 350)
TUNE(LmrHistQuiet, 7917, 4000, 16000)
TUNE(LmrHistNoisy, 6209, 3000, 12000)
TUNE(AspDelta, 13, 6, 30)
TUNE(QsFutMargin, 174, 60, 300)
TUNE(QsSee, 20, 0, 80)
TUNE(BonusMul, 17, 8, 32)
TUNE(BonusMax, 1562, 800, 2500)
TUNE(EvalHistMul, 7, 2, 16)
