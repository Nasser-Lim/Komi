# Komi

Komi is a UCI chess engine written from scratch in C++17 by Taewoo Lim (Korea). It contains no code from other engines.

Komi is AI assisted: the code was written with AI coding agents (Claude) under the author's direction.

## Download

The Windows and Linux builds are on the Releases page. They need a CPU with AVX2. The network is inside the executable, so there are no extra files.

| File | System |
| --- | --- |
| `komi-1.0-windows-x64-avx2.exe` | Windows 64-bit |
| `komi-1.0-linux-x64-avx2` | Linux 64-bit (static) |

## UCI options

| Option | Default | Meaning |
| --- | --- | --- |
| `Hash` | 256 | Hash table size in MB |
| `Threads` | 1 | Search threads (Lazy SMP) |
| `Move Overhead` | 30 | Time in ms kept back on every move |
| `EvalFile` | `<internal>` | Load another network file |
| `UseNNUE` | true | `false` switches to the older handcrafted evaluation |

Komi has no opening book, no pondering and no tablebase support.

## How it works

- **Board**: bitboards, magic bitboards generated at startup, Zobrist hashing.
- **Search**: iterative deepening, aspiration windows, PVS, transposition table, null-move pruning, reverse futility pruning, razoring, ProbCut, late move reductions and pruning, futility and SEE pruning, singular extensions with multi-cut, internal iterative reduction, killers, counter moves, butterfly, capture and continuation histories, pawn correction history, Lazy SMP.
- **Evaluation**: a (768->512)x2->1 NNUE with 8 output buckets by piece count, mirrored inputs, SCReLU and int16 quantisation, updated incrementally.

## Training data

The network was trained with the trainer in this repository (`tools/train_gpu.py`) on Komi's own self-play games only, 181 million positions. No Stockfish or Leela data, evaluations or weights were used.

The first self-play games were played with the handcrafted evaluation. Its weights were fitted with `tools/tuner.cpp` on the public zurichess `quiet-labeled.v7` set plus Komi self-play positions.

## Build

Linux or MinGW:

```
make ARCH=x86-64-v3   # portable AVX2 build
make                  # build for this machine
```

Visual Studio 2022:

```
cmake -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release
```

`komi bench` prints a node count that identifies the version, and the speed. Komi 1.0 gives 1132590 nodes.

The network file is `nets/r5-512m.bin`. `python tools/embed_net.py nets/r5-512m.bin src/net_default.h` writes it into the source.

## License

MIT, see `LICENSE`.
