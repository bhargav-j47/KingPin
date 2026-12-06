# Chess Engine & NNUE Extension

This is an extension to my 1st-year chess game project, adding an intelligent NNUE-based engine that is significantly stronger than the original simple alpha-beta pruning bot. Well  most of extension work is done using antigravity.

* **What I built from scratch :**
  * Chess game logic, legal move rules, and FEN handling ([game.py](game.py))
  * Pygame UI, board rendering, sound effects, and move input ([chessgame.py](chessgame.py))
  * Simple alpha-beta pruning bot with handcrafted piece-square tables ([aiplayer.py](aiplayer.py))
  * Initial Keras MLP / NNUE prototype ([NNUE.py](NNUE.py), [nnueai.py](nnueai.py))

* **What was built using Antigravity:**
  * Better neural architecture: dual-perspective **16-bucket King-Bucketed HalfKP NNUE** (`12,288 -> 256 -> 64 -> 32 -> 1`) with a learnable piece-square baseline and bounded positional residual ([NNUE.py](NNUE.py))
  * GPU training pipeline on PyTorch (`cuda`) over `2,000,000` Stockfish-evaluated positions from `chessData.csv`
  * Porting the NNUE evaluation and bitboard search to 64-bit AVX2/FMA C++ ([nnue_engine.cpp](nnue_engine.cpp) → `nnue_engine.dll`) for **~737,000+ nodes/sec** without breaking `game.py` or `chessgame.py`
  * UI upgrades in [chessgame.py](chessgame.py): pre-game setup screen (color, opponent, max AI thinking time), auto-flipped board with human at the bottom, last-move highlight, and castling/check fixes
  * Parallel **RL self-play training** ([rl_train.py](rl_train.py)): multiprocessing C++ self-play (`nnue_engine.dll`) + TD-Leaf search-bootstrapped targets + 50% `chessData.csv` replay mix + GPU fine-tuning + automated gating match with graceful stop (`q` or `Ctrl+C`)
  * This readme :)
---

## Engine Rating (Elo)

Tested in a 6-game gauntlet against **Stockfish 19** (`UCI_LimitStrength = true`) with `nnueai` set to **`2.0s/move`** (`min_depth=2`):

| Opponent | NNUE as White | NNUE as Black | Score |
|---|---|---|---|
| Stockfish 19 @ **1900 Elo** | Win (Checkmate, 75 plies) | Win (Checkmate, 70 plies) | **2.0 / 2.0** |
| Stockfish 19 @ **2100 Elo** | Draw / Unfinished (160 plies) | Win (Checkmate, 94 plies) | **1.5 / 2.0** |
| Stockfish 19 @ **2300 Elo** | Draw (Threefold, 133 plies) | Win (Checkmate, 102 plies) | **1.5 / 2.0** |
| **Total** | | | **5.0 / 6.0 (+4 =2 -0)** |

* **Estimated Rating**: **`~2300+ Elo`** at `2.0s/move` (up from `~1400–1450 Elo` in the initial `game.py`-based Python search and `~1850–1900 Elo` in the `python-chess` Python search).
* **Baseline Comparison**: Beats [aiplayer.py](aiplayer.py) (`depth=2` middlegame / `depth=4` endgame) decisively.

---

## Features

### NNUE & Search Engine ([nnue_engine.cpp](nnue_engine.cpp), [nnueai.py](nnueai.py))
* **16-Bucket King-Bucketed HalfKP NNUE**: Captures king safety, pawn shields, and piece coordination relative to each king's zone, anchored by exact material values so positional scores never cause unforced piece blunders.
* **Incremental Accumulator + AVX2/FMA**: Updates the `256`-wide hidden accumulators incrementally on `push_move`/`pop_move` and runs the MLP forward pass with AVX2/FMA intrinsics.
* **64-Bit Bitboard Search (`~737k nps`)**: Reaches `depth 8–12` in middlegame and `depth 16` in endgames within `2.0s`.
* **Modern Alpha-Beta Pruning & Ordering**:
  * Iterative Deepening + Aspiration Windows
  * Principal Variation Search (PVS)
  * Persistent 1M-entry Zobrist Transposition Table (`G_TT`)
  * Bitboard Static Exchange Evaluation (SEE), MVV-LVA, Killer Moves, and History Heuristic
  * Quiescence Search (captures, promotions, check evasions, SEE pruning, delta pruning)
  * Check Extensions, Null-Move Pruning (NMP), Late Move Reductions (LMR), Futility Pruning, and Razoring
* **GM Opening Book**: Curated grandmaster opening lines (`1. e4`, `1. d4`, `1. c4`, `1. Nf3` and main replies) for varied openings in `0.00s` with zero Elo loss.
* **Drop-In Compatibility**: [nnueai.py](nnueai.py) keeps `getbestmove(gs)` and `Bestmove(gs)` compatible with `game.Gamestate`, with automatic fallback to the Python bitboard search if `nnue_engine.dll` is not present.

### Frontend ([chessgame.py](chessgame.py))
* **One-Time Pre-Game Setup**: Choose **Play As** (`White` / `Black`), **Opponent** (`NNUE AI` / `Classic AI`), and **Max AI Time** (`2s`, `4s`, `6s`, `10s`) before starting.
* **Auto-Flipped Board**: Always places the human player's pieces at the bottom.
* **Visual Highlights & Audio**: Last-move highlight, legal-move highlights, check highlight, undo (`Z`), and move/capture/notification sounds.

---

## How to Run

### Play the Game
```powershell
python chessgame.py
```
Optional CLI flags:
```powershell
python chessgame.py --opponent nnueplayer --color black --time 6
```

### Train the NNUE Model (Supervised)
```powershell
python NNUE.py --rows 2000000 --epochs 10 --batch-size 8192
```
This trains on `chessData.csv` (using CUDA if available) and exports `nnue_model.pt`, `nnue_weights.npz`, and `nnue_weights.bin`.

### Run Parallel RL Self-Play Training
```powershell
python rl_train.py
```
Runs indefinitely across multiple CPU processes (`nnue_engine.dll` self-play) + GPU fine-tuning (`cuda`) + automated gating matches. Press **`q`** (or `Ctrl+C`) at any time to finish the current batch, test the candidate weights, save them if they score `>= 50%`, and exit cleanly.

### Recompile the C++ Engine
**Windows (64-bit MinGW-w64):**
```powershell
x86_64-w64-mingw32-g++ -O3 -std=c++17 -mavx2 -mfma -shared -static -static-libgcc -static-libstdc++ -o nnue_engine.dll nnue_engine.cpp
```

**Linux (GCC / Clang):**
```bash
g++ -O3 -std=c++17 -mavx2 -mfma -shared -fPIC -o nnue_engine.so nnue_engine.cpp
```
