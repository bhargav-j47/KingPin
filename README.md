# Chess Engine & NNUE Extension

This is an extension to my 1st-year chess game project, adding an intelligent NNUE-based engine that is significantly stronger than the original simple alpha-beta pruning bot. Well  most of extension work is done using antigravity.

* **What I built from scratch :**
  * Chess game logic, legal move rules, and FEN handling ([src/core/game.py](src/core/game.py))
  * Pygame UI, board rendering, sound effects, and move input ([src/core/chessgame.py](src/core/chessgame.py), [main.py](main.py))
  * Simple alpha-beta pruning bot with handcrafted piece-square tables ([src/engine/aiplayer.py](src/engine/aiplayer.py))
  * Initial Keras MLP / NNUE prototype ([src/training/NNUE.py](src/training/NNUE.py), [src/engine/nnueai.py](src/engine/nnueai.py))

* **What was built using Antigravity:**
  * Better neural architecture: dual-perspective **16-bucket King-Bucketed HalfKP NNUE** (`12,288 -> 256 -> 64 -> 32 -> 1`) with a learnable piece-square baseline and bounded positional residual ([src/training/NNUE.py](src/training/NNUE.py))
  * GPU training pipeline on PyTorch (`cuda`) over `2,000,000` Stockfish-evaluated positions from `data/chessData.csv`
  * Porting the NNUE evaluation and bitboard search to 64-bit AVX2/FMA C++ ([src/engine/nnue_engine.cpp](src/engine/nnue_engine.cpp) → `src/engine/nnue_engine.dll`) for **~737,000+ nodes/sec** without breaking `src/core/game.py` or `src/core/chessgame.py`
  * UI upgrades in [src/core/chessgame.py](src/core/chessgame.py): pre-game setup screen (color, opponent, max AI thinking time), auto-flipped board with human at the bottom, last-move highlight, and castling/check fixes
  * Parallel **RL self-play training** ([src/training/rl_train.py](src/training/rl_train.py)): multiprocessing C++ self-play (`src/engine/nnue_engine.dll`) + TD-Leaf search-bootstrapped targets + 50% `data/chessData.csv` replay mix + GPU fine-tuning + automated gating match with graceful stop (`q` or `Ctrl+C`)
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
pip install -r requirements.txt
python main.py
```
Optional CLI flags:
```powershell
python main.py --opponent nnueplayer --color black --time 6
```

### Train the NNUE Model (Supervised)
```powershell
python src/training/NNUE.py --rows 2000000 --epochs 10 --batch-size 8192
```
This trains on `data/chessData.csv` (using CUDA if available) and exports `weights/nnue_model.pt`, `weights/nnue_weights.npz`, and `weights/nnue_weights.bin`.

### Run Parallel RL Self-Play Training
```powershell
python src/training/rl_train.py --workers 12
```
Runs indefinitely across multiple CPU processes (`src/engine/nnue_engine.dll` self-play) + GPU fine-tuning (`cuda`) + automated gating matches. Press **`q`** (or `Ctrl+C`) at any time to finish the current batch, test the candidate weights, save them if they score `>= 50%`, and exit cleanly.

### Run Stockfish Elo Gauntlet
```powershell
python tests/elo_test.py --time-per-move 4.0 --start-elo 1900 --games-per-elo 2 --workers 2
```

### Recompile the C++ Engine
**Windows (64-bit MinGW-w64):**
```powershell
x86_64-w64-mingw32-g++ -O3 -std=c++17 -mavx2 -mfma -shared -static -static-libgcc -static-libstdc++ -o src/engine/nnue_engine.dll src/engine/nnue_engine.cpp
```

**Linux (GCC / Clang):**
```bash
g++ -O3 -std=c++17 -mavx2 -mfma -shared -fPIC -o src/engine/nnue_engine.so src/engine/nnue_engine.cpp
```
