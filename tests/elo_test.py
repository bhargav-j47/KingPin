import argparse
import ctypes
import multiprocessing as mp
import os
import signal
import sys
import time

import chess
import chess.engine

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(TESTS_DIR)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

ENGINE_DIR = os.path.join(ROOT_DIR, 'src', 'engine')
WEIGHTS_DIR = os.path.join(ROOT_DIR, 'weights')
DLL_EXT = '.dll' if os.name == 'nt' else ('.dylib' if sys.platform == 'darwin' else '.so')
ENGINE_LIB = os.path.join(ENGINE_DIR, f'nnue_engine{DLL_EXT}')
BIN_WEIGHTS = os.path.join(WEIGHTS_DIR, 'nnue_weights.bin')

DEFAULT_SF_PATH = os.path.join(TESTS_DIR, 'stockfish', 'stockfish.exe')

from src.engine.nnueai import _GM_OPENING_LINES

_DLL = None


def _init_worker(lib_path: str, bin_path: str):
    global _DLL
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    dll = ctypes.CDLL(lib_path)
    dll.nnue_init.argtypes = [ctypes.c_char_p]
    dll.nnue_init.restype = ctypes.c_int
    dll.nnue_best_move.argtypes = [
        ctypes.c_char_p, ctypes.c_double, ctypes.c_int, ctypes.c_int,
        ctypes.c_char_p, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_longlong)
    ]
    dll.nnue_best_move.restype = ctypes.c_int
    if dll.nnue_init(bin_path.encode('utf-8')) != 0:
        raise RuntimeError(f"Failed to load NNUE weights: {bin_path}")
    _DLL = dll


def _cpp_move(fen: str, time_limit: float, max_depth: int = 16, min_depth: int = 2):
    out_uci = ctypes.create_string_buffer(16)
    sc = ctypes.c_int()
    dp = ctypes.c_int()
    nd = ctypes.c_longlong()
    rc = _DLL.nnue_best_move(
        fen.encode('utf-8'), float(time_limit), int(max_depth), int(min_depth),
        out_uci, ctypes.byref(sc), ctypes.byref(dp), ctypes.byref(nd)
    )
    if rc != 0:
        return None, 0, 0, 0
    return out_uci.value.decode('utf-8'), sc.value, dp.value, nd.value


def _play_single_game(args):
    game_idx, elo, nnue_is_white, nnue_time, sf_time, sf_path, max_plies, max_depth = args
    engine = chess.engine.SimpleEngine.popen_uci(sf_path)
    engine.configure({"Threads": 1, "UCI_LimitStrength": True, "UCI_Elo": elo})

    board = chess.Board()
    line = _GM_OPENING_LINES[(game_idx // 2) % len(_GM_OPENING_LINES)]
    for uci in line[:6]:
        mv = chess.Move.from_uci(uci)
        if mv in board.legal_moves:
            board.push(mv)
        else:
            break

    depths = []
    nps_list = []
    t0 = time.perf_counter()

    try:
        for _ in range(max_plies):
            if board.is_game_over(claim_draw=True):
                break
            nnue_turn = (board.turn == chess.WHITE and nnue_is_white) or (board.turn == chess.BLACK and not nnue_is_white)
            if nnue_turn:
                t_mv0 = time.perf_counter()
                uci, _, dp, nd = _cpp_move(board.fen(), nnue_time, max_depth=max_depth)
                dt_mv = max(1e-4, time.perf_counter() - t_mv0)
                if uci is None:
                    break
                mv = chess.Move.from_uci(uci)
                if mv not in board.legal_moves:
                    break
                depths.append(dp)
                nps_list.append(nd / dt_mv)
                board.push(mv)
            else:
                res = engine.play(board, chess.engine.Limit(time=sf_time))
                board.push(res.move)
    finally:
        engine.quit()

    elapsed = time.perf_counter() - t0
    outcome = board.outcome(claim_draw=True)
    if outcome is None:
        score = 0.5
        status = f"Unfinished ({board.ply()} plies)"
    elif outcome.winner is None:
        score = 0.5
        status = f"Draw ({outcome.termination.name}, {board.ply()} plies)"
    else:
        won = (outcome.winner == chess.WHITE and nnue_is_white) or (outcome.winner == chess.BLACK and not nnue_is_white)
        score = 1.0 if won else 0.0
        status = f"{'NNUE won' if won else 'Stockfish won'} ({outcome.termination.name}, {board.ply()} plies)"

    avg_d = sum(depths) / len(depths) if depths else 0.0
    avg_nps = sum(nps_list) / len(nps_list) if nps_list else 0.0
    return {
        "game_idx": game_idx,
        "elo": elo,
        "color": "White" if nnue_is_white else "Black",
        "score": score,
        "status": status,
        "avg_depth": avg_d,
        "avg_nps": avg_nps,
        "elapsed": elapsed,
    }


def main():
    parser = argparse.ArgumentParser(description="Parallel Stockfish Elo Gauntlet for C++ NNUE")
    parser.add_argument("--time-per-move", type=float, default=10.0, help="NNUE time per move in seconds (default: 10.0)")
    parser.add_argument("--sf-time", type=float, default=0.20, help="Stockfish time per move in seconds (default: 0.20)")
    parser.add_argument("--start-elo", type=int, default=2100, help="Starting Stockfish UCI_Elo (default: 2100)")
    parser.add_argument("--step-elo", type=int, default=200, help="Elo increment per level (default: 200)")
    parser.add_argument("--max-elo", type=int, default=3190, help="Maximum Stockfish UCI_Elo (default: 3190)")
    parser.add_argument("--games-per-elo", type=int, default=2, help="Games per Elo level, played simultaneously (default: 2)")
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker processes (default: 4)")
    parser.add_argument("--max-plies", type=int, default=160, help="Max plies per game (default: 160)")
    parser.add_argument("--max-depth", type=int, default=16, help="Max search depth for NNUE (default: 16)")
    parser.add_argument("--sf-path", type=str, default=DEFAULT_SF_PATH, help="Path to Stockfish executable")
    parser.add_argument("--stop-on-loss", action="store_true", help="Stop if NNUE loses any single game; default stops when match score < 50%%")
    args = parser.parse_args()

    if not os.path.exists(args.sf_path):
        raise FileNotFoundError(f"Stockfish executable not found: {args.sf_path}")
    if not os.path.exists(ENGINE_LIB):
        raise FileNotFoundError(f"C++ engine library not found: {ENGINE_LIB}")

    print(
        f"[ELO TEST] time_per_move={args.time_per_move}s | start_elo={args.start_elo} | "
        f"step={args.step_elo} | games_per_elo={args.games_per_elo} | workers={args.workers}",
        flush=True,
    )

    overall_results = []
    elo = args.start_elo
    workers = max(1, min(args.workers, args.games_per_elo))

    while elo <= args.max_elo:
        print(f"\n=== Testing vs Stockfish 19 @ {elo} Elo ({args.games_per_elo} simultaneous games) ===", flush=True)
        tasks = [
            (i, elo, (i % 2 == 0), args.time_per_move, args.sf_time, args.sf_path, args.max_plies, args.max_depth)
            for i in range(args.games_per_elo)
        ]

        with mp.Pool(processes=workers, initializer=_init_worker, initargs=(ENGINE_LIB, BIN_WEIGHTS)) as pool:
            level_res = pool.map(_play_single_game, tasks)

        level_score = 0.0
        any_loss = False
        for r in level_res:
            level_score += r["score"]
            if r["score"] == 0.0:
                any_loss = True
            print(
                f"  Game {r['game_idx'] + 1} (NNUE={r['color']}): {r['score']} | {r['status']} | "
                f"avg_depth={r['avg_depth']:.1f} | {r['avg_nps']:,.0f} nps | {r['elapsed']:.1f}s",
                flush=True,
            )

        overall_results.append((elo, level_score, args.games_per_elo))
        print(f"Level {elo} summary: {level_score:.1f} / {args.games_per_elo}", flush=True)

        if (args.stop_on_loss and any_loss) or (level_score < args.games_per_elo / 2.0):
            print(f"\n[ELO TEST] Stopped at {elo} Elo (score={level_score:.1f}/{args.games_per_elo}).", flush=True)
            break

        elo += args.step_elo

    print("\n=== Final Elo Gauntlet Report ===", flush=True)
    for e, sc, g in overall_results:
        print(f"  SF {e}: {sc:.1f} / {g}", flush=True)


if __name__ == "__main__":
    mp.freeze_support()
    main()
