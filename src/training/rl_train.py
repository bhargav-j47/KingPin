import argparse
import ctypes
import multiprocessing as mp
import os
import random
import shutil
import signal
import sys
import time

import chess
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

_TRAIN_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(os.path.dirname(_TRAIN_DIR))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.training.NNUE import MAX_PAWNS, MAX_PIECES, NNUE, PAD_IDX, PAD_PST_IDX, encode_fen, export_weights, parse_eval
from src.engine.nnueai import _GM_OPENING_LINES

ENGINE_DIR = os.path.join(ROOT_DIR, 'src', 'engine')
WEIGHTS_DIR = os.path.join(ROOT_DIR, 'weights')
DATA_DIR = os.path.join(ROOT_DIR, 'data')
DLL_EXT = '.dll' if os.name == 'nt' else ('.dylib' if sys.platform == 'darwin' else '.so')
ENGINE_LIB = os.path.join(ENGINE_DIR, f'nnue_engine{DLL_EXT}')

_W_DLL = None
_W_DLL_B = None
_STOP_REQUESTED = False


def _load_dll_handle(lib_path: str, bin_path: str):
    dll = ctypes.CDLL(lib_path)
    dll.nnue_init.argtypes = [ctypes.c_char_p]
    dll.nnue_init.restype = ctypes.c_int
    dll.nnue_best_move.argtypes = [
        ctypes.c_char_p, ctypes.c_double, ctypes.c_int, ctypes.c_int,
        ctypes.c_char_p, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_longlong)
    ]
    dll.nnue_best_move.restype = ctypes.c_int
    if dll.nnue_init(bin_path.encode('utf-8')) != 0:
        raise RuntimeError(f"Failed to initialize {lib_path} with {bin_path}")
    return dll


def _worker_init_selfplay(lib_path: str, bin_path: str):
    global _W_DLL
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    _W_DLL = _load_dll_handle(lib_path, bin_path)


def _worker_init_gate(lib_a: str, bin_a: str, lib_b: str, bin_b: str):
    global _W_DLL, _W_DLL_B
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    _W_DLL = _load_dll_handle(lib_a, bin_a)
    _W_DLL_B = _load_dll_handle(lib_b, bin_b)


def _cpp_best_move(dll, fen: str, time_limit: float, max_depth: int = 12, min_depth: int = 2):
    out_uci = ctypes.create_string_buffer(16)
    sc = ctypes.c_int()
    dp = ctypes.c_int()
    nd = ctypes.c_longlong()
    rc = dll.nnue_best_move(
        fen.encode('utf-8'), float(time_limit), int(max_depth), int(min_depth),
        out_uci, ctypes.byref(sc), ctypes.byref(dp), ctypes.byref(nd)
    )
    if rc != 0:
        return None, 0
    return out_uci.value.decode('utf-8'), sc.value


def _play_selfplay_game(args):
    seed, time_per_move, max_plies = args
    rng = random.Random(seed)
    board = chess.Board()

    # Play 2..6 plies from a random GM opening line for diverse training positions
    line = rng.choice(_GM_OPENING_LINES)
    book_plies = rng.randint(2, min(6, len(line)))
    for i in range(book_plies):
        mv = chess.Move.from_uci(line[i])
        if mv in board.legal_moves:
            board.push(mv)
        else:
            break

    # Optional 1-ply random perturbation (15% chance) to explore off-book positions
    if rng.random() < 0.15 and not board.is_game_over(claim_draw=True):
        legal = list(board.legal_moves)
        if legal:
            board.push(rng.choice(legal))

    samples = []  # (fen, is_white, search_cp)
    for _ in range(max_plies):
        if board.is_game_over(claim_draw=True):
            break

        # Small exploration noise in early moves (ply < 10)
        if board.ply() < 10 and rng.random() < 0.08:
            legal = list(board.legal_moves)
            mv = rng.choice(legal)
            board.push(mv)
            continue

        uci, score_cp = _cpp_best_move(_W_DLL, board.fen(), time_per_move)
        if uci is None:
            break
        mv = chess.Move.from_uci(uci)
        if mv not in board.legal_moves:
            break

        # Record non-trivial positions (avoid mate-in-N outliers)
        if abs(score_cp) < 1500:
            samples.append((board.fen(), board.turn == chess.WHITE, float(score_cp)))

        board.push(mv)

    outcome = board.outcome(claim_draw=True)
    if outcome is None or outcome.winner is None:
        white_res = 0.0
    elif outcome.winner == chess.WHITE:
        white_res = 1.0
    else:
        white_res = -1.0

    # TD-Leaf bootstrapped target: 70% deep search eval + 30% game outcome
    rows = []
    for fen, is_white, search_cp in samples:
        stm_outcome_cp = (white_res if is_white else -white_res) * 1000.0
        target_cp = 0.70 * search_cp + 0.30 * stm_outcome_cp
        rows.append((fen, round(target_cp, 1)))
    return rows, white_res


def _play_gate_game(args):
    idx, time_per_move, max_plies = args
    cand_is_white = (idx % 2 == 0)
    rng = random.Random(10000 + idx // 2)
    board = chess.Board()

    line = _GM_OPENING_LINES[(idx // 2) % len(_GM_OPENING_LINES)]
    for i in range(min(4, len(line))):
        mv = chess.Move.from_uci(line[i])
        if mv in board.legal_moves:
            board.push(mv)

    for _ in range(max_plies):
        if board.is_game_over(claim_draw=True):
            break
        cand_turn = (board.turn == chess.WHITE and cand_is_white) or (board.turn == chess.BLACK and not cand_is_white)
        dll = _W_DLL_B if cand_turn else _W_DLL
        uci, _ = _cpp_best_move(dll, board.fen(), time_per_move)
        if uci is None:
            break
        mv = chess.Move.from_uci(uci)
        if mv not in board.legal_moves:
            break
        board.push(mv)

    outcome = board.outcome(claim_draw=True)
    if outcome is None or outcome.winner is None:
        return 0.5
    cand_won = (outcome.winner == chess.WHITE and cand_is_white) or (outcome.winner == chess.BLACK and not cand_is_white)
    return 1.0 if cand_won else 0.0


def _check_stop_key():
    global _STOP_REQUESTED
    if _STOP_REQUESTED:
        return True
    if os.name == 'nt':
        import msvcrt
        while msvcrt.kbhit():
            ch = msvcrt.getwch()
            if ch.lower() == 'q':
                _STOP_REQUESTED = True
                print("\n[RL] 'q' pressed — will finish current step, evaluate/save if improved, and exit.")
                return True
    return False


def _encode_samples(fens, targets_cp):
    n = len(fens)
    stm_kp = np.full((n, MAX_PIECES), PAD_IDX, dtype=np.int16)
    opp_kp = np.full((n, MAX_PIECES), PAD_IDX, dtype=np.int16)
    stm_pst = np.full((n, MAX_PIECES), PAD_PST_IDX, dtype=np.int16)
    opp_pst = np.full((n, MAX_PIECES), PAD_PST_IDX, dtype=np.int16)
    castle_all = np.zeros((n, 4), dtype=np.float32)
    y_pawns = np.zeros(n, dtype=np.float32)

    valid = 0
    for fen, cp in zip(fens, targets_cp):
        try:
            sk, ok, sp, op, cas, _ = encode_fen(fen)
            stm_kp[valid] = sk
            opp_kp[valid] = ok
            stm_pst[valid] = sp
            opp_pst[valid] = op
            castle_all[valid] = cas
            y_pawns[valid] = np.clip(float(cp) / 100.0, -MAX_PAWNS, MAX_PAWNS)
            valid += 1
        except Exception:
            continue

    return stm_kp[:valid], opp_kp[:valid], stm_pst[:valid], opp_pst[:valid], castle_all[:valid], y_pawns[:valid]


def fine_tune_and_gate(
    replay_csv: str,
    anchor_csv: str,
    curr_pt: str,
    curr_npz: str,
    curr_bin: str,
    workers: int,
    epochs: int = 3,
    lr: float = 1e-4,
    gate_games: int = 20,
    gate_time: float = 0.12,
):
    if not os.path.exists(replay_csv):
        print("[RL] No replay buffer found; skipping training.")
        return False

    sp_df = pd.read_csv(replay_csv)
    if len(sp_df) < 100:
        print(f"[RL] Replay buffer too small ({len(sp_df)} rows); skipping training.")
        return False

    # Mix up to 50k recent self-play positions with equal anchor positions from chessData.csv
    sp_sample = sp_df.tail(50_000)
    sp_fens = sp_sample['FEN'].tolist()
    sp_cp = sp_sample['TargetCP'].tolist()

    if os.path.exists(anchor_csv):
        anc_df = pd.read_csv(anchor_csv, nrows=min(200_000, len(sp_sample) * 4))
        anc_df = anc_df.sample(n=min(len(sp_sample), len(anc_df)), random_state=int(time.time()) % 100000)
        for fen, ev in zip(anc_df['FEN'].tolist(), anc_df['Evaluation'].tolist()):
            parts = str(fen).split(' ')
            if len(parts) < 2:
                continue
            cp = parse_eval(ev)
            stm_cp = cp if parts[1] == 'w' else -cp
            sp_fens.append(fen)
            sp_cp.append(stm_cp)

    sk, ok, sp, op, cas, yp = _encode_samples(sp_fens, sp_cp)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[RL] Fine-tuning on {len(yp):,} mixed positions ({device}) for {epochs} epochs...")

    ds = TensorDataset(
        torch.from_numpy(sk.astype(np.int64)),
        torch.from_numpy(ok.astype(np.int64)),
        torch.from_numpy(sp.astype(np.int64)),
        torch.from_numpy(op.astype(np.int64)),
        torch.from_numpy(cas),
        torch.from_numpy(yp),
    )
    loader = DataLoader(ds, batch_size=2048, shuffle=True)

    model = NNUE(hidden_size=256).to(device)
    if os.path.exists(curr_pt):
        model.load_state_dict(torch.load(curr_pt, map_location=device, weights_only=True))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    criterion = nn.SmoothL1Loss(beta=1.0)

    for ep in range(1, epochs + 1):
        model.train()
        loss_sum, cnt = 0.0, 0
        for b_sk, b_ok, b_sp, b_op, b_cas, b_y in loader:
            optimizer.zero_grad(set_to_none=True)
            pred = model(b_sk.to(device), b_ok.to(device), b_sp.to(device), b_op.to(device), b_cas.to(device))
            loss = criterion(pred, b_y.to(device))
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * b_y.size(0)
            cnt += b_y.size(0)
        print(f"  [Fine-tune Ep {ep}/{epochs}] loss={loss_sum / cnt:.4f}")

    cand_pt = os.path.join(WEIGHTS_DIR, 'nnue_model_cand.pt')
    cand_npz = os.path.join(WEIGHTS_DIR, 'nnue_weights_cand.npz')
    cand_bin = os.path.join(WEIGHTS_DIR, 'nnue_weights_cand.bin')
    cand_lib = os.path.join(ENGINE_DIR, f'nnue_engine_cand{DLL_EXT}')

    torch.save(model.state_dict(), cand_pt)
    export_weights(model, cand_npz)
    shutil.copy2(ENGINE_LIB, cand_lib)

    # Gate candidate vs current using isolated DLL copies per worker
    print(f"[RL] Running {gate_games}-game gating match (candidate vs current, {gate_time}s/move)...")
    with mp.Pool(
        processes=workers,
        initializer=_worker_init_gate,
        initargs=(ENGINE_LIB, curr_bin, cand_lib, cand_bin),
    ) as pool:
        results = pool.map(_play_gate_game, [(i, gate_time, 140) for i in range(gate_games)])

    score = sum(results)
    win_rate = score / gate_games
    print(f"[RL] Gating result: candidate scored {score:.1f}/{gate_games} ({win_rate * 100:.1f}%)")

    promoted = False
    if win_rate >= 0.50:
        shutil.move(cand_pt, curr_pt)
        shutil.move(cand_npz, curr_npz)
        shutil.move(cand_bin, curr_bin)
        print("[RL] PROMOTED: New weights saved (scored >= 50% vs previous).")
        promoted = True
    else:
        for p in (cand_pt, cand_npz, cand_bin):
            if os.path.exists(p):
                os.remove(p)
        print("[RL] REJECTED: Kept previous weights (candidate scored < 50%).")

    if os.path.exists(cand_lib):
        try:
            os.remove(cand_lib)
        except OSError:
            pass
    return promoted


def main():
    global _STOP_REQUESTED
    parser = argparse.ArgumentParser(description="Parallel Multiprocessing RL Self-Play Trainer for NNUE")
    parser.add_argument("--workers", type=int, default=max(1, min(12, (os.cpu_count() or 4) - 2)))
    parser.add_argument("--games-per-iter", type=int, default=48)
    parser.add_argument("--move-time", type=float, default=0.08, help="Seconds per move in self-play")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--gate-games", type=int, default=20)
    parser.add_argument("--max-iters", type=int, default=0, help="0 = run indefinitely until 'q' or Ctrl+C")
    parser.add_argument("--replay-csv", type=str, default=os.path.join(DATA_DIR, "rl_replay_buffer.csv"))
    parser.add_argument("--anchor-csv", type=str, default=os.path.join(DATA_DIR, "chessData.csv"))
    args = parser.parse_args()

    os.makedirs(DATA_DIR, exist_ok=True)

    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    curr_pt = os.path.join(WEIGHTS_DIR, "nnue_model.pt")
    curr_npz = os.path.join(WEIGHTS_DIR, "nnue_weights.npz")
    curr_bin = os.path.join(WEIGHTS_DIR, "nnue_weights.bin")

    def _sigint_handler(signum, frame):
        global _STOP_REQUESTED
        _STOP_REQUESTED = True
        print("\n[RL] Ctrl+C received — finishing current batch, checking weights, and exiting cleanly...")

    signal.signal(signal.SIGINT, _sigint_handler)

    print(f"[RL] Starting parallel self-play: workers={args.workers}, games/iter={args.games_per_iter}, move_time={args.move_time}s")
    print("[RL] Press 'q' (or Ctrl+C) at any time to save improved weights and exit.")

    iteration = 0
    while not _STOP_REQUESTED:
        if args.max_iters > 0 and iteration >= args.max_iters:
            break
        iteration += 1
        t0 = time.time()
        base_seed = int(time.time() * 1000) % 1_000_000_000

        new_rows = []
        w_wins = d_cnt = b_wins = 0

        with mp.Pool(
            processes=args.workers,
            initializer=_worker_init_selfplay,
            initargs=(ENGINE_LIB, curr_bin),
        ) as pool:
            async_res = [
                pool.apply_async(_play_selfplay_game, ((base_seed + i, args.move_time, 140),))
                for i in range(args.games_per_iter)
            ]
            for r in async_res:
                while not r.ready():
                    if _check_stop_key():
                        break
                    time.sleep(0.1)
                if _STOP_REQUESTED and not r.ready():
                    break
                rows, res = r.get()
                new_rows.extend(rows)
                if res > 0:
                    w_wins += 1
                elif res < 0:
                    b_wins += 1
                else:
                    d_cnt += 1

        if new_rows:
            df_new = pd.DataFrame(new_rows, columns=["FEN", "TargetCP"])
            write_header = not os.path.exists(args.replay_csv)
            df_new.to_csv(args.replay_csv, mode='a', header=write_header, index=False)
            print(
                f"\n[RL Iter {iteration}] Generated {w_wins + d_cnt + b_wins} games "
                f"(W={w_wins}, D={d_cnt}, B={b_wins}) | {len(new_rows):,} positions in {time.time() - t0:.1f}s"
            )

        fine_tune_and_gate(
            replay_csv=args.replay_csv,
            anchor_csv=args.anchor_csv,
            curr_pt=curr_pt,
            curr_npz=curr_npz,
            curr_bin=curr_bin,
            workers=args.workers,
            epochs=args.epochs,
            lr=args.lr,
            gate_games=args.gate_games,
        )
        _check_stop_key()

    print("[RL] Exited cleanly.")


if __name__ == '__main__':
    mp.freeze_support()
    main()
