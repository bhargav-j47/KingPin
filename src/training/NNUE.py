import argparse
import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

_SRC_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.dirname(os.path.dirname(_SRC_DIR))
_WEIGHTS_DIR = os.path.join(_ROOT_DIR, 'weights')
_DATA_DIR = os.path.join(_ROOT_DIR, 'data')

# Piece index mapping from White's perspective (0..5 White, 6..11 Black)
PIECE_TO_IDX = {
    'P': 0, 'N': 1, 'B': 2, 'R': 3, 'Q': 4, 'K': 5,
    'p': 6, 'n': 7, 'b': 8, 'r': 9, 'q': 10, 'k': 11,
}

# Initial piece values in pawns (0.5x because pst(stm) - pst(opp) doubles symmetric diff)
INIT_PIECE_PAWNS = np.array(
    [1.0, 3.2, 3.3, 5.0, 9.0, 0.0, -1.0, -3.2, -3.3, -5.0, -9.0, 0.0],
    dtype=np.float32,
)

MAX_PIECES = 32
NUM_KING_BUCKETS = 16  # 4 rank-pairs x 4 file-pairs
HALF_KP_FEATURES = NUM_KING_BUCKETS * 768  # 12,288
PAD_IDX = HALF_KP_FEATURES
PAD_PST_IDX = 768
MAX_PAWNS = 15.0


def king_bucket(sq: int) -> int:
    """Map square 0..63 to one of 16 king buckets (4 rank pairs x 4 file pairs)."""
    r = sq >> 3
    c = sq & 7
    return (r >> 1) * 4 + (c >> 1)


def parse_eval(ev) -> float:
    """Parse Evaluation column from chessData.csv into White-perspective centipawns."""
    s = str(ev).replace('\ufeff', '').replace('+', '').strip()
    if not s or s.lower() == 'nan':
        return 0.0
    if '#' in s:
        s = s.replace('#', '')
        try:
            mate_in = int(s)
        except ValueError:
            return 0.0
        if mate_in >= 0:
            return float(max(1500, 2000 - 10 * mate_in))
        return float(min(-1500, -2000 + 10 * abs(mate_in)))
    try:
        return float(int(s))
    except ValueError:
        try:
            return float(s)
        except ValueError:
            return 0.0


def encode_fen(fen: str):
    """
    Encode a FEN string into dual-perspective King-Bucketed HalfKP indices (12,288),
    base 768 piece-square indices, and side-to-move castling flags.
    """
    parts = fen.split(' ')
    pos = parts[0]
    turn = parts[1] if len(parts) > 1 else 'w'
    castle_str = parts[2] if len(parts) > 2 else '-'

    w_pst = np.full(MAX_PIECES, PAD_PST_IDX, dtype=np.int16)
    b_pst = np.full(MAX_PIECES, PAD_PST_IDX, dtype=np.int16)

    sq = 0
    count = 0
    wk_sq = 60
    bk_sq = 4

    for ch in pos:
        if ch == '/':
            continue
        if '1' <= ch <= '8':
            sq += ord(ch) - 48
        else:
            p_idx = PIECE_TO_IDX.get(ch)
            if p_idx is not None and count < MAX_PIECES and sq < 64:
                if ch == 'K':
                    wk_sq = sq
                elif ch == 'k':
                    bk_sq = sq
                w_pst[count] = p_idx * 64 + sq
                b_pst[count] = ((p_idx + 6) % 12) * 64 + (sq ^ 56)
                count += 1
            sq += 1

    w_bucket_off = king_bucket(wk_sq) * 768
    b_bucket_off = king_bucket(bk_sq ^ 56) * 768

    w_kp = np.full(MAX_PIECES, PAD_IDX, dtype=np.int16)
    b_kp = np.full(MAX_PIECES, PAD_IDX, dtype=np.int16)
    w_kp[:count] = w_pst[:count] + w_bucket_off
    b_kp[:count] = b_pst[:count] + b_bucket_off

    wk = 1.0 if 'K' in castle_str else 0.0
    wq = 1.0 if 'Q' in castle_str else 0.0
    bk = 1.0 if 'k' in castle_str else 0.0
    bq = 1.0 if 'q' in castle_str else 0.0

    is_white = (turn == 'w')
    if is_white:
        castle = np.array([wk, wq, bk, bq], dtype=np.float32)
        return w_kp, b_kp, w_pst, b_pst, castle, True
    else:
        castle = np.array([bk, bq, wk, wq], dtype=np.float32)
        return b_kp, w_kp, b_pst, w_pst, castle, False


def load_dataset(csv_path: str, nrows: int = 2_000_000):
    """Load and encode FEN/Evaluation pairs into compact NumPy arrays (targets in pawns)."""
    t0 = time.time()
    print(f"Loading up to {nrows:,} rows from {csv_path}...")
    df = pd.read_csv(csv_path, nrows=nrows)
    n = len(df)

    stm_kp = np.full((n, MAX_PIECES), PAD_IDX, dtype=np.int16)
    opp_kp = np.full((n, MAX_PIECES), PAD_IDX, dtype=np.int16)
    stm_pst = np.full((n, MAX_PIECES), PAD_PST_IDX, dtype=np.int16)
    opp_pst = np.full((n, MAX_PIECES), PAD_PST_IDX, dtype=np.int16)
    castle_all = np.zeros((n, 4), dtype=np.float32)
    y_pawns = np.zeros(n, dtype=np.float32)

    fens = df['FEN'].tolist()
    evals = df['Evaluation'].tolist()

    valid = 0
    for i in range(n):
        fen = fens[i]
        if not isinstance(fen, str) or ' ' not in fen:
            continue
        try:
            sk, ok, sp, op, castle, is_white = encode_fen(fen)
            cp = parse_eval(evals[i])
            cp_stm = cp if is_white else -cp
            stm_kp[valid] = sk
            opp_kp[valid] = ok
            stm_pst[valid] = sp
            opp_pst[valid] = op
            castle_all[valid] = castle
            y_pawns[valid] = np.clip(cp_stm / 100.0, -MAX_PAWNS, MAX_PAWNS)
            valid += 1
        except Exception:
            continue

    print(f"Encoded {valid:,} positions in {time.time() - t0:.1f}s")
    return (
        stm_kp[:valid],
        opp_kp[:valid],
        stm_pst[:valid],
        opp_pst[:valid],
        castle_all[:valid],
        y_pawns[:valid],
    )


class NNUE(nn.Module):
    """
    Dual-perspective King-Bucketed HalfKP NNUE:
      - Sparse 12,288 (16 king buckets x 768) -> 256 accumulator (shared weights)
      - Concat [acc_stm, acc_opp, castle(4)] -> 64 -> 32 -> 1 (bounded +-4.0 pawns)
      - Plus learnable 768-feature piece-square baseline initialized to standard material
    """

    def __init__(self, hidden_size: int = 256):
        super().__init__()
        self.hidden_size = hidden_size
        self.embed = nn.EmbeddingBag(HALF_KP_FEATURES + 1, hidden_size, mode='sum', padding_idx=PAD_IDX)
        self.embed_bias = nn.Parameter(torch.zeros(hidden_size))
        self.fc2 = nn.Linear(hidden_size * 2 + 4, 64)
        self.fc3 = nn.Linear(64, 32)
        self.out = nn.Linear(32, 1)

        self.pst = nn.EmbeddingBag(769, 1, mode='sum', padding_idx=PAD_PST_IDX)

        nn.init.normal_(self.embed.weight[:HALF_KP_FEATURES], std=0.05)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        with torch.no_grad():
            self.embed.weight[PAD_IDX].zero_()
            for p_idx in range(12):
                val = float(INIT_PIECE_PAWNS[p_idx]) * 0.5
                self.pst.weight[p_idx * 64 : (p_idx + 1) * 64, 0] = val
            self.pst.weight[PAD_PST_IDX].zero_()

    def forward(
        self,
        stm_kp: torch.Tensor,
        opp_kp: torch.Tensor,
        stm_pst: torch.Tensor,
        opp_pst: torch.Tensor,
        castle: torch.Tensor,
    ) -> torch.Tensor:
        acc_stm = torch.clamp(self.embed(stm_kp) + self.embed_bias, 0.0, 1.0)
        acc_opp = torch.clamp(self.embed(opp_kp) + self.embed_bias, 0.0, 1.0)
        x = torch.cat([acc_stm, acc_opp, castle], dim=1)
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        pos_eval = 4.0 * torch.tanh(self.out(x))
        mat_eval = self.pst(stm_pst) - self.pst(opp_pst)
        return (pos_eval + mat_eval).squeeze(-1)


def export_weights(model: NNUE, npz_path: str):
    """Export model weights to a lightweight .npz file for fast pure-NumPy inference."""
    state = {
        'W1': model.embed.weight[:HALF_KP_FEATURES].detach().cpu().numpy().astype(np.float32),
        'b1': model.embed_bias.detach().cpu().numpy().astype(np.float32),
        'pst': model.pst.weight[:768, 0].detach().cpu().numpy().astype(np.float32),
        'W2': model.fc2.weight.detach().cpu().numpy().T.astype(np.float32),
        'b2': model.fc2.bias.detach().cpu().numpy().astype(np.float32),
        'W3': model.fc3.weight.detach().cpu().numpy().T.astype(np.float32),
        'b3': model.fc3.bias.detach().cpu().numpy().astype(np.float32),
        'W_out': model.out.weight.detach().cpu().numpy().T.astype(np.float32),
        'b_out': model.out.bias.detach().cpu().numpy().astype(np.float32),
        'arch': np.array([1], dtype=np.int32),  # 1 = HalfKP 16-bucket
    }
    np.savez(npz_path, **state)
    print(f"Exported pure-NumPy weights to {npz_path}")
    bin_path = npz_path.rsplit('.', 1)[0] + '.bin'
    export_bin_weights(state, bin_path)


def export_bin_weights(state: dict, bin_path: str):
    """Export raw little-endian float32 weights for nnue_engine.dll."""
    import struct
    with open(bin_path, 'wb') as f:
        f.write(struct.pack('<III', 0x4E4E5545, int(state.get('arch', [1])[0]), int(state['b1'].shape[0])))
        f.write(np.ascontiguousarray(state['W1'], dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(state['b1'], dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(state['pst'], dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(state['W2'].T, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(state['b2'], dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(state['W3'].T, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(state['b3'], dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(state['W_out'].T, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(state['b_out'], dtype=np.float32).tobytes())
    print(f"Exported C++ binary weights to {bin_path}")


def train(
    data_path: str = os.path.join(_DATA_DIR, 'chessData.csv'),
    nrows: int = 2_000_000,
    epochs: int = 10,
    batch_size: int = 8192,
    lr: float = 3e-3,
    val_split: float = 0.05,
    pt_path: str = os.path.join(_WEIGHTS_DIR, 'nnue_model.pt'),
    npz_path: str = os.path.join(_WEIGHTS_DIR, 'nnue_weights.npz'),
    resume_pt: str = '',
):
    os.makedirs(os.path.dirname(os.path.abspath(pt_path)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(npz_path)), exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Training HalfKP NNUE on device: {device}")

    stm_kp, opp_kp, stm_pst, opp_pst, castle_all, y_pawns = load_dataset(data_path, nrows=nrows)

    n = len(y_pawns)
    rng = np.random.default_rng(42)
    perm = rng.permutation(n)
    val_n = max(1, int(n * val_split))
    val_idx = perm[:val_n]
    train_idx = perm[val_n:]

    train_ds = TensorDataset(
        torch.from_numpy(stm_kp[train_idx].astype(np.int64)),
        torch.from_numpy(opp_kp[train_idx].astype(np.int64)),
        torch.from_numpy(stm_pst[train_idx].astype(np.int64)),
        torch.from_numpy(opp_pst[train_idx].astype(np.int64)),
        torch.from_numpy(castle_all[train_idx]),
        torch.from_numpy(y_pawns[train_idx]),
    )
    val_ds = TensorDataset(
        torch.from_numpy(stm_kp[val_idx].astype(np.int64)),
        torch.from_numpy(opp_kp[val_idx].astype(np.int64)),
        torch.from_numpy(stm_pst[val_idx].astype(np.int64)),
        torch.from_numpy(opp_pst[val_idx].astype(np.int64)),
        torch.from_numpy(castle_all[val_idx]),
        torch.from_numpy(y_pawns[val_idx]),
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False)

    model = NNUE(hidden_size=256).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)
    criterion = nn.SmoothL1Loss(beta=1.0)

    best_val_mae = float('inf')

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        train_loss_sum = 0.0
        train_count = 0
        for b_sk, b_ok, b_sp, b_op, b_cas, b_y in train_loader:
            b_sk = b_sk.to(device)
            b_ok = b_ok.to(device)
            b_sp = b_sp.to(device)
            b_op = b_op.to(device)
            b_cas = b_cas.to(device)
            b_y = b_y.to(device)

            optimizer.zero_grad(set_to_none=True)
            pred = model(b_sk, b_ok, b_sp, b_op, b_cas)
            loss = criterion(pred, b_y)
            loss.backward()
            optimizer.step()

            bs = b_y.size(0)
            train_loss_sum += loss.item() * bs
            train_count += bs

        scheduler.step()

        model.eval()
        val_mae_sum = 0.0
        val_count = 0
        with torch.no_grad():
            for b_sk, b_ok, b_sp, b_op, b_cas, b_y in val_loader:
                b_sk = b_sk.to(device)
                b_ok = b_ok.to(device)
                b_sp = b_sp.to(device)
                b_op = b_op.to(device)
                b_cas = b_cas.to(device)
                b_y = b_y.to(device)

                pred = model(b_sk, b_ok, b_sp, b_op, b_cas)
                val_mae_sum += torch.abs(pred - b_y).sum().item() * 100.0
                val_count += b_y.size(0)

        train_loss = train_loss_sum / train_count
        val_mae_cp = val_mae_sum / val_count
        dt = time.time() - t0
        print(
            f"Epoch {epoch:2d}/{epochs} | "
            f"train_loss={train_loss:.4f} | val_cp_mae={val_mae_cp:.1f} cp | {dt:.1f}s"
        )

        if val_mae_cp < best_val_mae:
            best_val_mae = val_mae_cp
            torch.save(model.state_dict(), pt_path)
            export_weights(model, npz_path)

    print(f"Training complete. Best val_cp_mae={best_val_mae:.1f} cp")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train HalfKP Chess NNUE on chessData.csv')
    parser.add_argument('--data', type=str, default=os.path.join(_DATA_DIR, 'chessData.csv'))
    parser.add_argument('--rows', type=int, default=2_000_000)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=8192)
    parser.add_argument('--lr', type=float, default=3e-3)
    parser.add_argument('--pt-out', type=str, default=os.path.join(_WEIGHTS_DIR, 'nnue_model.pt'))
    parser.add_argument('--npz-out', type=str, default=os.path.join(_WEIGHTS_DIR, 'nnue_weights.npz'))
    args = parser.parse_args()

    train(
        data_path=args.data,
        nrows=args.rows,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        pt_path=args.pt_out,
        npz_path=args.npz_out,
    )
