import ctypes
import os
import random
import sys
import time
import chess
import numpy as np

MATE_SCORE = 100000
EXACT, LOWER, UPPER = 0, 1, 2

PIECE_TO_IDX = {
    'P': 0, 'N': 1, 'B': 2, 'R': 3, 'Q': 4, 'K': 5,
    'p': 6, 'n': 7, 'b': 8, 'r': 9, 'q': 10, 'k': 11,
}

PIECE_VAL = {
    'P': 100, 'N': 320, 'B': 330, 'R': 500, 'Q': 900, 'K': 20000,
    'p': 100, 'n': 320, 'b': 330, 'r': 500, 'q': 900, 'k': 20000,
    '-': 0,
}

CHESS_PIECE_VAL = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 20000,
}

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.dirname(os.path.dirname(_BASE_DIR))
_WEIGHTS_DIR = os.path.join(_ROOT_DIR, 'weights')
_WEIGHTS_PATH = os.path.join(_WEIGHTS_DIR, 'nnue_weights.npz')
_BIN_WEIGHTS_PATH = os.path.join(_WEIGHTS_DIR, 'nnue_weights.bin')
_LIB_EXT = '.dll' if os.name == 'nt' else ('.dylib' if sys.platform == 'darwin' else '.so')
_DLL_PATH = os.path.join(_BASE_DIR, f'nnue_engine{_LIB_EXT}')
_WEIGHTS = None
_CPP_DLL = False  # False = uninitialized, None = unavailable, CDLL = loaded


def _load_cpp_engine():
    global _CPP_DLL
    if _CPP_DLL is not False:
        return _CPP_DLL
    if not (os.path.exists(_DLL_PATH) and os.path.exists(_BIN_WEIGHTS_PATH)):
        _CPP_DLL = None
        return None
    try:
        dll = ctypes.CDLL(_DLL_PATH)
        dll.nnue_init.argtypes = [ctypes.c_char_p]
        dll.nnue_init.restype = ctypes.c_int
        dll.nnue_best_move.argtypes = [
            ctypes.c_char_p, ctypes.c_double, ctypes.c_int, ctypes.c_int,
            ctypes.c_char_p, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_longlong)
        ]
        dll.nnue_best_move.restype = ctypes.c_int
        if dll.nnue_init(_BIN_WEIGHTS_PATH.encode('utf-8')) != 0:
            _CPP_DLL = None
            return None
        _CPP_DLL = dll
        return _CPP_DLL
    except Exception:
        _CPP_DLL = None
        return None

_PERSISTENT_TT = {}
_PERSISTENT_HISTORY = {}
_EVAL_CACHE = {}
_OPENING_BOOK = None


_GM_OPENING_LINES = [
    # 1. e4 e5 - Ruy Lopez (Morphy Defense & Berlin) - 9-10 moves deep
    ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5a4", "g8f6", "e1g1", "f8e7", "f1e1", "b7b5", "a4b3", "d7d6", "c2c3", "e8g8", "h2h3", "c6b8", "d2d4"],
    ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "g8f6", "e1g1", "f6e4", "d2d4", "e4d6", "b5c6", "d7c6", "d4e5", "d6f5", "d1d8", "e8d8"],
    # 1. e4 e5 - Italian Game (Giuoco Piano & Two Knights) - 9-10 moves deep
    ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5", "c2c3", "g8f6", "d2d3", "d7d6", "e1g1", "a7a6", "c4b3", "c5a7", "h2h3", "e8g8", "f1e1"],
    ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6", "d2d3", "f8e7", "e1g1", "e8g8", "c4b3", "d7d6", "c2c3", "c8e6", "b3c2", "d6d5"],
    # 1. e4 c5 - Sicilian Defense (Najdorf, Classical, Taimanov) - 9-10 moves deep
    ["e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4", "g8f6", "b1c3", "a7a6", "f1e2", "e7e5", "d4b3", "f8e7", "e1g1", "e8g8", "c1e3", "c8e6"],
    ["e2e4", "c7c5", "g1f3", "b8c6", "d2d4", "c5d4", "f3d4", "g8f6", "b1c3", "d7d6", "f1c4", "e7e6", "c1e3", "f8e7", "c4b3", "e8g8", "e1g1"],
    ["e2e4", "c7c5", "g1f3", "e7e6", "d2d4", "c5d4", "f3d4", "b8c6", "b1c3", "d8c7", "f1e2", "a7a6", "e1g1", "g8f6", "c1e3", "f8b4"],
    # 1. e4 e6 / c6 / d6 (French, Caro-Kann, Pirc 150 Attack) - 8-10 moves deep
    ["e2e4", "e7e6", "d2d4", "d7d5", "b1c3", "g8f6", "c1g5", "f8e7", "e4e5", "f6d7", "g5e7", "d8e7", "f2f4", "e8g8", "g1f3", "c7c5"],
    ["e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4", "c8f5", "e4g3", "f5g6", "h2h4", "h7h6", "g1f3", "b8d7", "h4h5", "g6h7", "f1d3", "h7d3", "d1d3"],
    ["e2e4", "d7d6", "d2d4", "g8f6", "b1c3", "g7g6", "c1e3", "f8g7", "d1d2", "e8g8", "f2f3", "c7c6", "e1c1", "b7b5", "h2h4", "h7h5"],
    # 1. d4 d5 - Queen's Gambit Declined & Slav - 9-10 moves deep
    ["d2d4", "d7d5", "c2c4", "e7e6", "b1c3", "g8f6", "c1g5", "f8e7", "e2e3", "e8g8", "g1f3", "h7h6", "g5h4", "b7b6", "c4d5", "f6d5", "h4e7", "d8e7"],
    ["d2d4", "d7d5", "c2c4", "c7c6", "g1f3", "g8f6", "b1c3", "d5c4", "a2a4", "c8f5", "e2e3", "e7e6", "f1c4", "f8b4", "e1g1", "e8g8"],
    # 1. d4 Nf6 - Nimzo-Indian & King's Indian Classical - 9-10 moves deep
    ["d2d4", "g8f6", "c2c4", "e7e6", "b1c3", "f8b4", "e2e3", "e8g8", "f1d3", "d7d5", "g1f3", "c7c5", "e1g1", "d5c4", "d3c4", "b8c6"],
    ["d2d4", "g8f6", "c2c4", "g7g6", "b1c3", "f8g7", "e2e4", "d7d6", "g1f3", "e8g8", "f1e2", "e7e5", "e1g1", "b8c6", "d4d5", "c6e7", "f3e1", "f6d7"],
    ["d2d4", "g8f6", "c2c4", "g7g6", "b1c3", "d7d5", "c4d5", "f6d5", "e2e4", "d5c3", "b2c3", "f8g7", "f1c4", "c7c5", "g1e2", "b8c6", "c1e3", "e8g8"],
    # 1. c4 & 1. Nf3 - English & Reti - 8-9 moves deep
    ["c2c4", "e7e5", "b1c3", "g8f6", "g1f3", "b8c6", "g2g3", "f8b4", "f1g2", "e8g8", "e1g1", "e5e4", "f3g5", "b4c3", "b2c3", "f8e8"],
    ["c2c4", "g8f6", "b1c3", "e7e6", "g1f3", "d7d5", "d2d4", "f8e7", "c1g5", "e8g8", "e2e3", "h7h6", "g5h4", "b7b6"],
    ["g1f3", "d7d5", "d2d4", "g8f6", "c2c4", "e7e6", "g2g3", "f8e7", "f1g2", "e8g8", "e1g1", "d5c4", "d1c2", "a7a6", "c2c4", "b7b5"],
]


def _get_opening_book():
    global _OPENING_BOOK
    if _OPENING_BOOK is not None:
        return _OPENING_BOOK
    book = {}
    for line in _GM_OPENING_LINES:
        b = chess.Board()
        for uci in line:
            mv = chess.Move.from_uci(uci)
            if mv not in b.legal_moves:
                break
            key = b._transposition_key()
            book.setdefault(key, set()).add(mv)
            b.push(mv)
    _OPENING_BOOK = {k: tuple(v) for k, v in book.items()}
    return _OPENING_BOOK


def _king_bucket(sq: int) -> int:
    r = sq >> 3
    c = sq & 7
    return (r >> 1) * 4 + (c >> 1)


def _load_weights():
    global _WEIGHTS
    if _WEIGHTS is not None:
        return _WEIGHTS
    if not os.path.exists(_WEIGHTS_PATH):
        raise FileNotFoundError(
            f"NNUE weights not found at {_WEIGHTS_PATH}. Run 'python NNUE.py' first to train and export weights."
        )
    data = np.load(_WEIGHTS_PATH)
    _WEIGHTS = {
        'W1': data['W1'],
        'b1': data['b1'],
        'pst': data['pst'],
        'W2': data['W2'],
        'b2': data['b2'],
        'W3': data['W3'],
        'b3': data['b3'],
        'W_out': data['W_out'],
        'b_out': data['b_out'],
        'arch': int(data['arch'][0]) if 'arch' in data else 0,
    }
    return _WEIGHTS


def _eval_from_indices(w_pst, b_pst, wk_sq: int, bk_sq_flipped: int, is_white: bool, wk: float, wq: float, bk: float, bq: float, mat_white: int) -> int:
    w = _load_weights()
    W1 = w['W1']
    b1 = w['b1']
    pst = w['pst']

    if w['arch'] == 1:
        w_off = _king_bucket(wk_sq) * 768
        b_off = _king_bucket(bk_sq_flipped) * 768
        w_kp = [idx + w_off for idx in w_pst]
        b_kp = [idx + b_off for idx in b_pst]
        acc_w = np.clip(W1[w_kp].sum(axis=0) + b1, 0.0, 1.0)
        acc_b = np.clip(W1[b_kp].sum(axis=0) + b1, 0.0, 1.0)
        pos_scale = 4.0
        pos_clamp = 220
    else:
        acc_w = np.clip(W1[w_pst].sum(axis=0) + b1, 0.0, 1.0)
        acc_b = np.clip(W1[b_pst].sum(axis=0) + b1, 0.0, 1.0)
        pos_scale = 3.0
        pos_clamp = 150

    pst_w = float(pst[w_pst].sum())
    pst_b = float(pst[b_pst].sum())

    if is_white:
        castle = np.array([wk, wq, bk, bq], dtype=np.float32)
        h1 = np.concatenate([acc_w, acc_b, castle])
        nnue_mat_pawns = pst_w - pst_b
        mat_cp = mat_white
    else:
        castle = np.array([bk, bq, wk, wq], dtype=np.float32)
        h1 = np.concatenate([acc_b, acc_w, castle])
        nnue_mat_pawns = pst_b - pst_w
        mat_cp = -mat_white

    h2 = np.maximum(h1 @ w['W2'] + w['b2'], 0.0)
    h3 = np.maximum(h2 @ w['W3'] + w['b3'], 0.0)
    pos_pawns = pos_scale * float(np.tanh((h3 @ w['W_out'] + w['b_out'])[0]))

    nnue_total_cp = int((pos_pawns + nnue_mat_pawns) * 100.0)
    positional_cp = max(-pos_clamp, min(pos_clamp, nnue_total_cp - mat_cp))
    return mat_cp + positional_cp


def _gs_castling_flags(gs):
    """Derive true castling rights from Gamestate move history & board (since getValidmoves mutates castle_fen)."""
    b = gs.board
    wk = (not gs.wcastled) and len(gs.wkingmoves) == 0 and b[7][4] == 'K' and b[7][7] == 'R' and not any(m.startrow == 7 and m.startcol == 7 for m in gs.wrookmoves)
    wq = (not gs.wcastled) and len(gs.wkingmoves) == 0 and b[7][4] == 'K' and b[7][0] == 'R' and not any(m.startrow == 7 and m.startcol == 0 for m in gs.wrookmoves)
    bk = (not gs.bcastled) and len(gs.bkingmoves) == 0 and b[0][4] == 'k' and b[0][7] == 'r' and not any(m.startrow == 0 and m.startcol == 7 for m in gs.brookmoves)
    bq = (not gs.bcastled) and len(gs.bkingmoves) == 0 and b[0][4] == 'k' and b[0][0] == 'r' and not any(m.startrow == 0 and m.startcol == 0 for m in gs.brookmoves)
    return wk, wq, bk, bq


def nnue_eval(gs) -> int:
    """Evaluate a game.Gamestate from side-to-move's perspective in centipawns."""
    wk, wq, bk, bq = _gs_castling_flags(gs)
    eval_key = (
        tuple(tuple(r) for r in gs.board),
        gs.whitetomove,
        wk, wq, bk, bq,
    )
    cached = _EVAL_CACHE.get(eval_key)
    if cached is not None:
        return cached

    w_pst = []
    b_pst = []
    mat_white = 0
    wk_sq = 60
    bk_sq = 4

    for row in range(8):
        brow = gs.board[row]
        base_sq = row * 8
        for col in range(8):
            ch = brow[col]
            if ch != '-':
                p_idx = PIECE_TO_IDX[ch]
                sq = base_sq + col
                if ch == 'K':
                    wk_sq = sq
                elif ch == 'k':
                    bk_sq = sq
                w_pst.append(p_idx * 64 + sq)
                b_pst.append(((p_idx + 6) % 12) * 64 + (sq ^ 56))
                if ch.isupper():
                    if ch != 'K':
                        mat_white += PIECE_VAL[ch]
                else:
                    if ch != 'k':
                        mat_white -= PIECE_VAL[ch]

    score_cp = _eval_from_indices(
        w_pst, b_pst, wk_sq, bk_sq ^ 56, gs.whitetomove,
        1.0 if wk else 0.0,
        1.0 if wq else 0.0,
        1.0 if bk else 0.0,
        1.0 if bq else 0.0,
        mat_white,
    )
    if len(_EVAL_CACHE) > 250_000:
        _EVAL_CACHE.clear()
    _EVAL_CACHE[eval_key] = score_cp
    return score_cp


def nnue_eval_board(board: chess.Board) -> int:
    """Fast bitboard NNUE evaluation for python-chess Board (side-to-move perspective)."""
    tkey = board._transposition_key()
    cached = _EVAL_CACHE.get(tkey)
    if cached is not None:
        return cached

    w_pst = []
    b_pst = []
    mat_white = 0
    occ_w = board.occupied_co[chess.WHITE]

    bb = board.occupied
    while bb:
        lsb = bb & -bb
        csq = lsb.bit_length() - 1
        bb ^= lsb
        pt = board.piece_type_at(csq)
        is_w = bool(occ_w & lsb)
        p_idx = (pt - 1) if is_w else (pt + 5)
        w_sq = csq ^ 56
        w_pst.append(p_idx * 64 + w_sq)
        b_pst.append(((p_idx + 6) % 12) * 64 + csq)
        if pt != chess.KING:
            val = CHESS_PIECE_VAL[pt]
            mat_white += val if is_w else -val

    wk_csq = board.king(chess.WHITE)
    bk_csq = board.king(chess.BLACK)
    wk_sq = (wk_csq ^ 56) if wk_csq is not None else 60
    bk_sq_flipped = bk_csq if bk_csq is not None else 60

    cr = board.castling_rights
    score_cp = _eval_from_indices(
        w_pst, b_pst, wk_sq, bk_sq_flipped, board.turn == chess.WHITE,
        1.0 if (cr & chess.BB_H1) else 0.0,
        1.0 if (cr & chess.BB_A1) else 0.0,
        1.0 if (cr & chess.BB_H8) else 0.0,
        1.0 if (cr & chess.BB_A8) else 0.0,
        mat_white,
    )
    if len(_EVAL_CACHE) > 250_000:
        _EVAL_CACHE.clear()
    _EVAL_CACHE[tkey] = score_cp
    return score_cp


def get_eval(fen, gs) -> int:
    """Compatibility helper returning side-to-move centipawn evaluation."""
    if gs.ischeckmate:
        return -MATE_SCORE
    if gs.isstalemate or gs.isdraw:
        return 0
    return nnue_eval(gs)


def _gamestate_to_board(gs) -> chess.Board:
    """Convert game.Gamestate to a python-chess Board cleanly without relying on gs.fen."""
    board = chess.Board(None)
    char_to_pt = {
        'P': (chess.PAWN, chess.WHITE), 'N': (chess.KNIGHT, chess.WHITE),
        'B': (chess.BISHOP, chess.WHITE), 'R': (chess.ROOK, chess.WHITE),
        'Q': (chess.QUEEN, chess.WHITE), 'K': (chess.KING, chess.WHITE),
        'p': (chess.PAWN, chess.BLACK), 'n': (chess.KNIGHT, chess.BLACK),
        'b': (chess.BISHOP, chess.BLACK), 'r': (chess.ROOK, chess.BLACK),
        'q': (chess.QUEEN, chess.BLACK), 'k': (chess.KING, chess.BLACK),
    }
    for row in range(8):
        brow = gs.board[row]
        crank = 7 - row
        for col in range(8):
            ch = brow[col]
            if ch != '-':
                pt, color = char_to_pt[ch]
                board.set_piece_at(chess.square(col, crank), chess.Piece(pt, color))

    board.turn = chess.WHITE if gs.whitetomove else chess.BLACK

    wk, wq, bk, bq = _gs_castling_flags(gs)
    cr = 0
    if wk:
        cr |= chess.BB_H1
    if wq:
        cr |= chess.BB_A1
    if bk:
        cr |= chess.BB_H8
    if bq:
        cr |= chess.BB_A8
    board.castling_rights = cr

    if getattr(gs, 'fenemp', '-') != '-':
        try:
            board.ep_square = chess.parse_square(gs.fenemp)
        except ValueError:
            board.ep_square = None

    return board


def _see(board: chess.Board, move: chess.Move) -> int:
    """Static Exchange Evaluation (SEE) on move.to_square in centipawns."""
    to_sq = move.to_square
    from_sq = move.from_square

    if board.is_en_passant(move):
        gain = [100]
    else:
        victim = board.piece_type_at(to_sq)
        if victim is None:
            return 0
        gain = [CHESS_PIECE_VAL[victim]]

    attacker_pt = board.piece_type_at(from_sq)
    if move.promotion:
        gain[0] += CHESS_PIECE_VAL[move.promotion] - 100
        attacker_pt = move.promotion

    occ = board.occupied ^ (1 << from_sq)
    if board.is_en_passant(move):
        ep_cap = to_sq - 8 if board.turn == chess.WHITE else to_sq + 8
        occ ^= (1 << ep_cap)

    side = not board.turn
    last_val = CHESS_PIECE_VAL[attacker_pt]

    # Precompute piece bitboards masked by remaining occupancy
    pawns = board.pawns
    knights = board.knights
    bishops = board.bishops
    rooks = board.rooks
    queens = board.queens
    kings = board.kings

    for _ in range(16):
        attackers = board.attackers_mask(side, to_sq, occ) if hasattr(board, 'attackers_mask') else 0
        # python-chess Board.attackers_mask takes (color, square, occupied=None) in 1.11+
        if not attackers:
            break

        # Find least valuable attacker
        picked_sq = -1
        picked_pt = chess.KING
        side_occ = board.occupied_co[side] & occ
        for pt in (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING):
            if pt == chess.PAWN:
                cand = attackers & pawns & side_occ
            elif pt == chess.KNIGHT:
                cand = attackers & knights & side_occ
            elif pt == chess.BISHOP:
                cand = attackers & bishops & side_occ
            elif pt == chess.ROOK:
                cand = attackers & rooks & side_occ
            elif pt == chess.QUEEN:
                cand = attackers & queens & side_occ
            else:
                cand = attackers & kings & side_occ
            if cand:
                picked_sq = (cand & -cand).bit_length() - 1
                picked_pt = pt
                break

        if picked_sq < 0:
            break

        gain.append(last_val - gain[-1])
        if max(-gain[-2], gain[-1]) < 0:
            break

        occ ^= (1 << picked_sq)
        last_val = CHESS_PIECE_VAL[picked_pt]
        side = not side

    for i in range(len(gain) - 1, 0, -1):
        gain[i - 1] = -max(-gain[i - 1], gain[i])
    return gain[0]


class _SearchTimeout(Exception):
    pass


class _Searcher:
    def __init__(self, time_limit: float = 6.0, max_depth: int = 12, min_depth: int = 2):
        self.time_limit = time_limit
        self.max_depth = max_depth
        self.min_depth = min_depth
        self.current_depth = 0
        self.start_time = 0.0
        self.nodes = 0
        self.tt = _PERSISTENT_TT
        self.killers = [[None, None] for _ in range(64)]
        self.history = _PERSISTENT_HISTORY

    def _check_time(self):
        if self.current_depth <= self.min_depth:
            return
        if (self.nodes & 511) == 0:
            if time.perf_counter() - self.start_time >= self.time_limit:
                raise _SearchTimeout()

    def _order_moves(self, board: chess.Board, moves, tt_move, ply: int):
        k1, k2 = self.killers[ply] if ply < 64 else (None, None)
        history = self.history
        turn = board.turn

        def score_move(m: chess.Move) -> int:
            if tt_move is not None and m == tt_move:
                return 10_000_000
            if board.is_capture(m):
                see_val = _see(board, m)
                if see_val >= 0:
                    return 2_000_000 + see_val
                return 100_000 + see_val  # losing captures after killers
            if m.promotion:
                return 1_500_000 + CHESS_PIECE_VAL[m.promotion]
            if k1 is not None and m == k1:
                return 900_000
            if k2 is not None and m == k2:
                return 800_000
            pt = board.piece_type_at(m.from_square)
            return history.get((turn, pt, m.to_square), 0)

        moves.sort(key=score_move, reverse=True)
        return moves

    def _quiesce(self, board: chess.Board, alpha: int, beta: int, ply: int, qdepth: int) -> int:
        self.nodes += 1
        self._check_time()

        in_check = board.is_check()
        if not in_check:
            stand_pat = nnue_eval_board(board)
            if stand_pat >= beta:
                return beta
            if stand_pat > alpha:
                alpha = stand_pat
            if qdepth <= 0:
                return alpha

        moves = list(board.generate_legal_moves())
        if not moves:
            return (-MATE_SCORE + ply) if in_check else 0

        if not in_check:
            tactical = [m for m in moves if board.is_capture(m) or m.promotion]
        else:
            tactical = moves  # search all check evasions

        if not tactical:
            return alpha

        tactical.sort(
            key=lambda m: (
                (CHESS_PIECE_VAL.get(board.piece_type_at(m.to_square), 100) * 10
                 - CHESS_PIECE_VAL.get(board.piece_type_at(m.from_square), 100))
                if board.is_capture(m) else (9000 if m.promotion else 0)
            ),
            reverse=True,
        )

        for m in tactical:
            if not in_check:
                if not m.promotion and _see(board, m) < 0:
                    continue
                gain = CHESS_PIECE_VAL.get(board.piece_type_at(m.to_square), 100) if board.is_capture(m) else 0
                if m.promotion:
                    gain += CHESS_PIECE_VAL[m.promotion] - 100
                if stand_pat + gain + 200 < alpha:
                    continue

            board.push(m)
            score = -self._quiesce(board, -beta, -alpha, ply + 1, qdepth - 1)
            board.pop()

            if score >= beta:
                return beta
            if score > alpha:
                alpha = score

        return alpha

    def _negamax(self, board: chess.Board, depth: int, ply: int, alpha: int, beta: int, allow_null: bool = True) -> int:
        self.nodes += 1
        self._check_time()

        if ply > 0 and (board.is_repetition(2) or board.halfmove_clock >= 100 or board.is_insufficient_material()):
            return 0

        in_check = board.is_check()
        if in_check and ply < 10:
            depth += 1

        if depth <= 0:
            return self._quiesce(board, alpha, beta, ply, qdepth=4)

        orig_alpha = alpha
        key = board._transposition_key()
        tt_entry = self.tt.get(key)
        tt_move = None
        if tt_entry is not None:
            t_depth, t_flag, t_score, tt_move = tt_entry
            if t_depth >= depth:
                if t_flag == EXACT:
                    return t_score
                elif t_flag == LOWER:
                    alpha = max(alpha, t_score)
                elif t_flag == UPPER:
                    beta = min(beta, t_score)
                if alpha >= beta:
                    return t_score

        is_pv = (beta - alpha) > 1
        static_eval = None

        # Razoring & Reverse Futility Pruning at low depths
        if not in_check and not is_pv and abs(beta) < MATE_SCORE - 100:
            static_eval = nnue_eval_board(board)
            if depth <= 2 and static_eval - 120 * depth >= beta:
                return static_eval - 120 * depth
            if depth == 1 and static_eval + 250 <= alpha:
                return self._quiesce(board, alpha, beta, ply, qdepth=4)

        # Null-Move Pruning
        if (
            allow_null
            and depth >= 3
            and ply > 0
            and not in_check
            and abs(beta) < MATE_SCORE - 100
            and bool(board.occupied_co[board.turn] & (board.knights | board.bishops | board.rooks | board.queens))
        ):
            board.push(chess.Move.null())
            null_score = -self._negamax(board, depth - 3, ply + 1, -beta, -beta + 1, allow_null=False)
            board.pop()
            if null_score >= beta:
                return beta

        moves = list(board.generate_legal_moves())
        if not moves:
            return (-MATE_SCORE + ply) if in_check else 0

        self._order_moves(board, moves, tt_move, ply)

        futility_prune = False
        if not in_check and not is_pv and depth <= 2 and abs(alpha) < MATE_SCORE - 100:
            if static_eval is None:
                static_eval = nnue_eval_board(board)
            if static_eval + 150 * depth <= alpha:
                futility_prune = True

        best_score = -MATE_SCORE - 1
        best_move = moves[0]
        searched = 0

        for m in moves:
            is_quiet = not board.is_capture(m) and not m.promotion
            if futility_prune and searched > 0 and is_quiet and not board.gives_check(m):
                continue

            board.push(m)
            searched += 1

            if searched == 1:
                score = -self._negamax(board, depth - 1, ply + 1, -beta, -alpha)
            else:
                # LMR + PVS
                reduction = 1 if (depth >= 3 and searched > 4 and is_quiet and not in_check and not board.is_check()) else 0
                score = -self._negamax(board, depth - 1 - reduction, ply + 1, -alpha - 1, -alpha)
                if score > alpha and reduction > 0:
                    score = -self._negamax(board, depth - 1, ply + 1, -alpha - 1, -alpha)
                if alpha < score < beta:
                    score = -self._negamax(board, depth - 1, ply + 1, -beta, -alpha)

            board.pop()

            if score > best_score:
                best_score = score
                best_move = m
            if score > alpha:
                alpha = score
            if alpha >= beta:
                if is_quiet and ply < 64:
                    if self.killers[ply][0] != m:
                        self.killers[ply][1] = self.killers[ply][0]
                        self.killers[ply][0] = m
                    hk = (board.turn, board.piece_type_at(m.from_square), m.to_square)
                    self.history[hk] = self.history.get(hk, 0) + depth * depth
                break

        if searched == 0:
            return alpha

        if len(self.tt) > 150_000:
            self.tt.clear()
        if best_score <= orig_alpha:
            flag = UPPER
        elif best_score >= beta:
            flag = LOWER
        else:
            flag = EXACT
        self.tt[key] = (depth, flag, best_score, best_move)
        return best_score

    def search(self, board: chess.Board):
        self.nodes = 0
        legal_moves = list(board.generate_legal_moves())
        if not legal_moves:
            return None

        _load_weights()
        self.start_time = time.perf_counter()

        if len(legal_moves) == 1:
            mv = legal_moves[0]
            print(f"[NNUE] move={mv.uci()} | forced (1 legal move) | time=0.00s")
            return mv

        root_key = board._transposition_key()

        # 0. Pick randomly from curated GM opening book for variety without losing Elo
        book_moves = _get_opening_book().get(root_key)
        if book_moves:
            valid_book = [mv for mv in book_moves if mv in legal_moves]
            if valid_book:
                mv = random.choice(valid_book)
                print(f"[NNUE] move={mv.uci()} | opening book ({len(valid_book)} options) | time=0.00s")
                return mv

        cached = self.tt.get(root_key)
        if cached is not None:
            c_depth, c_flag, c_score, c_move = cached
            if c_flag == EXACT and c_score >= MATE_SCORE - 100 and c_move in legal_moves:
                eval_str = f"+M{(MATE_SCORE - c_score + 1) // 2}"
                print(f"[NNUE] move={c_move.uci()} | cached mate depth={c_depth} | eval={eval_str} (stm) | time=0.00s")
                return c_move

        best_move = legal_moves[0]
        best_score = 0
        completed_depth = 0

        for depth in range(1, self.max_depth + 1):
            self.current_depth = depth
            try:
                if depth >= 4 and abs(best_score) < MATE_SCORE - 200:
                    delta = 50
                    alpha = best_score - delta
                    beta = best_score + delta
                else:
                    delta = MATE_SCORE
                    alpha = -MATE_SCORE - 1
                    beta = MATE_SCORE + 1

                while True:
                    self._order_moves(board, legal_moves, best_move, 0)
                    iter_best_move = legal_moves[0]
                    iter_best_score = -MATE_SCORE - 1
                    second_best_score = -MATE_SCORE - 1
                    cur_alpha = alpha

                    for idx, m in enumerate(legal_moves):
                        board.push(m)
                        if idx == 0:
                            score = -self._negamax(board, depth - 1, 1, -beta, -cur_alpha)
                        else:
                            score = -self._negamax(board, depth - 1, 1, -cur_alpha - 1, -cur_alpha)
                            if cur_alpha < score < beta:
                                score = -self._negamax(board, depth - 1, 1, -beta, -cur_alpha)
                        board.pop()

                        if score > iter_best_score:
                            second_best_score = iter_best_score
                            iter_best_score = score
                            iter_best_move = m
                        elif score > second_best_score:
                            second_best_score = score

                        if score > cur_alpha:
                            cur_alpha = score

                    if iter_best_score <= alpha and alpha > -MATE_SCORE:
                        delta *= 3
                        alpha = max(-MATE_SCORE - 1, iter_best_score - delta)
                    elif iter_best_score >= beta and beta < MATE_SCORE:
                        delta *= 3
                        beta = min(MATE_SCORE + 1, iter_best_score + delta)
                    else:
                        break

                best_move = iter_best_move
                best_score = iter_best_score
                completed_depth = depth
                self.tt[root_key] = (depth, EXACT, best_score, best_move)

                if abs(iter_best_score) >= MATE_SCORE - 100:
                    break
                if depth >= 3 and (iter_best_score - second_best_score) >= 250 and iter_best_score >= 150:
                    break
            except _SearchTimeout:
                break

        elapsed = time.perf_counter() - self.start_time
        if abs(best_score) >= MATE_SCORE - 100:
            mate_plies = MATE_SCORE - abs(best_score)
            sign = "+" if best_score > 0 else "-"
            eval_str = f"{sign}M{(mate_plies + 1) // 2}"
        else:
            eval_str = f"{best_score / 100.0:+.2f}"
        print(
            f"[NNUE] move={best_move.uci()} | depth={completed_depth} | "
            f"eval={eval_str} (stm) | nodes={self.nodes} | time={elapsed:.2f}s"
        )
        return best_move


def getbestmove(gs, time_limit: float = 6.0, max_depth: int = 16, min_depth: int = 2):
    """Find the best legal move for game.Gamestate using C++ AVX2 engine (or Python fallback)."""
    valid_moves = gs.getValidmoves()
    if not valid_moves:
        return None

    board = _gamestate_to_board(gs)

    if len(valid_moves) == 1:
        mv = valid_moves[0]
        print(f"[NNUE] move={mv.UCIname} | forced (1 legal move) | time=0.00s")
        return mv

    # Check curated GM opening book first
    book_moves = _get_opening_book().get(board._transposition_key())
    if book_moves:
        legal_c = set(board.generate_legal_moves())
        valid_book = [mv for mv in book_moves if mv in legal_c]
        if valid_book:
            c_mv = random.choice(valid_book)
            print(f"[NNUE] move={c_mv.uci()} | opening book ({len(valid_book)} options) | time=0.00s")
            uci4 = c_mv.uci()[:4]
            for mv in valid_moves:
                if mv.UCIname == uci4:
                    return mv

    dll = _load_cpp_engine()
    if dll is not None:
        out_uci = ctypes.create_string_buffer(16)
        sc = ctypes.c_int()
        dp = ctypes.c_int()
        nd = ctypes.c_longlong()
        t0 = time.perf_counter()
        rc = dll.nnue_best_move(
            board.fen().encode('utf-8'),
            float(time_limit),
            int(max_depth),
            int(min_depth),
            out_uci,
            ctypes.byref(sc),
            ctypes.byref(dp),
            ctypes.byref(nd),
        )
        elapsed = time.perf_counter() - t0
        if rc == 0:
            uci = out_uci.value.decode('utf-8')
            score = sc.value
            if abs(score) >= MATE_SCORE - 100:
                mate_plies = MATE_SCORE - abs(score)
                sign = "+" if score > 0 else "-"
                eval_str = f"{sign}M{(mate_plies + 1) // 2}"
            else:
                eval_str = f"{score / 100.0:+.2f}"
            print(
                f"[NNUE-C++] move={uci} | depth={dp.value} | "
                f"eval={eval_str} (stm) | nodes={nd.value} | time={elapsed:.2f}s"
            )
            uci4 = uci[:4]
            for mv in valid_moves:
                if mv.UCIname == uci4:
                    return mv

    # Python fallback
    searcher = _Searcher(time_limit=time_limit, max_depth=max_depth, min_depth=min_depth)
    c_move = searcher.search(board)
    if c_move is None:
        return valid_moves[0]

    uci4 = c_move.uci()[:4]
    for mv in valid_moves:
        if mv.UCIname == uci4:
            return mv
    return valid_moves[0]


class Bestmove:
    """Drop-in class interface compatible with aiplayer.Bestmove."""

    def __init__(self, gs1, time_limit: float = 6.0, max_depth: int = 16, min_depth: int = 2):
        self.bestmove = getbestmove(gs1, time_limit=time_limit, max_depth=max_depth, min_depth=min_depth)
