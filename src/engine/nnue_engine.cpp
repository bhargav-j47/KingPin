#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <immintrin.h>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

static constexpr int MATE_SCORE = 100000;
static constexpr int MAX_PLY = 64;
static constexpr int MAX_MOVES = 256;
static constexpr int HALF_KP = 16 * 768;  // 12288
static constexpr int HIDDEN = 256;

enum { WHITE = 0, BLACK = 1 };
enum { PAWN = 0, KNIGHT = 1, BISHOP = 2, ROOK = 3, QUEEN = 4, KING = 5 };
enum { TT_EXACT = 0, TT_LOWER = 1, TT_UPPER = 2 };

static constexpr int PIECE_VAL[6] = {100, 320, 330, 500, 900, 20000};

// ---------------------------------------------------------------------------
// NNUE Weights
// ---------------------------------------------------------------------------
struct Weights {
    bool loaded = false;
    uint32_t arch = 1;
    alignas(32) float W1[HALF_KP * HIDDEN];
    alignas(32) float b1[HIDDEN];
    alignas(32) float pst[768];
    alignas(32) float W2[64 * 516];
    alignas(32) float b2[64];
    alignas(32) float W3[32 * 64];
    alignas(32) float b3[32];
    alignas(32) float W_out[32];
    float b_out = 0.0f;
};

static Weights G_W;

// ---------------------------------------------------------------------------
// Attack Tables & Zobrist Keys
// ---------------------------------------------------------------------------
static uint64_t KNIGHT_ATK[64];
static uint64_t KING_ATK[64];
static uint64_t PAWN_ATK[2][64];
// Directions: 0:N(+8), 1:NE(+9), 2:E(+1), 3:NW(+7), 4:S(-8), 5:SW(-9), 6:W(-1), 7:SE(-7)
static uint64_t RAYS[8][64];

static uint64_t Z_PIECE[12][64];
static uint64_t Z_SIDE;
static uint64_t Z_CASTLE[16];
static uint64_t Z_EP[8];
static bool TABLES_INIT = false;

static inline uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void init_tables() {
    if (TABLES_INIT) return;
    TABLES_INIT = true;

    const int dr[8] = {1, 1, 0, 1, -1, -1, 0, -1};
    const int df[8] = {0, 1, 1, -1, 0, -1, -1, 1};
    const int kdr[8] = {2, 2, 1, 1, -1, -1, -2, -2};
    const int kdf[8] = {1, -1, 2, -2, 2, -2, 1, -1};

    for (int sq = 0; sq < 64; ++sq) {
        int r = sq >> 3, f = sq & 7;
        uint64_t ka = 0, nka = 0;
        for (int d = 0; d < 8; ++d) {
            int nr = r + dr[d], nf = f + df[d];
            if (nr >= 0 && nr < 8 && nf >= 0 && nf < 8)
                ka |= (1ULL << (nr * 8 + nf));
            int kr = r + kdr[d], kf = f + kdf[d];
            if (kr >= 0 && kr < 8 && kf >= 0 && kf < 8)
                nka |= (1ULL << (kr * 8 + kf));

            uint64_t ray = 0;
            int rr = r + dr[d], ff = f + df[d];
            while (rr >= 0 && rr < 8 && ff >= 0 && ff < 8) {
                ray |= (1ULL << (rr * 8 + ff));
                rr += dr[d];
                ff += df[d];
            }
            RAYS[d][sq] = ray;
        }
        KING_ATK[sq] = ka;
        KNIGHT_ATK[sq] = nka;

        uint64_t wp = 0, bp = 0;
        if (r + 1 < 8) {
            if (f - 1 >= 0) wp |= (1ULL << ((r + 1) * 8 + (f - 1)));
            if (f + 1 < 8)  wp |= (1ULL << ((r + 1) * 8 + (f + 1)));
        }
        if (r - 1 >= 0) {
            if (f - 1 >= 0) bp |= (1ULL << ((r - 1) * 8 + (f - 1)));
            if (f + 1 < 8)  bp |= (1ULL << ((r - 1) * 8 + (f + 1)));
        }
        PAWN_ATK[WHITE][sq] = wp;
        PAWN_ATK[BLACK][sq] = bp;
    }

    uint64_t seed = 0x123456789ABCDEF0ULL;
    for (int p = 0; p < 12; ++p)
        for (int sq = 0; sq < 64; ++sq)
            Z_PIECE[p][sq] = splitmix64(seed);
    Z_SIDE = splitmix64(seed);
    for (int i = 0; i < 16; ++i) Z_CASTLE[i] = splitmix64(seed);
    for (int i = 0; i < 8; ++i) Z_EP[i] = splitmix64(seed);
}

static inline uint64_t ray_pos(int dir, int sq, uint64_t occ) {
    uint64_t att = RAYS[dir][sq];
    uint64_t blk = att & occ;
    if (blk) {
        int b = __builtin_ctzll(blk);
        att ^= RAYS[dir][b];
    }
    return att;
}

static inline uint64_t ray_neg(int dir, int sq, uint64_t occ) {
    uint64_t att = RAYS[dir][sq];
    uint64_t blk = att & occ;
    if (blk) {
        int b = 63 - __builtin_clzll(blk);
        att ^= RAYS[dir][b];
    }
    return att;
}

static inline uint64_t rook_attacks(int sq, uint64_t occ) {
    return ray_pos(0, sq, occ) | ray_pos(2, sq, occ) | ray_neg(4, sq, occ) | ray_neg(6, sq, occ);
}

static inline uint64_t bishop_attacks(int sq, uint64_t occ) {
    return ray_pos(1, sq, occ) | ray_pos(3, sq, occ) | ray_neg(5, sq, occ) | ray_neg(7, sq, occ);
}

static inline uint64_t queen_attacks(int sq, uint64_t occ) {
    return rook_attacks(sq, occ) | bishop_attacks(sq, occ);
}

// ---------------------------------------------------------------------------
// Move Encoding (32-bit)
// bits 0..5: from, 6..11: to, 12..14: promo_pt (0=none, 1..4=N..Q),
// bit 15: is_ep, bit 16: is_castle, bit 17: is_capture
// ---------------------------------------------------------------------------
static inline uint32_t make_move(int from, int to, int promo = 0, bool ep = false, bool castle = false, bool cap = false) {
    return uint32_t(from) | (uint32_t(to) << 6) | (uint32_t(promo) << 12) |
           (uint32_t(ep) << 15) | (uint32_t(castle) << 16) | (uint32_t(cap) << 17);
}
static inline int mv_from(uint32_t m) { return m & 63; }
static inline int mv_to(uint32_t m) { return (m >> 6) & 63; }
static inline int mv_promo(uint32_t m) { return (m >> 12) & 7; }
static inline bool mv_is_ep(uint32_t m) { return (m >> 15) & 1; }
static inline bool mv_is_castle(uint32_t m) { return (m >> 16) & 1; }
static inline bool mv_is_cap(uint32_t m) { return (m >> 17) & 1; }

static inline int king_bucket_idx(int sq_flipped) {
    int r = sq_flipped >> 3;
    int c = sq_flipped & 7;
    return (r >> 1) * 4 + (c >> 1);
}

// ---------------------------------------------------------------------------
// Undo & Incremental NNUE State
// ---------------------------------------------------------------------------
struct UndoInfo {
    uint32_t move;
    int8_t captured;
    int8_t castling;
    int8_t ep_sq;
    int16_t halfmove;
    uint64_t hash;
    int mat_white;
    float pst_sum[2];
    alignas(32) float acc[2][HIDDEN];
};

struct Board {
    uint64_t bb[2][6];
    uint64_t occ[2];
    uint64_t all_occ;
    int8_t piece_at[64];
    int side;
    int castling;
    int ep_sq;
    int halfmove;
    int king_sq[2];
    uint64_t hash;

    int mat_white;
    float pst_sum[2];
    alignas(32) float acc[2][HIDDEN];

    uint64_t history_hashes[512];
    int hist_len;

    void recompute_acc(int c) {
        std::memcpy(acc[c], G_W.b1, sizeof(float) * HIDDEN);
        pst_sum[c] = 0.0f;
        int ksq_nnue = (c == WHITE) ? (king_sq[WHITE] ^ 56) : king_sq[BLACK];
        int bucket_off = (G_W.arch == 1) ? (king_bucket_idx(ksq_nnue) * 768) : 0;

        uint64_t u = all_occ;
        while (u) {
            int sq = __builtin_ctzll(u);
            u &= u - 1;
            int p = piece_at[sq];  // 0..11
            int pst_idx = (c == WHITE) ? (p * 64 + (sq ^ 56)) : (((p + 6) % 12) * 64 + sq);
            pst_sum[c] += G_W.pst[pst_idx];
            int kp_idx = pst_idx + bucket_off;
            const float* wrow = &G_W.W1[kp_idx * HIDDEN];
            for (int i = 0; i < HIDDEN; i += 8) {
                __m256 a = _mm256_load_ps(&acc[c][i]);
                __m256 w = _mm256_load_ps(&wrow[i]);
                _mm256_store_ps(&acc[c][i], _mm256_add_ps(a, w));
            }
        }
    }

    inline void acc_sub_add(int c, int old_pst, int new_pst, int bucket_off) {
        pst_sum[c] += G_W.pst[new_pst] - G_W.pst[old_pst];
        const float* wold = &G_W.W1[(old_pst + bucket_off) * HIDDEN];
        const float* wnew = &G_W.W1[(new_pst + bucket_off) * HIDDEN];
        for (int i = 0; i < HIDDEN; i += 8) {
            __m256 a = _mm256_load_ps(&acc[c][i]);
            a = _mm256_sub_ps(a, _mm256_load_ps(&wold[i]));
            a = _mm256_add_ps(a, _mm256_load_ps(&wnew[i]));
            _mm256_store_ps(&acc[c][i], a);
        }
    }

    inline void acc_sub(int c, int old_pst, int bucket_off) {
        pst_sum[c] -= G_W.pst[old_pst];
        const float* wold = &G_W.W1[(old_pst + bucket_off) * HIDDEN];
        for (int i = 0; i < HIDDEN; i += 8) {
            __m256 a = _mm256_load_ps(&acc[c][i]);
            a = _mm256_sub_ps(a, _mm256_load_ps(&wold[i]));
            _mm256_store_ps(&acc[c][i], a);
        }
    }

    inline void acc_add(int c, int new_pst, int bucket_off) {
        pst_sum[c] += G_W.pst[new_pst];
        const float* wnew = &G_W.W1[(new_pst + bucket_off) * HIDDEN];
        for (int i = 0; i < HIDDEN; i += 8) {
            __m256 a = _mm256_load_ps(&acc[c][i]);
            a = _mm256_add_ps(a, _mm256_load_ps(&wnew[i]));
            _mm256_store_ps(&acc[c][i], a);
        }
    }

    bool parse_fen(const char* fen) {
        std::memset(bb, 0, sizeof(bb));
        occ[0] = occ[1] = all_occ = 0;
        std::memset(piece_at, -1, sizeof(piece_at));
        side = WHITE;
        castling = 0;
        ep_sq = -1;
        halfmove = 0;
        mat_white = 0;
        hist_len = 0;
        king_sq[WHITE] = 4;
        king_sq[BLACK] = 60;

        int r = 7, f = 0;
        const char* p = fen;
        while (*p && *p != ' ') {
            char ch = *p++;
            if (ch == '/') {
                --r;
                f = 0;
            } else if (ch >= '1' && ch <= '8') {
                f += (ch - '0');
            } else {
                int sq = r * 8 + f;
                int c = (ch >= 'a') ? BLACK : WHITE;
                int pt = -1;
                char lc = (ch >= 'a') ? ch : (ch + 32);
                if (lc == 'p') pt = PAWN;
                else if (lc == 'n') pt = KNIGHT;
                else if (lc == 'b') pt = BISHOP;
                else if (lc == 'r') pt = ROOK;
                else if (lc == 'q') pt = QUEEN;
                else if (lc == 'k') pt = KING;
                if (pt >= 0 && sq >= 0 && sq < 64) {
                    int idx = c * 6 + pt;
                    bb[c][pt] |= (1ULL << sq);
                    occ[c] |= (1ULL << sq);
                    piece_at[sq] = idx;
                    if (pt == KING) king_sq[c] = sq;
                    else mat_white += (c == WHITE) ? PIECE_VAL[pt] : -PIECE_VAL[pt];
                }
                ++f;
            }
        }
        all_occ = occ[WHITE] | occ[BLACK];
        if (*p == ' ') ++p;
        side = (*p == 'b') ? BLACK : WHITE;
        while (*p && *p != ' ') ++p;
        if (*p == ' ') ++p;
        while (*p && *p != ' ') {
            if (*p == 'K') castling |= 1;
            else if (*p == 'Q') castling |= 2;
            else if (*p == 'k') castling |= 4;
            else if (*p == 'q') castling |= 8;
            ++p;
        }
        if (*p == ' ') ++p;
        if (*p && *p != '-') {
            int ef = p[0] - 'a';
            int er = p[1] - '1';
            if (ef >= 0 && ef < 8 && er >= 0 && er < 8) ep_sq = er * 8 + ef;
        }
        while (*p && *p != ' ') ++p;
        if (*p == ' ') {
            ++p;
            halfmove = std::atoi(p);
        }

        hash = 0;
        for (int sq = 0; sq < 64; ++sq) {
            if (piece_at[sq] >= 0) hash ^= Z_PIECE[piece_at[sq]][sq];
        }
        if (side == BLACK) hash ^= Z_SIDE;
        hash ^= Z_CASTLE[castling];
        if (ep_sq >= 0) hash ^= Z_EP[ep_sq & 7];

        if (G_W.loaded) {
            recompute_acc(WHITE);
            recompute_acc(BLACK);
        }
        return true;
    }

    inline bool is_sq_attacked(int sq, int by_color) const {
        if (PAWN_ATK[by_color ^ 1][sq] & bb[by_color][PAWN]) return true;
        if (KNIGHT_ATK[sq] & bb[by_color][KNIGHT]) return true;
        if (KING_ATK[sq] & bb[by_color][KING]) return true;
        uint64_t bq = bb[by_color][BISHOP] | bb[by_color][QUEEN];
        if (bishop_attacks(sq, all_occ) & bq) return true;
        uint64_t rq = bb[by_color][ROOK] | bb[by_color][QUEEN];
        if (rook_attacks(sq, all_occ) & rq) return true;
        return false;
    }

    inline bool in_check() const {
        return is_sq_attacked(king_sq[side], side ^ 1);
    }

    inline uint64_t attackers_to(int sq, uint64_t occ_mask) const {
        return (PAWN_ATK[BLACK][sq] & bb[WHITE][PAWN]) |
               (PAWN_ATK[WHITE][sq] & bb[BLACK][PAWN]) |
               (KNIGHT_ATK[sq] & (bb[WHITE][KNIGHT] | bb[BLACK][KNIGHT])) |
               (KING_ATK[sq] & (bb[WHITE][KING] | bb[BLACK][KING])) |
               (bishop_attacks(sq, occ_mask) & (bb[WHITE][BISHOP] | bb[BLACK][BISHOP] | bb[WHITE][QUEEN] | bb[BLACK][QUEEN])) |
               (rook_attacks(sq, occ_mask) & (bb[WHITE][ROOK] | bb[BLACK][ROOK] | bb[WHITE][QUEEN] | bb[BLACK][QUEEN]));
    }

    void push_move(uint32_t m, UndoInfo& u, bool update_nnue = true) {
        u.move = m;
        u.castling = castling;
        u.ep_sq = ep_sq;
        u.halfmove = halfmove;
        u.hash = hash;
        u.mat_white = mat_white;
        if (update_nnue) {
            u.pst_sum[0] = pst_sum[0];
            u.pst_sum[1] = pst_sum[1];
            std::memcpy(u.acc, acc, sizeof(acc));
        }

        if (hist_len < 512) history_hashes[hist_len++] = hash;

        int from = mv_from(m);
        int to = mv_to(m);
        int promo = mv_promo(m);
        bool ep = mv_is_ep(m);
        bool castle = mv_is_castle(m);

        int us = side;
        int them = us ^ 1;
        int moved_p = piece_at[from];
        int moved_pt = moved_p % 6;

        int cap_sq = ep ? (us == WHITE ? to - 8 : to + 8) : to;
        int cap_p = (ep || mv_is_cap(m)) ? piece_at[cap_sq] : -1;
        u.captured = cap_p;

        if (ep_sq >= 0) hash ^= Z_EP[ep_sq & 7];
        hash ^= Z_CASTLE[castling];

        int w_boff = (G_W.arch == 1) ? (king_bucket_idx(king_sq[WHITE] ^ 56) * 768) : 0;
        int b_boff = (G_W.arch == 1) ? (king_bucket_idx(king_sq[BLACK]) * 768) : 0;

        // Remove captured piece
        if (cap_p >= 0) {
            int cap_pt = cap_p % 6;
            bb[them][cap_pt] ^= (1ULL << cap_sq);
            occ[them] ^= (1ULL << cap_sq);
            piece_at[cap_sq] = -1;
            hash ^= Z_PIECE[cap_p][cap_sq];
            mat_white -= (them == WHITE) ? PIECE_VAL[cap_pt] : -PIECE_VAL[cap_pt];
            if (update_nnue) {
                acc_sub(WHITE, cap_p * 64 + (cap_sq ^ 56), w_boff);
                acc_sub(BLACK, ((cap_p + 6) % 12) * 64 + cap_sq, b_boff);
            }
        }

        // Move piece
        bb[us][moved_pt] ^= (1ULL << from);
        occ[us] ^= (1ULL << from) | (1ULL << to);
        piece_at[from] = -1;
        hash ^= Z_PIECE[moved_p][from];

        int placed_pt = promo ? promo : moved_pt;
        int placed_p = us * 6 + placed_pt;
        bb[us][placed_pt] |= (1ULL << to);
        piece_at[to] = placed_p;
        hash ^= Z_PIECE[placed_p][to];

        if (promo) {
            mat_white += (us == WHITE) ? (PIECE_VAL[promo] - 100) : -(PIECE_VAL[promo] - 100);
        }
        if (moved_pt == KING) {
            king_sq[us] = to;
        }

        // Castling rook move
        int r_from = -1, r_to = -1;
        if (castle) {
            if (to == from + 2) { r_from = from + 3; r_to = from + 1; }
            else { r_from = from - 4; r_to = from - 1; }
            int rp = us * 6 + ROOK;
            bb[us][ROOK] ^= (1ULL << r_from) | (1ULL << r_to);
            occ[us] ^= (1ULL << r_from) | (1ULL << r_to);
            piece_at[r_from] = -1;
            piece_at[r_to] = rp;
            hash ^= Z_PIECE[rp][r_from] ^ Z_PIECE[rp][r_to];
        }

        all_occ = occ[WHITE] | occ[BLACK];

        // Update castling rights
        static const int CASTLE_MASK[64] = {
            13, 15, 15, 15, 12, 15, 15, 14,
            15, 15, 15, 15, 15, 15, 15, 15,
            15, 15, 15, 15, 15, 15, 15, 15,
            15, 15, 15, 15, 15, 15, 15, 15,
            15, 15, 15, 15, 15, 15, 15, 15,
            15, 15, 15, 15, 15, 15, 15, 15,
            15, 15, 15, 15, 15, 15, 15, 15,
             7, 15, 15, 15,  3, 15, 15, 11
        };
        castling &= CASTLE_MASK[from] & CASTLE_MASK[to];
        hash ^= Z_CASTLE[castling];

        // En passant square
        if (moved_pt == PAWN && std::abs(to - from) == 16) {
            ep_sq = (from + to) >> 1;
            hash ^= Z_EP[ep_sq & 7];
        } else {
            ep_sq = -1;
        }

        halfmove = (moved_pt == PAWN || cap_p >= 0) ? 0 : (halfmove + 1);
        side ^= 1;
        hash ^= Z_SIDE;

        if (update_nnue) {
            bool recompute_w = (moved_p == KING && G_W.arch == 1 && king_bucket_idx(from ^ 56) != king_bucket_idx(to ^ 56));
            bool recompute_b = (moved_p == (6 + KING) && G_W.arch == 1 && king_bucket_idx(from) != king_bucket_idx(to));
            if (recompute_w) {
                recompute_acc(WHITE);
            } else {
                acc_sub_add(WHITE, moved_p * 64 + (from ^ 56), placed_p * 64 + (to ^ 56), w_boff);
                if (castle) {
                    int rp = us * 6 + ROOK;
                    acc_sub_add(WHITE, rp * 64 + (r_from ^ 56), rp * 64 + (r_to ^ 56), w_boff);
                }
            }
            if (recompute_b) {
                recompute_acc(BLACK);
            } else {
                acc_sub_add(BLACK, ((moved_p + 6) % 12) * 64 + from, ((placed_p + 6) % 12) * 64 + to, b_boff);
                if (castle) {
                    int rp = us * 6 + ROOK;
                    acc_sub_add(BLACK, ((rp + 6) % 12) * 64 + r_from, ((rp + 6) % 12) * 64 + r_to, b_boff);
                }
            }
        }
    }

    void pop_move(const UndoInfo& u, bool restore_nnue = true) {
        --hist_len;
        uint32_t m = u.move;
        int from = mv_from(m);
        int to = mv_to(m);
        int promo = mv_promo(m);
        bool ep = mv_is_ep(m);
        bool castle = mv_is_castle(m);

        side ^= 1;
        int us = side;
        int them = us ^ 1;

        int placed_p = piece_at[to];
        int moved_pt = promo ? PAWN : (placed_p % 6);
        int moved_p = us * 6 + moved_pt;

        bb[us][placed_p % 6] ^= (1ULL << to);
        bb[us][moved_pt] |= (1ULL << from);
        occ[us] ^= (1ULL << from) | (1ULL << to);
        piece_at[to] = -1;
        piece_at[from] = moved_p;
        if (moved_pt == KING) king_sq[us] = from;

        if (castle) {
            int r_from = (to == from + 2) ? (from + 3) : (from - 4);
            int r_to = (to == from + 2) ? (from + 1) : (from - 1);
            int rp = us * 6 + ROOK;
            bb[us][ROOK] ^= (1ULL << r_from) | (1ULL << r_to);
            occ[us] ^= (1ULL << r_from) | (1ULL << r_to);
            piece_at[r_to] = -1;
            piece_at[r_from] = rp;
        }

        if (u.captured >= 0) {
            int cap_sq = ep ? (us == WHITE ? to - 8 : to + 8) : to;
            int cap_pt = u.captured % 6;
            bb[them][cap_pt] |= (1ULL << cap_sq);
            occ[them] |= (1ULL << cap_sq);
            piece_at[cap_sq] = u.captured;
        }

        all_occ = occ[WHITE] | occ[BLACK];
        castling = u.castling;
        ep_sq = u.ep_sq;
        halfmove = u.halfmove;
        hash = u.hash;
        mat_white = u.mat_white;
        if (restore_nnue) {
            pst_sum[0] = u.pst_sum[0];
            pst_sum[1] = u.pst_sum[1];
            std::memcpy(acc, u.acc, sizeof(acc));
        }
    }

    void push_null(UndoInfo& u) {
        u.ep_sq = ep_sq;
        u.hash = hash;
        if (hist_len < 512) history_hashes[hist_len++] = hash;
        if (ep_sq >= 0) hash ^= Z_EP[ep_sq & 7];
        ep_sq = -1;
        side ^= 1;
        hash ^= Z_SIDE;
    }

    void pop_null(const UndoInfo& u) {
        --hist_len;
        side ^= 1;
        ep_sq = u.ep_sq;
        hash = u.hash;
    }

    int generate_pseudo(uint32_t* moves, bool captures_only = false) const {
        int n = 0;
        int us = side;
        int them = us ^ 1;
        uint64_t enemy = occ[them];
        uint64_t empty = ~all_occ;

        // Pawns
        uint64_t pawns = bb[us][PAWN];
        if (us == WHITE) {
            uint64_t push1 = (pawns << 8) & empty;
            uint64_t promo_push = push1 & 0xFF00000000000000ULL;
            uint64_t quiet_push = push1 & ~0xFF00000000000000ULL;
            if (!captures_only) {
                uint64_t p1 = quiet_push;
                while (p1) {
                    int to = __builtin_ctzll(p1); p1 &= p1 - 1;
                    moves[n++] = make_move(to - 8, to);
                }
                uint64_t push2 = ((quiet_push & 0x0000000000FF0000ULL) << 8) & empty;
                while (push2) {
                    int to = __builtin_ctzll(push2); push2 &= push2 - 1;
                    moves[n++] = make_move(to - 16, to);
                }
            }
            while (promo_push) {
                int to = __builtin_ctzll(promo_push); promo_push &= promo_push - 1;
                for (int pr = QUEEN; pr >= KNIGHT; --pr)
                    moves[n++] = make_move(to - 8, to, pr);
            }
            uint64_t capL = ((pawns & 0xFEFEFEFEFEFEFEFEULL) << 7) & enemy;
            while (capL) {
                int to = __builtin_ctzll(capL); capL &= capL - 1;
                if (to >= 56) {
                    for (int pr = QUEEN; pr >= KNIGHT; --pr)
                        moves[n++] = make_move(to - 7, to, pr, false, false, true);
                } else {
                    moves[n++] = make_move(to - 7, to, 0, false, false, true);
                }
            }
            uint64_t capR = ((pawns & 0x7F7F7F7F7F7F7F7FULL) << 9) & enemy;
            while (capR) {
                int to = __builtin_ctzll(capR); capR &= capR - 1;
                if (to >= 56) {
                    for (int pr = QUEEN; pr >= KNIGHT; --pr)
                        moves[n++] = make_move(to - 9, to, pr, false, false, true);
                } else {
                    moves[n++] = make_move(to - 9, to, 0, false, false, true);
                }
            }
            if (ep_sq >= 0) {
                uint64_t ep_atk = PAWN_ATK[BLACK][ep_sq] & pawns;
                while (ep_atk) {
                    int from = __builtin_ctzll(ep_atk); ep_atk &= ep_atk - 1;
                    moves[n++] = make_move(from, ep_sq, 0, true, false, true);
                }
            }
        } else {
            uint64_t push1 = (pawns >> 8) & empty;
            uint64_t promo_push = push1 & 0x00000000000000FFULL;
            uint64_t quiet_push = push1 & ~0x00000000000000FFULL;
            if (!captures_only) {
                uint64_t p1 = quiet_push;
                while (p1) {
                    int to = __builtin_ctzll(p1); p1 &= p1 - 1;
                    moves[n++] = make_move(to + 8, to);
                }
                uint64_t push2 = ((quiet_push & 0x0000FF0000000000ULL) >> 8) & empty;
                while (push2) {
                    int to = __builtin_ctzll(push2); push2 &= push2 - 1;
                    moves[n++] = make_move(to + 16, to);
                }
            }
            while (promo_push) {
                int to = __builtin_ctzll(promo_push); promo_push &= promo_push - 1;
                for (int pr = QUEEN; pr >= KNIGHT; --pr)
                    moves[n++] = make_move(to + 8, to, pr);
            }
            uint64_t capL = ((pawns & 0x7F7F7F7F7F7F7F7FULL) >> 7) & enemy;
            while (capL) {
                int to = __builtin_ctzll(capL); capL &= capL - 1;
                if (to < 8) {
                    for (int pr = QUEEN; pr >= KNIGHT; --pr)
                        moves[n++] = make_move(to + 7, to, pr, false, false, true);
                } else {
                    moves[n++] = make_move(to + 7, to, 0, false, false, true);
                }
            }
            uint64_t capR = ((pawns & 0xFEFEFEFEFEFEFEFEULL) >> 9) & enemy;
            while (capR) {
                int to = __builtin_ctzll(capR); capR &= capR - 1;
                if (to < 8) {
                    for (int pr = QUEEN; pr >= KNIGHT; --pr)
                        moves[n++] = make_move(to + 9, to, pr, false, false, true);
                } else {
                    moves[n++] = make_move(to + 9, to, 0, false, false, true);
                }
            }
            if (ep_sq >= 0) {
                uint64_t ep_atk = PAWN_ATK[WHITE][ep_sq] & pawns;
                while (ep_atk) {
                    int from = __builtin_ctzll(ep_atk); ep_atk &= ep_atk - 1;
                    moves[n++] = make_move(from, ep_sq, 0, true, false, true);
                }
            }
        }

        uint64_t target = captures_only ? enemy : ~occ[us];

        auto gen_piece = [&](uint64_t u, auto atk_fn) {
            while (u) {
                int from = __builtin_ctzll(u); u &= u - 1;
                uint64_t att = atk_fn(from, all_occ) & target;
                while (att) {
                    int to = __builtin_ctzll(att); att &= att - 1;
                    bool is_c = bool((1ULL << to) & enemy);
                    moves[n++] = make_move(from, to, 0, false, false, is_c);
                }
            }
        };

        uint64_t kn = bb[us][KNIGHT];
        while (kn) {
            int from = __builtin_ctzll(kn); kn &= kn - 1;
            uint64_t att = KNIGHT_ATK[from] & target;
            while (att) {
                int to = __builtin_ctzll(att); att &= att - 1;
                moves[n++] = make_move(from, to, 0, false, false, bool((1ULL << to) & enemy));
            }
        }
        gen_piece(bb[us][BISHOP], bishop_attacks);
        gen_piece(bb[us][ROOK], rook_attacks);
        gen_piece(bb[us][QUEEN], queen_attacks);

        // King
        int kf = king_sq[us];
        uint64_t katt = KING_ATK[kf] & target;
        while (katt) {
            int to = __builtin_ctzll(katt); katt &= katt - 1;
            moves[n++] = make_move(kf, to, 0, false, false, bool((1ULL << to) & enemy));
        }

        // Castling
        if (!captures_only) {
            if (us == WHITE) {
                if ((castling & 1) && !(all_occ & 0x60ULL) &&
                    !is_sq_attacked(4, BLACK) && !is_sq_attacked(5, BLACK) && !is_sq_attacked(6, BLACK))
                    moves[n++] = make_move(4, 6, 0, false, true, false);
                if ((castling & 2) && !(all_occ & 0x0EULL) &&
                    !is_sq_attacked(4, BLACK) && !is_sq_attacked(3, BLACK) && !is_sq_attacked(2, BLACK))
                    moves[n++] = make_move(4, 2, 0, false, true, false);
            } else {
                if ((castling & 4) && !(all_occ & 0x6000000000000000ULL) &&
                    !is_sq_attacked(60, WHITE) && !is_sq_attacked(61, WHITE) && !is_sq_attacked(62, WHITE))
                    moves[n++] = make_move(60, 62, 0, false, true, false);
                if ((castling & 8) && !(all_occ & 0x0E00000000000000ULL) &&
                    !is_sq_attacked(60, WHITE) && !is_sq_attacked(59, WHITE) && !is_sq_attacked(58, WHITE))
                    moves[n++] = make_move(60, 58, 0, false, true, false);
            }
        }
        return n;
    }

    int eval_nnue() const {
        alignas(32) float h1[520];
        const float* a_stm = acc[side];
        const float* a_opp = acc[side ^ 1];
        const __m256 vzero = _mm256_setzero_ps();
        const __m256 vone = _mm256_set1_ps(1.0f);

        for (int i = 0; i < HIDDEN; i += 8) {
            __m256 x = _mm256_min_ps(_mm256_max_ps(_mm256_load_ps(&a_stm[i]), vzero), vone);
            _mm256_store_ps(&h1[i], x);
            __m256 y = _mm256_min_ps(_mm256_max_ps(_mm256_load_ps(&a_opp[i]), vzero), vone);
            _mm256_store_ps(&h1[HIDDEN + i], y);
        }

        if (side == WHITE) {
            h1[512] = (castling & 1) ? 1.0f : 0.0f;
            h1[513] = (castling & 2) ? 1.0f : 0.0f;
            h1[514] = (castling & 4) ? 1.0f : 0.0f;
            h1[515] = (castling & 8) ? 1.0f : 0.0f;
        } else {
            h1[512] = (castling & 4) ? 1.0f : 0.0f;
            h1[513] = (castling & 8) ? 1.0f : 0.0f;
            h1[514] = (castling & 1) ? 1.0f : 0.0f;
            h1[515] = (castling & 2) ? 1.0f : 0.0f;
        }
        h1[516] = h1[517] = h1[518] = h1[519] = 0.0f;

        alignas(32) float h2[64];
        for (int j = 0; j < 64; ++j) {
            const float* wrow = &G_W.W2[j * 516];
            __m256 sum = _mm256_setzero_ps();
            for (int i = 0; i < 512; i += 8) {
                sum = _mm256_fmadd_ps(_mm256_load_ps(&h1[i]), _mm256_loadu_ps(&wrow[i]), sum);
            }
            alignas(32) float tmp[8];
            _mm256_store_ps(tmp, sum);
            float s = G_W.b2[j] + tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
            s += h1[512] * wrow[512] + h1[513] * wrow[513] + h1[514] * wrow[514] + h1[515] * wrow[515];
            h2[j] = (s > 0.0f) ? s : 0.0f;
        }

        alignas(32) float h3[32];
        for (int j = 0; j < 32; ++j) {
            const float* wrow = &G_W.W3[j * 64];
            __m256 sum = _mm256_setzero_ps();
            for (int i = 0; i < 64; i += 8) {
                sum = _mm256_fmadd_ps(_mm256_load_ps(&h2[i]), _mm256_load_ps(&wrow[i]), sum);
            }
            alignas(32) float tmp[8];
            _mm256_store_ps(tmp, sum);
            float s = G_W.b3[j] + tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
            h3[j] = (s > 0.0f) ? s : 0.0f;
        }

        __m256 sum = _mm256_setzero_ps();
        for (int i = 0; i < 32; i += 8) {
            sum = _mm256_fmadd_ps(_mm256_load_ps(&h3[i]), _mm256_load_ps(&G_W.W_out[i]), sum);
        }
        alignas(32) float tmp[8];
        _mm256_store_ps(tmp, sum);
        float out_raw = G_W.b_out + tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];

        float pos_scale = (G_W.arch == 1) ? 4.0f : 3.0f;
        int pos_clamp = (G_W.arch == 1) ? 220 : 150;
        float pos_pawns = pos_scale * std::tanh(out_raw);

        float nnue_mat_pawns = (side == WHITE) ? (pst_sum[WHITE] - pst_sum[BLACK]) : (pst_sum[BLACK] - pst_sum[WHITE]);
        int mat_cp = (side == WHITE) ? mat_white : -mat_white;
        int nnue_total_cp = int((pos_pawns + nnue_mat_pawns) * 100.0f);
        int positional_cp = std::max(-pos_clamp, std::min(pos_clamp, nnue_total_cp - mat_cp));
        return mat_cp + positional_cp;
    }

    int see(uint32_t m) const {
        int to = mv_to(m);
        int from = mv_from(m);
        int promo = mv_promo(m);
        bool ep = mv_is_ep(m);

        int gain[32];
        int d = 0;
        if (ep) {
            gain[0] = 100;
        } else {
            int vp = piece_at[to];
            if (vp < 0) return 0;
            gain[0] = PIECE_VAL[vp % 6];
        }

        int att_pt = piece_at[from] % 6;
        if (promo) {
            gain[0] += PIECE_VAL[promo] - 100;
            att_pt = promo;
        }

        uint64_t occ_mask = all_occ ^ (1ULL << from);
        if (ep) {
            int cap_sq = (side == WHITE) ? (to - 8) : (to + 8);
            occ_mask ^= (1ULL << cap_sq);
        }

        int cur_side = side ^ 1;
        int last_val = PIECE_VAL[att_pt];
        uint64_t all_atks = attackers_to(to, occ_mask);

        for (d = 1; d < 32; ++d) {
            uint64_t side_atks = all_atks & occ[cur_side] & occ_mask;
            if (!side_atks) break;

            int picked_sq = -1;
            int picked_pt = KING;
            for (int pt = PAWN; pt <= KING; ++pt) {
                uint64_t cand = side_atks & bb[cur_side][pt];
                if (cand) {
                    picked_sq = __builtin_ctzll(cand);
                    picked_pt = pt;
                    break;
                }
            }
            if (picked_sq < 0) break;

            gain[d] = last_val - gain[d - 1];
            if (std::max(-gain[d - 1], gain[d]) < 0) break;

            occ_mask ^= (1ULL << picked_sq);
            if (picked_pt == PAWN || picked_pt == BISHOP || picked_pt == QUEEN)
                all_atks |= bishop_attacks(to, occ_mask) & (bb[WHITE][BISHOP] | bb[BLACK][BISHOP] | bb[WHITE][QUEEN] | bb[BLACK][QUEEN]);
            if (picked_pt == ROOK || picked_pt == QUEEN)
                all_atks |= rook_attacks(to, occ_mask) & (bb[WHITE][ROOK] | bb[BLACK][ROOK] | bb[WHITE][QUEEN] | bb[BLACK][QUEEN]);
            all_atks &= occ_mask;

            last_val = PIECE_VAL[picked_pt];
            cur_side ^= 1;
        }

        while (--d > 0) gain[d - 1] = -std::max(-gain[d - 1], gain[d]);
        return gain[0];
    }

    bool is_repetition() const {
        int limit = std::max(0, hist_len - halfmove);
        for (int i = hist_len - 2; i >= limit; i -= 2) {
            if (history_hashes[i] == hash) return true;
        }
        return false;
    }

    bool is_insufficient() const {
        if (bb[WHITE][PAWN] | bb[BLACK][PAWN] | bb[WHITE][ROOK] | bb[BLACK][ROOK] | bb[WHITE][QUEEN] | bb[BLACK][QUEEN])
            return false;
        int w_min = __builtin_popcountll(bb[WHITE][KNIGHT] | bb[WHITE][BISHOP]);
        int b_min = __builtin_popcountll(bb[BLACK][KNIGHT] | bb[BLACK][BISHOP]);
        return w_min <= 1 && b_min <= 1;
    }
};

// ---------------------------------------------------------------------------
// Persistent Transposition Table & Searcher
// ---------------------------------------------------------------------------
struct TTEntry {
    uint64_t key;
    uint32_t move;
    int32_t score;
    int8_t depth;
    uint8_t flag;
};

static constexpr size_t TT_SIZE = 1 << 20;  // 1M entries (~24 MB)
static TTEntry G_TT[TT_SIZE];
static int G_HISTORY[2][6][64];

struct Searcher {
    double time_limit = 6.0;
    int max_depth = 16;
    int min_depth = 2;
    int current_depth = 0;
    long long nodes = 0;
    bool timed_out = false;
    std::chrono::steady_clock::time_point start_tp;
    uint32_t killers[MAX_PLY][2];

    inline void check_time() {
        if (current_depth <= min_depth) return;
        if ((nodes & 2047) == 0) {
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - start_tp).count();
            if (el >= time_limit) timed_out = true;
        }
    }

    void order_moves(const Board& b, uint32_t* moves, int count, uint32_t tt_move, int ply) {
        int scores[MAX_MOVES];
        uint32_t k1 = (ply < MAX_PLY) ? killers[ply][0] : 0;
        uint32_t k2 = (ply < MAX_PLY) ? killers[ply][1] : 0;

        for (int i = 0; i < count; ++i) {
            uint32_t m = moves[i];
            if (m == tt_move && tt_move != 0) {
                scores[i] = 10000000;
            } else if (mv_is_cap(m)) {
                int s = b.see(m);
                scores[i] = (s >= 0) ? (2000000 + s) : (100000 + s);
            } else if (mv_promo(m)) {
                scores[i] = 1500000 + PIECE_VAL[mv_promo(m)];
            } else if (m == k1 && k1 != 0) {
                scores[i] = 900000;
            } else if (m == k2 && k2 != 0) {
                scores[i] = 800000;
            } else {
                int pt = b.piece_at[mv_from(m)] % 6;
                scores[i] = G_HISTORY[b.side][pt][mv_to(m)];
            }
        }
        // Simple insertion/selection sort (fast for <= 60 moves)
        for (int i = 1; i < count; ++i) {
            uint32_t m = moves[i];
            int sc = scores[i];
            int j = i - 1;
            while (j >= 0 && scores[j] < sc) {
                moves[j + 1] = moves[j];
                scores[j + 1] = scores[j];
                --j;
            }
            moves[j + 1] = m;
            scores[j + 1] = sc;
        }
    }

    int quiesce(Board& b, int alpha, int beta, int ply, int qdepth) {
        ++nodes;
        check_time();
        if (timed_out) return 0;

        bool in_chk = b.in_check();
        int stand_pat = alpha;
        if (!in_chk) {
            stand_pat = b.eval_nnue();
            if (stand_pat >= beta) return beta;
            if (stand_pat > alpha) alpha = stand_pat;
            if (qdepth <= 0 || ply >= MAX_PLY - 1) return alpha;
        } else if (ply >= MAX_PLY - 1) {
            return b.eval_nnue();
        }

        uint32_t moves[MAX_MOVES];
        int count = b.generate_pseudo(moves, !in_chk);

        // MVV-LVA ordering
        int scores[MAX_MOVES];
        for (int i = 0; i < count; ++i) {
            uint32_t m = moves[i];
            if (mv_is_cap(m)) {
                int vic = mv_is_ep(m) ? 100 : PIECE_VAL[b.piece_at[mv_to(m)] % 6];
                int att = PIECE_VAL[b.piece_at[mv_from(m)] % 6];
                scores[i] = 10000 + vic * 10 - att;
            } else if (mv_promo(m)) {
                scores[i] = 9000 + PIECE_VAL[mv_promo(m)];
            } else {
                scores[i] = 0;
            }
        }
        for (int i = 1; i < count; ++i) {
            uint32_t m = moves[i]; int sc = scores[i]; int j = i - 1;
            while (j >= 0 && scores[j] < sc) { moves[j + 1] = moves[j]; scores[j + 1] = scores[j]; --j; }
            moves[j + 1] = m; scores[j + 1] = sc;
        }

        UndoInfo u;
        int legal = 0;
        for (int i = 0; i < count; ++i) {
            uint32_t m = moves[i];
            if (!in_chk) {
                if (!mv_promo(m) && b.see(m) < 0) continue;
                int gain = mv_is_ep(m) ? 100 : (mv_is_cap(m) ? PIECE_VAL[b.piece_at[mv_to(m)] % 6] : 0);
                if (mv_promo(m)) gain += PIECE_VAL[mv_promo(m)] - 100;
                if (stand_pat + gain + 200 < alpha) continue;
            }

            b.push_move(m, u, true);
            if (b.is_sq_attacked(b.king_sq[b.side ^ 1], b.side)) {
                b.pop_move(u, true);
                continue;
            }
            ++legal;
            int sc = -quiesce(b, -beta, -alpha, ply + 1, qdepth - 1);
            b.pop_move(u, true);
            if (timed_out) return 0;

            if (sc >= beta) return beta;
            if (sc > alpha) alpha = sc;
        }
        if (in_chk && legal == 0) return -MATE_SCORE + ply;
        return alpha;
    }

    int negamax(Board& b, int depth, int ply, int alpha, int beta, bool allow_null = true) {
        ++nodes;
        check_time();
        if (timed_out) return 0;

        if (ply > 0 && (b.halfmove >= 100 || b.is_repetition() || b.is_insufficient()))
            return 0;

        bool in_chk = b.in_check();
        if (in_chk && ply < 12) ++depth;

        if (depth <= 0 || ply >= MAX_PLY - 1)
            return quiesce(b, alpha, beta, ply, 4);

        int orig_alpha = alpha;
        TTEntry& tte = G_TT[b.hash & (TT_SIZE - 1)];
        uint32_t tt_move = 0;
        if (tte.key == b.hash) {
            tt_move = tte.move;
            if (tte.depth >= depth) {
                int tscore = tte.score;
                if (tscore > MATE_SCORE - 200) tscore -= ply;
                else if (tscore < -MATE_SCORE + 200) tscore += ply;
                if (tte.flag == TT_EXACT) return tscore;
                if (tte.flag == TT_LOWER) alpha = std::max(alpha, tscore);
                else if (tte.flag == TT_UPPER) beta = std::min(beta, tscore);
                if (alpha >= beta) return tscore;
            }
        }

        bool is_pv = (beta - alpha) > 1;
        int static_eval = 0;
        bool has_static = false;

        if (!in_chk && !is_pv && std::abs(beta) < MATE_SCORE - 200) {
            static_eval = b.eval_nnue();
            has_static = true;
            if (depth <= 2 && static_eval - 120 * depth >= beta)
                return static_eval - 120 * depth;
            if (depth == 1 && static_eval + 250 <= alpha)
                return quiesce(b, alpha, beta, ply, 4);
        }

        if (allow_null && depth >= 3 && ply > 0 && !in_chk && std::abs(beta) < MATE_SCORE - 200) {
            uint64_t non_pawn = b.occ[b.side] & ~(b.bb[b.side][PAWN] | b.bb[b.side][KING]);
            if (non_pawn) {
                UndoInfo nu;
                b.push_null(nu);
                int nsc = -negamax(b, depth - 3, ply + 1, -beta, -beta + 1, false);
                b.pop_null(nu);
                if (timed_out) return 0;
                if (nsc >= beta) return beta;
            }
        }

        uint32_t moves[MAX_MOVES];
        int count = b.generate_pseudo(moves, false);
        order_moves(b, moves, count, tt_move, ply);

        bool futility = false;
        if (!in_chk && !is_pv && depth <= 2 && std::abs(alpha) < MATE_SCORE - 200) {
            if (!has_static) static_eval = b.eval_nnue();
            if (static_eval + 150 * depth <= alpha) futility = true;
        }

        int best_score = -MATE_SCORE - 1;
        uint32_t best_move = 0;
        int legal = 0;
        UndoInfo u;

        for (int i = 0; i < count; ++i) {
            uint32_t m = moves[i];
            bool is_quiet = !mv_is_cap(m) && !mv_promo(m);

            b.push_move(m, u, true);
            if (b.is_sq_attacked(b.king_sq[b.side ^ 1], b.side)) {
                b.pop_move(u, true);
                continue;
            }
            ++legal;

            bool gives_chk = b.in_check();
            if (futility && legal > 1 && is_quiet && !gives_chk) {
                b.pop_move(u, true);
                continue;
            }

            int sc;
            if (legal == 1) {
                sc = -negamax(b, depth - 1, ply + 1, -beta, -alpha);
            } else {
                int red = (depth >= 3 && legal > 4 && is_quiet && !in_chk && !gives_chk) ? 1 : 0;
                sc = -negamax(b, depth - 1 - red, ply + 1, -alpha - 1, -alpha);
                if (sc > alpha && red > 0 && !timed_out)
                    sc = -negamax(b, depth - 1, ply + 1, -alpha - 1, -alpha);
                if (sc > alpha && sc < beta && !timed_out)
                    sc = -negamax(b, depth - 1, ply + 1, -beta, -alpha);
            }
            b.pop_move(u, true);
            if (timed_out) return 0;

            if (sc > best_score) {
                best_score = sc;
                best_move = m;
            }
            if (sc > alpha) alpha = sc;
            if (alpha >= beta) {
                if (is_quiet && ply < MAX_PLY) {
                    if (killers[ply][0] != m) {
                        killers[ply][1] = killers[ply][0];
                        killers[ply][0] = m;
                    }
                    int pt = b.piece_at[mv_from(m)] % 6;
                    G_HISTORY[b.side][pt][mv_to(m)] += depth * depth;
                }
                break;
            }
        }

        if (legal == 0) return in_chk ? (-MATE_SCORE + ply) : 0;

        int store_score = best_score;
        if (store_score > MATE_SCORE - 200) store_score += ply;
        else if (store_score < -MATE_SCORE + 200) store_score -= ply;

        uint8_t flag = (best_score <= orig_alpha) ? TT_UPPER : ((best_score >= beta) ? TT_LOWER : TT_EXACT);
        tte = {b.hash, best_move, store_score, int8_t(depth), flag};
        return best_score;
    }

    uint32_t search(Board& b, int& out_score, int& out_depth) {
        nodes = 0;
        timed_out = false;
        std::memset(killers, 0, sizeof(killers));
        start_tp = std::chrono::steady_clock::now();

        uint32_t raw_moves[MAX_MOVES], legal_moves[MAX_MOVES];
        int raw_n = b.generate_pseudo(raw_moves, false);
        int n = 0;
        UndoInfo u;
        for (int i = 0; i < raw_n; ++i) {
            b.push_move(raw_moves[i], u, false);
            if (!b.is_sq_attacked(b.king_sq[b.side ^ 1], b.side))
                legal_moves[n++] = raw_moves[i];
            b.pop_move(u, false);
        }
        if (n == 0) { out_score = 0; out_depth = 0; return 0; }
        if (n == 1) { out_score = b.eval_nnue(); out_depth = 1; return legal_moves[0]; }

        uint32_t best_move = legal_moves[0];
        int best_score = 0;
        int completed_depth = 0;

        for (int depth = 1; depth <= max_depth; ++depth) {
            current_depth = depth;
            int delta = (depth >= 4 && std::abs(best_score) < MATE_SCORE - 200) ? 50 : MATE_SCORE;
            int alpha = (delta == MATE_SCORE) ? (-MATE_SCORE - 1) : (best_score - delta);
            int beta  = (delta == MATE_SCORE) ? (MATE_SCORE + 1)  : (best_score + delta);

            uint32_t iter_best = best_move;
            int iter_score = -MATE_SCORE - 1;
            int second_best = -MATE_SCORE - 1;

            while (true) {
                order_moves(b, legal_moves, n, iter_best, 0);
                iter_score = -MATE_SCORE - 1;
                second_best = -MATE_SCORE - 1;
                int cur_alpha = alpha;

                for (int i = 0; i < n; ++i) {
                    uint32_t m = legal_moves[i];
                    b.push_move(m, u, true);
                    int sc;
                    if (i == 0) {
                        sc = -negamax(b, depth - 1, 1, -beta, -cur_alpha);
                    } else {
                        sc = -negamax(b, depth - 1, 1, -cur_alpha - 1, -cur_alpha);
                        if (sc > cur_alpha && sc < beta && !timed_out)
                            sc = -negamax(b, depth - 1, 1, -beta, -cur_alpha);
                    }
                    b.pop_move(u, true);
                    if (timed_out) break;

                    if (sc > iter_score) {
                        second_best = iter_score;
                        iter_score = sc;
                        iter_best = m;
                    } else if (sc > second_best) {
                        second_best = sc;
                    }
                    if (sc > cur_alpha) cur_alpha = sc;
                }
                if (timed_out) break;

                if (iter_score <= alpha && alpha > -MATE_SCORE) {
                    delta *= 3;
                    alpha = std::max(-MATE_SCORE - 1, iter_score - delta);
                } else if (iter_score >= beta && beta < MATE_SCORE) {
                    delta *= 3;
                    beta = std::min(MATE_SCORE + 1, iter_score + delta);
                } else {
                    break;
                }
            }

            if (timed_out) break;
            best_move = iter_best;
            best_score = iter_score;
            completed_depth = depth;
            G_TT[b.hash & (TT_SIZE - 1)] = {b.hash, best_move, best_score, int8_t(depth), TT_EXACT};

            if (std::abs(best_score) >= MATE_SCORE - 100) break;
            if (depth >= 3 && (best_score - second_best) >= 250 && best_score >= 150) break;
        }

        out_score = best_score;
        out_depth = completed_depth;
        return best_move;
    }
};

static uint64_t perft(Board& b, int depth) {
    if (depth == 0) return 1;
    uint32_t moves[MAX_MOVES];
    int n = b.generate_pseudo(moves, false);
    uint64_t nodes = 0;
    UndoInfo u;
    for (int i = 0; i < n; ++i) {
        b.push_move(moves[i], u, false);
        if (!b.is_sq_attacked(b.king_sq[b.side ^ 1], b.side))
            nodes += perft(b, depth - 1);
        b.pop_move(u, false);
    }
    return nodes;
}

extern "C" {

EXPORT int nnue_init(const char* weights_path) {
    init_tables();
    std::FILE* f = std::fopen(weights_path, "rb");
    if (!f) return -1;
    uint32_t hdr[3];
    if (std::fread(hdr, sizeof(uint32_t), 3, f) != 3 || hdr[0] != 0x4E4E5545 || hdr[2] != HIDDEN) {
        std::fclose(f);
        return -2;
    }
    G_W.arch = hdr[1];
    size_t w1_elems = (G_W.arch == 1) ? (HALF_KP * HIDDEN) : (768 * HIDDEN);
    if (std::fread(G_W.W1, sizeof(float), w1_elems, f) != w1_elems ||
        std::fread(G_W.b1, sizeof(float), HIDDEN, f) != HIDDEN ||
        std::fread(G_W.pst, sizeof(float), 768, f) != 768 ||
        std::fread(G_W.W2, sizeof(float), 64 * 516, f) != 64 * 516 ||
        std::fread(G_W.b2, sizeof(float), 64, f) != 64 ||
        std::fread(G_W.W3, sizeof(float), 32 * 64, f) != 32 * 64 ||
        std::fread(G_W.b3, sizeof(float), 32, f) != 32 ||
        std::fread(G_W.W_out, sizeof(float), 32, f) != 32 ||
        std::fread(&G_W.b_out, sizeof(float), 1, f) != 1) {
        std::fclose(f);
        return -3;
    }
    std::fclose(f);
    G_W.loaded = true;
    return 0;
}

EXPORT int nnue_eval_fen(const char* fen) {
    init_tables();
    if (!G_W.loaded) return 0;
    Board b;
    b.parse_fen(fen);
    return b.eval_nnue();
}

EXPORT uint64_t nnue_perft(const char* fen, int depth) {
    init_tables();
    Board b;
    b.parse_fen(fen);
    return perft(b, depth);
}

EXPORT int nnue_best_move(const char* fen, double time_limit_sec, int max_depth, int min_depth,
                          char* out_uci, int* out_score_cp, int* out_depth, long long* out_nodes) {
    init_tables();
    if (!G_W.loaded) return -1;
    Board b;
    b.parse_fen(fen);

    Searcher s;
    s.time_limit = time_limit_sec;
    s.max_depth = max_depth;
    s.min_depth = min_depth;

    int score = 0, depth = 0;
    uint32_t mv = s.search(b, score, depth);
    if (mv == 0) return -2;

    int from = mv_from(mv), to = mv_to(mv), pr = mv_promo(mv);
    out_uci[0] = 'a' + (from & 7);
    out_uci[1] = '1' + (from >> 3);
    out_uci[2] = 'a' + (to & 7);
    out_uci[3] = '1' + (to >> 3);
    int idx = 4;
    if (pr) {
        const char pchars[6] = {' ', 'n', 'b', 'r', 'q', ' '};
        out_uci[idx++] = pchars[pr];
    }
    out_uci[idx] = '\0';

    if (out_score_cp) *out_score_cp = score;
    if (out_depth) *out_depth = depth;
    if (out_nodes) *out_nodes = s.nodes;
    return 0;
}

}  // extern "C"
