"""High-speed 64-bit bitboard wrapper around python-chess with exact BitBoard parity.

Produces the exact same (19, 8, 8) float32 state tensor and ((fr, fc), to_pos) move
tuples as chess_engine.bitboard.BitBoard, while running legal move generation and
terminal checks ~50-100x faster so GPU batched MCTS is not CPU-bound.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import chess
import numpy as np

MoveDest = Tuple[int, int] | Tuple[int, int, int]
MoveTuple = Tuple[Tuple[int, int], MoveDest]

# Precomputed square -> (row, col) lookup for 0..63
_SQ_TO_RC = tuple(divmod(sq, 8) for sq in range(64))

# Precomputed lookup table from 8-bit rank mask to 8 float32 values (256 x 8)
_BYTE_TO_BITS = np.unpackbits(
    np.arange(256, dtype=np.uint8)[:, None], axis=1, bitorder="little"
).astype(np.float32)


def _bitboard_to_plane(bb: int, out: np.ndarray) -> None:
    """Fill an (8, 8) float32 plane from a 64-bit integer bitboard."""
    if bb == 0:
        return
    # Convert 64-bit int to 8 little-endian bytes (one per rank)
    raw = bb.to_bytes(8, "little")
    for rank in range(8):
        b = raw[rank]
        if b:
            out[rank] = _BYTE_TO_BITS[b]


def _move_to_tuple(move: chess.Move) -> MoveTuple:
    src = _SQ_TO_RC[move.from_square]
    dst = _SQ_TO_RC[move.to_square]
    if move.promotion:
        return src, (dst[0], dst[1], move.promotion - 1)
    return src, dst


def _tuple_to_move(source: Tuple[int, int], target: MoveDest) -> chess.Move:
    from_sq = source[0] * 8 + source[1]
    to_sq = target[0] * 8 + target[1]
    promo = (target[2] + 1) if len(target) == 3 else None
    return chess.Move(from_sq, to_sq, promotion=promo)


class FastBoard:
    """Drop-in fast board for MCTS & batched self-play, matching BitBoard's encoding."""

    __slots__ = ("_board", "_state_cache", "_hash_cache", "position_history")

    def __init__(
        self,
        board: Optional[chess.Board] = None,
        position_history: Optional[Dict[tuple, int]] = None,
    ):
        self._board = board if board is not None else chess.Board()
        self._state_cache: Optional[np.ndarray] = None
        self._hash_cache: Optional[int] = None
        if position_history is None:
            key = self._board._transposition_key()
            self.position_history: Dict[tuple, int] = {key: 1}
        else:
            self.position_history = position_history

    @property
    def state(self) -> np.ndarray:
        if self._state_cache is not None:
            return self._state_cache
        b = self._board
        arr = np.zeros((19, 8, 8), dtype=np.float32)
        white = b.occupied_co[chess.WHITE]
        black = b.occupied_co[chess.BLACK]

        _bitboard_to_plane(b.pawns & white, arr[0])
        _bitboard_to_plane(b.knights & white, arr[1])
        _bitboard_to_plane(b.bishops & white, arr[2])
        _bitboard_to_plane(b.rooks & white, arr[3])
        _bitboard_to_plane(b.queens & white, arr[4])
        _bitboard_to_plane(b.kings & white, arr[5])

        _bitboard_to_plane(b.pawns & black, arr[6])
        _bitboard_to_plane(b.knights & black, arr[7])
        _bitboard_to_plane(b.bishops & black, arr[8])
        _bitboard_to_plane(b.rooks & black, arr[9])
        _bitboard_to_plane(b.queens & black, arr[10])
        _bitboard_to_plane(b.kings & black, arr[11])

        if b.turn:
            arr[12].fill(1.0)
        if b.castling_rights & chess.BB_H1:
            arr[13].fill(1.0)
        if b.castling_rights & chess.BB_A1:
            arr[14].fill(1.0)
        if b.castling_rights & chess.BB_H8:
            arr[15].fill(1.0)
        if b.castling_rights & chess.BB_A8:
            arr[16].fill(1.0)

        ply = 2 * (b.fullmove_number - 1) + (0 if b.turn else 1)
        arr[17].fill(ply / 200.0)
        arr[18].fill(b.halfmove_clock / 100.0)

        self._state_cache = arr
        return arr

    def board_key(self) -> tuple:
        return self._board._transposition_key()

    def get_hash(self) -> int:
        if self._hash_cache is None:
            self._hash_cache = hash(self._board._transposition_key())
        return self._hash_cache

    def get_current_turn(self) -> int:
        return 0 if self._board.turn else 1

    def get_all_valid_moves_list(self) -> Tuple[MoveTuple, ...]:
        return tuple(_move_to_tuple(m) for m in self._board.legal_moves)

    def get_all_pieces(self, color: int):
        b = self._board
        occ = b.occupied_co[chess.WHITE if color == 0 else chess.BLACK]
        pieces = []
        for sq in chess.scan_reversed(occ):
            pt = b.piece_type_at(sq)
            pieces.append((_SQ_TO_RC[sq], pt - 1))
        return pieces

    def get_valid_moves(self, pos: Tuple[int, int]):
        from_sq = pos[0] * 8 + pos[1]
        moves = set()
        for m in self._board.legal_moves:
            if m.from_square == from_sq:
                dst = _SQ_TO_RC[m.to_square]
                if m.promotion:
                    moves.add((dst[0], dst[1], m.promotion - 1))
                else:
                    moves.add(dst)
        return moves

    def copy(self) -> "FastBoard":
        # stack=False is ~5x faster than stack=True; we track repetitions in position_history
        return FastBoard(
            self._board.copy(stack=False),
            position_history=self.position_history.copy(),
        )

    def _with_search_history(self, parent: "FastBoard") -> "FastBoard":
        hist = parent.position_history.copy()
        key = self._board._transposition_key()
        hist[key] = hist.get(key, 0) + 1
        return FastBoard(self._board, position_history=hist)

    def make_move(self, source: Tuple[int, int], target: MoveDest) -> bool:
        move = _tuple_to_move(source, target)
        if not self._board.is_legal(move):
            return False
        self._board.push(move)
        self._state_cache = None
        self._hash_cache = None
        key = self._board._transposition_key()
        self.position_history[key] = self.position_history.get(key, 0) + 1
        return True

    def is_repetition(self, count: int = 3) -> bool:
        return self.position_history.get(self._board._transposition_key(), 0) >= count

    def is_draw(self) -> bool:
        b = self._board
        return (
            b.halfmove_clock >= 100
            or self.is_repetition(3)
            or b.is_insufficient_material()
        )

    def is_game_over(self) -> bool:
        if self.is_draw():
            return True
        return not any(self._board.legal_moves)

    def get_game_result(self, perspective_color: Optional[int] = None) -> Optional[float]:
        turn = self.get_current_turn()
        if perspective_color is None:
            perspective_color = turn
        b = self._board
        if not any(b.legal_moves):
            if b.is_check():
                return -1.0 if perspective_color == turn else 1.0
            return 0.0  # stalemate
        if self.is_draw():
            return 0.0
        return None

    def __str__(self) -> str:
        return str(self._board)


class FastChessGame:
    """Minimal game container matching ChessGame's interface with FastBoard."""

    __slots__ = ("board",)

    def __init__(self):
        self.board = FastBoard()

    def make_move(self, source: Tuple[int, int], target: MoveDest) -> bool:
        return self.board.make_move(source, target)
