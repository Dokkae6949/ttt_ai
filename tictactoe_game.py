"""
Pure game logic for TicTacToe, no AI logic here.
"""
import numpy as np
from typing import Tuple, List, Optional

class TicTacToeGame:
    """Pure TicTacToe game logic without any AI."""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        """Reset the game board."""
        self.board = np.zeros((3, 3), dtype=int)
        self.current_player = 1  # 1 for X, -1 for O
        self.game_over = False
        self.winner = 0  # 1 for X, -1 for O, 0 for draw/ongoing
        self.moves_history = []
    
    def get_state_key(self, board: Optional[np.ndarray] = None) -> str:
        """Convert board state to string key."""
        if board is None:
            board = self.board
        return ''.join(str(int(x)) for x in board.flatten())
    
    def get_available_moves(self, board: Optional[np.ndarray] = None) -> List[Tuple[int, int]]:
        """Get list of available (row, col) positions."""
        if board is None:
            board = self.board
        
        moves = []
        for row in range(3):
            for col in range(3):
                if board[row, col] == 0:
                    moves.append((row, col))
        return moves
    
    def get_available_move_indices(self, board: Optional[np.ndarray] = None) -> List[int]:
        """Get list of available move indices (0-8)."""
        if board is None:
            board = self.board
        
        moves = []
        for idx in range(9):
            row, col = divmod(idx, 3)
            if board[row, col] == 0:
                moves.append(idx)
        return moves
    
    def make_move(self, row: int, col: int) -> bool:
        """
        Make a move on the board.
        
        Returns:
            True if move was valid and made, False otherwise
        """
        if self.game_over or self.board[row, col] != 0:
            return False
        
        self.board[row, col] = self.current_player
        self.moves_history.append((row, col, self.current_player))
        
        # Check for winner
        self._check_winner()
        
        # Switch player if game continues
        if not self.game_over:
            self.current_player *= -1
        
        return True
    
    def make_move_by_index(self, move_index: int) -> bool:
        """Make a move using index (0-8)."""
        row, col = divmod(move_index, 3)
        return self.make_move(row, col)
    
    def _check_winner(self):
        """Check if there's a winner or if the game is a draw."""
        board = self.board
        
        # Check rows
        for row in range(3):
            row_sum = board[row].sum()
            if abs(row_sum) == 3:
                self.winner = 1 if row_sum > 0 else -1
                self.game_over = True
                return
        
        # Check columns
        for col in range(3):
            col_sum = board[:, col].sum()
            if abs(col_sum) == 3:
                self.winner = 1 if col_sum > 0 else -1
                self.game_over = True
                return
        
        # Check diagonals
        diag1 = board[0, 0] + board[1, 1] + board[2, 2]
        diag2 = board[0, 2] + board[1, 1] + board[2, 0]
        
        if abs(diag1) == 3:
            self.winner = 1 if diag1 > 0 else -1
            self.game_over = True
            return
        if abs(diag2) == 3:
            self.winner = 1 if diag2 > 0 else -1
            self.game_over = True
            return
        
        # Check for draw
        if 0 not in board:
            self.winner = 0
            self.game_over = True
    
    def is_valid_move(self, row: int, col: int) -> bool:
        """Check if a move is valid."""
        return (0 <= row < 3 and 0 <= col < 3 and 
                not self.game_over and self.board[row, col] == 0)
    
    def get_board_1d(self) -> np.ndarray:
        """Get board as 1D array (for compatibility)."""
        return self.board.flatten()
    
    def copy(self) -> 'TicTacToeGame':
        """Create a copy of the current game state."""
        new_game = TicTacToeGame()
        new_game.board = self.board.copy()
        new_game.current_player = self.current_player
        new_game.game_over = self.game_over
        new_game.winner = self.winner
        new_game.moves_history = self.moves_history.copy()
        return new_game
    
    def __str__(self) -> str:
        """String representation of the board."""
        symbols = {1: 'X', -1: 'O', 0: ' '}
        lines = []
        for row in range(3):
            line = ' | '.join(symbols[self.board[row, col]] for col in range(3))
            lines.append(line)
            if row < 2:
                lines.append('---+---+---')
        return '\n'.join(lines)
