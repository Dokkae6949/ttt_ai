"""
Interface for playing against the AI.
"""
import numpy as np
from typing import Tuple
from tictactoe_game import TicTacToeGame
from tictactoe_model import TicTacToeModel

class TicTacToePlayer:
    """Interface for playing TicTacToe against AI."""
    
    def __init__(self, model: TicTacToeModel, human_player: int = 1):
        """
        Initialize player.
        
        Args:
            model: Trained AI model
            human_player: 1 for X (goes first), -1 for O (goes second)
        """
        self.model = model
        self.human_player = human_player
        self.game = TicTacToeGame()
        self.ai_thinking = False
    
    def reset(self):
        """Reset the game."""
        self.game = TicTacToeGame()
        self.ai_thinking = False
    
    def human_move(self, row: int, col: int) -> Tuple[bool, str]:
        """
        Make a human move.
        
        Returns:
            Tuple of (success, message)
        """
        if self.game.game_over:
            return False, "Game is over!"
        
        if self.game.current_player != self.human_player:
            return False, "Not your turn!"
        
        if not self.game.is_valid_move(row, col):
            return False, "Invalid move!"
        
        self.game.make_move(row, col)
        
        if self.game.game_over:
            return True, self._get_game_result()
        
        return True, "Move accepted!"
    
    def ai_move(self) -> Tuple[bool, int, float, str]:
        """
        Make AI move.
        
        Returns:
            Tuple of (success, move_index, confidence, message)
        """
        if self.game.game_over:
            return False, -1, 0.0, "Game is over!"
        
        if self.game.current_player == self.human_player:
            return False, -1, 0.0, "Not AI's turn!"
        
        # Get AI move
        ai_player = -1 if self.human_player == 1 else 1
        move_index, confidence = self.model.get_best_move(self.game)
        
        if move_index == -1:
            return False, -1, 0.0, "No valid moves!"
        
        # Make the move
        row, col = divmod(move_index, 3)
        self.game.make_move(row, col)
        
        if self.game.game_over:
            return True, move_index, confidence, self._get_game_result()
        
        return True, move_index, confidence, f"AI played position {move_index}"
    
    def get_ai_recommendation(self) -> Tuple[int, float]:
        """
        Get AI's recommendation for human player.
        
        Returns:
            Tuple of (recommended_move_index, confidence)
        """
        if self.game.game_over or self.game.current_player != self.human_player:
            return -1, 0.0
        
        return self.model.get_best_move(self.game)
    
    def get_board(self) -> np.ndarray:
        """Get current board state."""
        return self.game.board
    
    def get_current_player(self) -> int:
        """Get current player (1 for X, -1 for O)."""
        return self.game.current_player
    
    def is_game_over(self) -> bool:
        """Check if game is over."""
        return self.game.game_over
    
    def get_winner(self) -> int:
        """Get winner (1 for X, -1 for O, 0 for draw)."""
        return self.game.winner
    
    def _get_game_result(self) -> str:
        """Get game result message."""
        if not self.game.game_over:
            return "Game in progress"
        
        if self.game.winner == 1:
            return "X wins!"
        elif self.game.winner == -1:
            return "O wins!"
        else:
            return "It's a draw!"
