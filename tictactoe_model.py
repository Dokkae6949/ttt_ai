"""
AI model for TicTacToe using Q-learning.
"""
import numpy as np
import random
from collections import defaultdict
from typing import Dict, Tuple, List
from tictactoe_game import TicTacToeGame

class TicTacToeModel:
    """AI model using Q-learning for TicTacToe."""
    
    def __init__(self, alpha: float = 0.1, gamma: float = 0.9, epsilon: float = 0.1):
        """
        Initialize Q-learning model.
        
        Args:
            alpha: Learning rate (0-1)
            gamma: Discount factor (0-1)
            epsilon: Exploration rate (0-1)
        """
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.q_table = defaultdict(lambda: np.zeros(9))  # state_key -> array of 9 Q-values
    
    def get_action(self, game: TicTacToeGame, training: bool = False) -> int:
        """
        Choose an action using epsilon-greedy policy.
        
        Args:
            game: Current game state
            training: Whether we're in training mode (uses epsilon)
            
        Returns:
            Move index (0-8) or -1 if no moves available
        """
        available_moves = game.get_available_move_indices()
        
        if not available_moves:
            return -1
        
        state_key = game.get_state_key()
        
        # Exploration
        if training and random.random() < self.epsilon:
            return random.choice(available_moves)
        
        # Exploitation: choose best move from Q-table
        q_values = self.q_table[state_key]
        
        # Get Q-values for available moves
        move_q_values = [(move, q_values[move]) for move in available_moves]
        
        # Find best move(s)
        max_q = max(q for _, q in move_q_values)
        best_moves = [move for move, q in move_q_values if q == max_q]
        
        return random.choice(best_moves)
    
    def update(self, state_key: str, action: int, reward: float, 
               next_state_key: str, done: bool):
        """
        Update Q-value using Q-learning.
        
        Args:
            state_key: Current state key
            action: Action taken
            reward: Reward received
            next_state_key: Next state key
            done: Whether episode is done
        """
        current_q = self.q_table[state_key][action]
        
        if done:
            target_q = reward
        else:
            next_q_max = max(self.q_table[next_state_key])
            target_q = reward + self.gamma * next_q_max
        
        # Q-learning update rule
        self.q_table[state_key][action] = current_q + self.alpha * (target_q - current_q)
    
    def get_best_move(self, game: TicTacToeGame) -> Tuple[int, float]:
        """
        Get the best move with confidence.
        
        Args:
            game: Current game state
            
        Returns:
            Tuple of (best_move_index, confidence)
        """
        available_moves = game.get_available_move_indices()
        
        if not available_moves:
            return -1, 0.0
        
        state_key = game.get_state_key()
        q_values = self.q_table[state_key]
        
        # Get Q-values for available moves
        move_q_values = [(move, q_values[move]) for move in available_moves]
        move_q_values.sort(key=lambda x: x[1], reverse=True)
        
        best_move, best_q = move_q_values[0]
        
        # Calculate confidence
        if len(move_q_values) > 1:
            second_best_q = move_q_values[1][1]
            confidence = (best_q - second_best_q) / (abs(best_q) + abs(second_best_q) + 1e-10)
            confidence = np.clip(confidence, 0, 1)
        else:
            confidence = 1.0
        
        return best_move, confidence
    
    def predict_q_values(self, game: TicTacToeGame) -> np.ndarray:
        """Get predicted Q-values for current state."""
        state_key = game.get_state_key()
        return self.q_table[state_key].reshape(3, 3)
