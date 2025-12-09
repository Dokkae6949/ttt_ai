"""
Trainer for AI vs AI training.
"""
import numpy as np
import pickle
import os
from typing import Dict, Tuple
from tictactoe_game import TicTacToeGame
from tictactoe_model import TicTacToeModel
from datetime import datetime
from collections import defaultdict

class TicTacToeTrainer:
    """Trains TicTacToe AI by having AI play against itself."""
    
    def __init__(self, model_x: TicTacToeModel, model_o: TicTacToeModel):
        """
        Initialize trainer with two models.
        
        Args:
            model_x: Model playing as X (goes first)
            model_o: Model playing as O (goes second)
        """
        self.model_x = model_x
        self.model_o = model_o
        self.training_stats = {
            'x_wins': 0,
            'o_wins': 0,
            'draws': 0,
            'q_table_sizes': [],
            'episode_rewards_x': [],
            'episode_rewards_o': []
        }
    
    def play_training_game(self) -> Tuple[int, Dict]:
        """
        Play a single training game between the two AI models.
        
        Returns:
            Tuple of (winner, game_data)
        """
        game = TicTacToeGame()
        game_history = []  # List of (state_key, action, player)
        
        while not game.game_over:
            # Choose action based on current player
            if game.current_player == 1:
                action = self.model_x.get_action(game, training=True)
            else:
                action = self.model_o.get_action(game, training=True)
            
            # Store state before move
            state_key = game.get_state_key()
            
            # Make move
            if action != -1:
                game.make_move_by_index(action)
                game_history.append((state_key, action, game.current_player))
            else:
                break  # No valid moves
        
        # Determine rewards
        winner = game.winner
        if winner == 1:
            reward_x, reward_o = 1, -1
        elif winner == -1:
            reward_x, reward_o = -1, 1
        else:
            reward_x, reward_o = 0.1, 0.1  # Small positive reward for draw
        
        # Update models using game history
        for i, (state_key, action, player) in enumerate(game_history):
            # Get next state
            next_state_key = game.get_state_key() if i == len(game_history) - 1 else game_history[i + 1][0]
            done = (i == len(game_history) - 1)
            
            if player == 1:
                self.model_x.update(state_key, action, reward_x, next_state_key, done)
            else:
                self.model_o.update(state_key, action, reward_o, next_state_key, done)
        
        # Update statistics
        if winner == 1:
            self.training_stats['x_wins'] += 1
        elif winner == -1:
            self.training_stats['o_wins'] += 1
        else:
            self.training_stats['draws'] += 1
        
        self.training_stats['episode_rewards_x'].append(reward_x)
        self.training_stats['episode_rewards_o'].append(reward_o)
        
        return winner, {
            'moves': len(game_history),
            'final_state': game.get_state_key()
        }
    
    def train(self, episodes: int = 10000, save_interval: int = 1000, 
              model_name: str = "tictactoe_model"):
        """
        Train the AI models for specified number of episodes.
        
        Args:
            episodes: Number of training episodes
            save_interval: Save model every N episodes
            model_name: Base name for saved models
        """
        print(f"Starting AI vs AI training for {episodes} episodes...")
        print("=" * 60)
        
        for episode in range(1, episodes + 1):
            winner, game_data = self.play_training_game()
            
            # Print progress
            if episode % 1000 == 0 or episode == 1 or episode == episodes:
                total = episode
                x_win_rate = self.training_stats['x_wins'] / total
                o_win_rate = self.training_stats['o_wins'] / total
                draw_rate = self.training_stats['draws'] / total
                
                print(f"Episode {episode}/{episodes}")
                print(f"  X wins: {self.training_stats['x_wins']} ({x_win_rate:.1%})")
                print(f"  O wins: {self.training_stats['o_wins']} ({o_win_rate:.1%})")
                print(f"  Draws: {self.training_stats['draws']} ({draw_rate:.1%})")
                
                # Merge Q-tables periodically
                if episode % 500 == 0:
                    self._merge_q_tables()
                    self.training_stats['q_table_sizes'].append(len(self.model_x.q_table))
                    print(f"  Q-table size: {len(self.model_x.q_table)} unique states")
            
            # Save model periodically
            if episode % save_interval == 0:
                self.save_models(f"{model_name}_ep{episode}.pkl")
        
        # Save final models
        self.save_models(f"{model_name}_final.pkl")
        
        # Print final statistics
        print("\n" + "=" * 60)
        print("TRAINING COMPLETE!")
        print("=" * 60)
        self.print_statistics()
        
        return self.training_stats
    
    def _merge_q_tables(self):
        """Merge Q-tables from both models (take maximum Q-values)."""
        merged_q = defaultdict(lambda: np.zeros(9))
        
        # Combine all state keys
        all_keys = set(list(self.model_x.q_table.keys()) + list(self.model_o.q_table.keys()))
        
        for key in all_keys:
            # Take maximum Q-value for each action
            max_q = np.maximum(self.model_x.q_table[key], self.model_o.q_table[key])
            merged_q[key] = max_q
        
        # Update both models
        self.model_x.q_table = merged_q
        self.model_o.q_table = merged_q
    
    def save_models(self, filename: str):
        """Save both models to a file."""
        model_data = {
            'q_table': dict(self.model_x.q_table),
            'alpha': self.model_x.alpha,
            'gamma': self.model_x.gamma,
            'epsilon': self.model_x.epsilon,
            'training_stats': self.training_stats,
            'timestamp': datetime.now().isoformat()
        }
        
        with open(filename, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"Models saved to {filename}")
    
    def load_models(self, filename: str):
        """Load models from a file."""
        if os.path.exists(filename):
            with open(filename, 'rb') as f:
                model_data = pickle.load(f)
            
            self.model_x.q_table = defaultdict(lambda: np.zeros(9), model_data['q_table'])
            self.model_o.q_table = defaultdict(lambda: np.zeros(9), model_data['q_table'])
            self.training_stats = model_data.get('training_stats', self.training_stats)
            print(f"Models loaded from {filename}")
        else:
            print(f"Model file {filename} not found")
    
    def print_statistics(self):
        """Print training statistics."""
        total_games = sum(self.training_stats[k] for k in ['x_wins', 'o_wins', 'draws'])
        
        print(f"Total games played: {total_games}")
        print(f"X wins: {self.training_stats['x_wins']} ({self.training_stats['x_wins']/total_games:.1%})")
        print(f"O wins: {self.training_stats['o_wins']} ({self.training_stats['o_wins']/total_games:.1%})")
        print(f"Draws: {self.training_stats['draws']} ({self.training_stats['draws']/total_games:.1%})")
        print(f"Q-table size: {len(self.model_x.q_table)} unique states")
        
        # Print some example Q-values
        print("\nExample Q-values for empty board:")
        empty_state = '0' * 9
        q_values = self.model_x.q_table[empty_state].reshape(3, 3)
        print(q_values)
