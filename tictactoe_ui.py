"""
Simplified Tkinter UI for playing against AI.
"""
import tkinter as tk
from tkinter import ttk, messagebox
import threading
from tictactoe_game import TicTacToeGame
from tictactoe_model import TicTacToeModel
from player import TicTacToePlayer
from trainer import TicTacToeTrainer
import pickle

class TicTacToeUI:
    def __init__(self, root):
        self.root = root
        self.root.title("TicTacToe AI")
        self.root.geometry("700x600")
        
        # Initialize components
        self.model = TicTacToeModel()
        self.player = None
        self.trainer = None
        
        # Colors
        self.colors = {
            'bg': '#2C3E50',
            'x': '#E74C3C',
            'o': '#3498DB',
            'highlight': '#2ECC71'
        }
        
        self.setup_ui()
        self.load_model()
    
    def setup_ui(self):
        # Main container
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Control panel
        control_frame = ttk.LabelFrame(main_frame, text="Controls", padding="10")
        control_frame.grid(row=0, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 10))
        
        # Model controls
        ttk.Button(control_frame, text="Load Model", 
                  command=self.load_model).pack(side=tk.LEFT, padx=5)
        ttk.Button(control_frame, text="Train AI", 
                  command=self.start_training).pack(side=tk.LEFT, padx=5)
        
        # Player selection
        ttk.Label(control_frame, text="Play as:").pack(side=tk.LEFT, padx=(20, 5))
        self.player_var = tk.StringVar(value="X")
        ttk.Radiobutton(control_frame, text="X", variable=self.player_var,
                       value="X", command=self.set_player).pack(side=tk.LEFT)
        ttk.Radiobutton(control_frame, text="O", variable=self.player_var,
                       value="O", command=self.set_player).pack(side=tk.LEFT, padx=(0, 20))
        
        # New game button
        ttk.Button(control_frame, text="New Game",
                  command=self.new_game).pack(side=tk.RIGHT)
        
        # Status display
        self.status_var = tk.StringVar(value="Load a model to begin")
        status_label = ttk.Label(main_frame, textvariable=self.status_var,
                                font=('Arial', 12, 'bold'))
        status_label.grid(row=1, column=0, columnspan=2, pady=(0, 10))
        
        # Game board
        board_frame = ttk.Frame(main_frame)
        board_frame.grid(row=2, column=0, padx=10)
        
        self.buttons = []
        for i in range(9):
            row, col = divmod(i, 3)
            btn = tk.Button(board_frame, text="", font=('Arial', 32, 'bold'),
                          width=3, height=1, command=lambda idx=i: self.on_click(idx))
            btn.grid(row=row, column=col, padx=2, pady=2, sticky=(tk.W, tk.E))
            self.buttons.append(btn)
        
        # Info panel
        info_frame = ttk.LabelFrame(main_frame, text="Game Info", padding="10")
        info_frame.grid(row=2, column=1, sticky=(tk.N, tk.S, tk.E, tk.W), padx=(10, 0))
        
        # AI info
        self.ai_move_var = tk.StringVar(value="AI move: -")
        ttk.Label(info_frame, textvariable=self.ai_move_var).pack(anchor=tk.W, pady=5)
        
        self.confidence_var = tk.StringVar(value="Confidence: -")
        ttk.Label(info_frame, textvariable=self.confidence_var).pack(anchor=tk.W, pady=5)
        
        # Recommendation
        ttk.Label(info_frame, text="AI Suggests:", font=('Arial', 10, 'bold')).pack(anchor=tk.W, pady=(10, 5))
        self.recommendation_var = tk.StringVar(value="-")
        ttk.Label(info_frame, textvariable=self.recommendation_var, 
                 font=('Arial', 10)).pack(anchor=tk.W, pady=5)
        
        # Training progress (hidden)
        self.training_frame = ttk.LabelFrame(main_frame, text="Training Progress")
        self.training_label = ttk.Label(self.training_frame, text="")
        self.training_label.pack(pady=5)
        self.progress = ttk.Progressbar(self.training_frame, mode='indeterminate')
    
    def load_model(self):
        try:
            with open('tictactoe_model_final.pkl', 'rb') as f:
                model_data = pickle.load(f)
            
            self.model.q_table = model_data['q_table']
            self.status_var.set("Model loaded! Select player and start new game.")
            self.new_game()
            
        except FileNotFoundError:
            messagebox.showinfo("No Model", 
                               "No trained model found. Click 'Train AI' to create one.")
    
    def set_player(self):
        human_player = 1 if self.player_var.get() == "X" else -1
        self.player = TicTacToePlayer(self.model, human_player)
        self.new_game()
    
    def new_game(self):
        if self.player is None:
            self.set_player()
        else:
            self.player.reset()
            self.update_display()
            
            # If AI goes first
            if self.player.human_player == -1:  # Human is O, AI is X
                self.root.after(500, self.ai_move)
    
    def on_click(self, button_idx):
        if self.player is None or self.player.is_game_over():
            return
        
        row, col = divmod(button_idx, 3)
        success, message = self.player.human_move(row, col)
        
        if success:
            self.update_display()
            
            if not self.player.is_game_over():
                self.root.after(500, self.ai_move)
        else:
            messagebox.showwarning("Invalid Move", message)
    
    def ai_move(self):
        if self.player is None or self.player.is_game_over():
            return
        
        success, move_idx, confidence, message = self.player.ai_move()
        
        if success:
            self.ai_move_var.set(f"AI move: {move_idx}")
            self.confidence_var.set(f"Confidence: {confidence:.1%}")
            self.update_display()
            
            if self.player.is_game_over():
                messagebox.showinfo("Game Over", message)
        else:
            self.status_var.set(message)
    
    def update_display(self):
        # Update board
        board = self.player.get_board()
        for i in range(9):
            row, col = divmod(i, 3)
            value = board[row, col]
            
            if value == 1:
                self.buttons[i].config(text="X", fg=self.colors['x'])
            elif value == -1:
                self.buttons[i].config(text="O", fg=self.colors['o'])
            else:
                self.buttons[i].config(text="")
        
        # Update status
        if self.player.is_game_over():
            winner = self.player.get_winner()
            if winner == 1:
                self.status_var.set("Game Over - X Wins!")
            elif winner == -1:
                self.status_var.set("Game Over - O Wins!")
            else:
                self.status_var.set("Game Over - Draw!")
        else:
            current = self.player.get_current_player()
            player_symbol = "X" if current == 1 else "O"
            player_type = "Human" if current == self.player.human_player else "AI"
            self.status_var.set(f"{player_type}'s turn ({player_symbol})")
        
        # Update recommendation
        if not self.player.is_game_over() and self.player.get_current_player() == self.player.human_player:
            move_idx, confidence = self.player.get_ai_recommendation()
            if move_idx != -1:
                row, col = divmod(move_idx, 3)
                self.recommendation_var.set(f"Position {move_idx} (Row {row}, Col {col})")
            else:
                self.recommendation_var.set("No valid moves")
    
    def start_training(self):
        def train_thread():
            # Show training frame
            self.training_frame.grid(row=3, column=0, columnspan=2, 
                                    sticky=(tk.W, tk.E), pady=10)
            self.progress.pack(fill=tk.X, padx=10, pady=5)
            self.progress.start()
            
            # Create new models
            model_x = TicTacToeModel(alpha=0.1, gamma=0.9, epsilon=0.1)
            model_o = TicTacToeModel(alpha=0.1, gamma=0.9, epsilon=0.1)
            
            self.trainer = TicTacToeTrainer(model_x, model_o)
            
            # Train
            self.training_label.config(text="Training AI vs AI... This may take a minute.")
            self.root.update()
            
            stats = self.trainer.train(episodes=2000)  # Reduced for UI
            
            # Update main model
            self.model.q_table = model_x.q_table
            
            # Hide training frame
            self.progress.stop()
            self.training_frame.grid_remove()
            
            # Show results
            messagebox.showinfo("Training Complete", 
                               f"Training finished!\n\n"
                               f"X wins: {stats['x_wins']}\n"
                               f"O wins: {stats['o_wins']}\n"
                               f"Draws: {stats['draws']}\n\n"
                               f"Model saved to disk.")
            
            # Reload and restart
            self.load_model()
        
        # Start training in background
        thread = threading.Thread(target=train_thread)
        thread.daemon = True
        thread.start()

def main():
    root = tk.Tk()
    app = TicTacToeUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()
