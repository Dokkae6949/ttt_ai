#!/usr/bin/env python3
"""
TicTacToe AI Application - Main Entry Point
"""
import sys
import argparse
from tictactoe_model import TicTacToeModel
from trainer import TicTacToeTrainer

def main():
    parser = argparse.ArgumentParser(description="TicTacToe AI Application")
    parser.add_argument('--train', action='store_true', help='Train the AI')
    parser.add_argument('--episodes', type=int, default=10000, help='Number of training episodes')
    parser.add_argument('--play', action='store_true', help='Play against AI (requires GUI)')
    parser.add_argument('--visualize', action='store_true', help='Generate visualizations')
    
    args = parser.parse_args()
    
    if args.train:
        print("=" * 60)
        print("TIC-TAC-TOE AI TRAINING")
        print("=" * 60)
        
        # Create two AI models
        model_x = TicTacToeModel(alpha=0.1, gamma=0.9, epsilon=0.1)
        model_o = TicTacToeModel(alpha=0.1, gamma=0.9, epsilon=0.1)
        
        # Create trainer
        trainer = TicTacToeTrainer(model_x, model_o)
        
        # Train AI vs AI
        print(f"Training for {args.episodes} episodes...")
        print("AI will play against itself to learn.")
        print("Progress will be shown every 1000 episodes.")
        print()
        
        stats = trainer.train(episodes=args.episodes)
        
        print("\nTraining complete!")
        print(f"Model saved as 'tictactoe_model_final.pkl'")
    
    elif args.play:
        try:
            from tictactoe_ui import main as ui_main
            ui_main()
        except ImportError as e:
            print("Error: GUI requires Tkinter")
            print(f"Details: {e}")
            sys.exit(1)
    
    elif args.visualize:
        try:
            import matplotlib.pyplot as plt
            print("Generating visualizations...")
            # You would call your visualization functions here
            print("See training_visualization.ipynb for interactive visualizations")
        except ImportError:
            print("Error: Visualization requires matplotlib")
            sys.exit(1)
    
    else:
        parser.print_help()
        print("\nExamples:")
        print("  python main.py --train --episodes 5000")
        print("  python main.py --play")
        print("  python main.py --visualize")

if __name__ == "__main__":
    main()
