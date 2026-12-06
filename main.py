import argparse
import os
import sys

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.core.chessgame import AI_TIME, HUMAN_COLOR, OPPONENT, main


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Play Chess against aiplayer or nnueplayer")
    parser.add_argument(
        "--opponent",
        choices=["aiplayer", "nnueplayer"],
        default=OPPONENT,
        help="Choose AI opponent (default: nnueplayer)",
    )
    parser.add_argument(
        "--color",
        choices=["white", "black"],
        default=HUMAN_COLOR,
        help="Choose human color: white or black (default: white)",
    )
    parser.add_argument(
        "--time",
        type=float,
        default=AI_TIME,
        help="Max AI thinking time in seconds for nnueplayer (default: 6.0)",
    )
    args = parser.parse_args()
    main(opponent=args.opponent, human_color=args.color, ai_time=args.time)
