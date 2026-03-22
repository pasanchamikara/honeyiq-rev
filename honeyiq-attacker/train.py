"""
Generate training data for the classifier.
Run from the honeyiq-attacker directory:
    python train.py [--samples N] [--seed S] [--out PATH]
"""
import argparse
import os
from app.simulator import generate_sessions


def main():
    parser = argparse.ArgumentParser(description="Generate labeled attack session data")
    parser.add_argument("--samples", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="data/sessions.csv")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    print(f"Generating {args.samples} sessions (seed={args.seed})...")
    df = generate_sessions(n_samples=args.samples, seed=args.seed)
    df.to_csv(args.out, index=False)

    print(f"Saved to {args.out}")
    print("\nClass distribution:")
    print(df["attack_cat"].value_counts())


if __name__ == "__main__":
    main()
