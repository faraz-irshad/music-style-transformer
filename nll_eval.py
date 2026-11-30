"""Compatibility controller entry point for NLL evaluation."""
from accompaniment.research.evaluation.nll_eval import main

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    main(args.config)
