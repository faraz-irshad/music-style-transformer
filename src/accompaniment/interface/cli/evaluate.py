"""Command-line entry point for generation evaluation."""
import argparse


def main(argv: list[str] | None = None) -> None:
    """Run the established generation evaluation command."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args(argv)

    from accompaniment.research.evaluation.evaluate import main as evaluate_main

    evaluate_main(args.config)
