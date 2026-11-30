"""Command-line entry point for LoRA training."""


def main() -> None:
    """Run the established LoRA training command."""
    from accompaniment.research.training.train_lora import main as train_main

    train_main()
