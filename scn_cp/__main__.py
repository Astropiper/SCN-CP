import argparse

from .features import add_cache_arguments
from .train import add_train_arguments


def main() -> None:
    parser = argparse.ArgumentParser(description="SCN-CP class-incremental bird recognition")
    commands = parser.add_subparsers(dest="command", required=True)
    add_cache_arguments(commands.add_parser("cache", help="Encode CUB images with frozen DINOv2"))
    add_train_arguments(commands.add_parser("train", help="Train and evaluate a class-incremental run"))
    args = parser.parse_args()
    try:
        args.handler(args)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
