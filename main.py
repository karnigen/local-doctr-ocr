import argparse
import json
import os
from pathlib import Path

from server import recognize_once, request_ocr, stop_server


PROJECT_DIR = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Run local docTR OCR on an image or PDF.")
    parser.add_argument("input", type=Path, nargs="?", help="Image or PDF to recognize")
    parser.add_argument("--config", type=Path, default=PROJECT_DIR / "config.toml")
    parser.add_argument("--output", type=Path, help="Write the full docTR result as JSON")
    parser.add_argument("--stop-server", action="store_true", help="Stop an idle local docTR server")
    args = parser.parse_args()

    try:
        if args.stop_server:
            if args.input or args.output:
                parser.error("--stop-server cannot be combined with an input or --output")
            print(stop_server(args.config.resolve(), os.getppid()))
            return
        if not args.input or not args.input.is_file():
            parser.error(f"Input file does not exist: {args.input}")
        if args.output and args.input.resolve() == args.output.resolve():
            parser.error("Output must not overwrite the input file")

        if os.name == "posix":
            result = request_ocr(args.config.resolve(), args.input.resolve(), os.getppid())
        else:
            result = recognize_once(args.config.resolve(), args.input.resolve())
        print(result["rendered"])
        if args.output:
            args.output.write_text(
                json.dumps(result["exported"], ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            print(f"\nJSON: {args.output}")
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"docTR: {error}\n")


if __name__ == "__main__":
    main()
