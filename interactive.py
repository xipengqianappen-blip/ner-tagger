"""Interactive NER prediction in the terminal."""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from predict import NERPredictor


# Entity label to color mapping (ANSI escape codes)
COLORS = {
    "PER": "\033[1;34m",   # Bold Blue
    "ORG": "\033[1;32m",   # Bold Green
    "LOC": "\033[1;33m",   # Bold Yellow
    "MISC": "\033[1;35m",  # Bold Magenta
}
RESET = "\033[0m"
GRAY = "\033[90m"


def colorize_text(text, entities):
    """Insert ANSI color codes around entity spans in the original text."""
    if not entities:
        return text

    # Sort entities by start position (descending) to insert from right to left
    sorted_ents = sorted(entities, key=lambda e: e["start"], reverse=True)

    colored = list(text)
    for ent in sorted_ents:
        start = ent["start"]
        end = ent["end"]
        label = ent["label"]
        color = COLORS.get(label, "")
        tag_suffix = f"{GRAY}[{label}]{RESET}"

        # Replace the span with colored version
        original_span = text[start:end]
        colored_span = f"{color}{original_span}{RESET}{tag_suffix}"
        colored[start:end] = list(colored_span)

    return "".join(colored)


def print_banner():
    print()
    print("=" * 60)
    print("  🏷️  NER Tagger — Interactive Mode")
    print("=" * 60)
    print()
    print(f"  {COLORS['PER']}PER{RESET} = Person   {COLORS['ORG']}ORG{RESET} = Organization")
    print(f"  {COLORS['LOC']}LOC{RESET} = Location  {COLORS['MISC']}MISC{RESET} = Miscellaneous")
    print()
    print("  Type a sentence and press Enter to extract entities.")
    print("  Type 'quit' or 'exit' to leave.")
    print("=" * 60)


def main():
    model_path = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/best_model"

    if not os.path.exists(model_path):
        print(f"Error: Model not found at '{model_path}'")
        print("Please run training first: python src/train.py --config configs/default.yaml")
        sys.exit(1)

    print("Loading model...")
    predictor = NERPredictor(model_path)
    print_banner()

    while True:
        try:
            text = input(f"\n{GRAY}>>>{RESET} ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not text:
            continue
        if text.lower() in ("quit", "exit", "q"):
            print("Bye!")
            break

        entities = predictor.predict(text)

        if entities:
            print(f"\n  {colorize_text(text, entities)}")
            print()
            for ent in entities:
                color = COLORS.get(ent["label"], "")
                print(f"  {color}■{RESET} {ent['text']:<20s} {color}{ent['label']}{RESET}  (chars {ent['start']}:{ent['end']}, conf n/a)")
        else:
            print(f"\n  {text}")
            print(f"\n  {GRAY}No entities found.{RESET}")


if __name__ == "__main__":
    main()