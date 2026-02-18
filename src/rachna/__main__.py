"""Entry point for `python -m rachna` or `rachna` CLI."""

import os
import sys

# MPS fallback: unsupported Metal ops fall back to CPU instead of crashing.
# Must be set before torch is first imported anywhere.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")


def _preflight():
    """Quick terminal check before launching the UI."""
    print()
    print("  Rachna (रचना) - Open-Source Text-to-Video Generator")
    print("  ─────────────────────────────────────────────────────")

    v = sys.version_info
    py_ok = v >= (3, 10)
    print(f"  Python: {v.major}.{v.minor}.{v.micro} {'OK' if py_ok else 'NEEDS 3.10+'}")

    if not py_ok:
        print("\n  ERROR: Python 3.10 or higher is required.")
        print("  Install from https://python.org or via your package manager.")
        sys.exit(1)

    # Check llama-cpp-python
    try:
        import llama_cpp
        print("  LLM: llama-cpp-python OK")
    except ImportError:
        print("  LLM: llama-cpp-python not found (pip install llama-cpp-python)")

    print("  All models download from HuggingFace on first use.")
    print()


def main():
    _preflight()

    from rachna.app import run

    port = 8080
    if len(sys.argv) > 1:
        try:
            port = int(sys.argv[1])
        except ValueError:
            pass
    run(port=port)


if __name__ == "__main__":
    main()
