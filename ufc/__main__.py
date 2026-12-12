"""Позволяет запускать программу командой: python -m ufc <команда>."""

import sys

from ufc.cli import main

if __name__ == "__main__":
    sys.exit(main())
