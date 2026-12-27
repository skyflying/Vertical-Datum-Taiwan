"""Vertical Datum Transformation 3.0: window without arguments, command line with them."""
import sys

from vertical_datum.cli import main

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or ["gui"]))
