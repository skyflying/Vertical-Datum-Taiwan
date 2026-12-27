"""Entry point of vdatum.exe, the command line version."""
import sys

from vertical_datum.cli import main

if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="replace")      # file names outside the console code page
    sys.exit(main(sys.argv[1:] or ["--help"]))
