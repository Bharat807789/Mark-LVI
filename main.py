"""Compatibility entry point for the MARK LIV desktop app.

Keep one startup implementation in jarvis.py so the documented `python
main.py` command always launches the current UI and voice runtime.
"""

from jarvis import main


if __name__ == "__main__":
    main()
