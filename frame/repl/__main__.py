"""Main entry point for the FRAME REPL."""

from frame.repl.interface.cli import MathREPLShell

def main():
    """Start the FRAME REPL."""
    repl = MathREPLShell()
    try:
        repl.cmdloop()
    except KeyboardInterrupt:
        print("\nGoodbye!")

if __name__ == '__main__':
    main() 