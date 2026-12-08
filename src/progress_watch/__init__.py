"""progress-watch: live, full-screen progress of jobs on one or more machines."""
__version__ = "0.1.2"


def main(argv=None) -> int:
    from .cli import main as _main
    return _main(argv)
