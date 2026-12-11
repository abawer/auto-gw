import sys

from .management import main as management_main


def main(argv=None, run=None, stdin=None, stdout=None, deploy_main=None, home_dir=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    return management_main(
        argv,
        run=run,
        stdin=stdin,
        stdout=stdout,
        deploy_main=deploy_main,
        home_dir=home_dir,
    )


if __name__ == "__main__":
    sys.exit(main())
