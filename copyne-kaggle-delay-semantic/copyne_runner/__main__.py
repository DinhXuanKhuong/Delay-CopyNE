import argparse
from .runner import run

parser = argparse.ArgumentParser()
parser.add_argument("--config", required=True)
args = parser.parse_args()
directory = run(args.config)
