"""Convenience entry point for a new immutable diagnostic campaign."""
import argparse
from pathlib import Path
from .common import read
from .inventory import inventory


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('inventory',))
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--campaign',type=Path,required=True)
    args=parser.parse_args()
    if args.campaign.exists():raise FileExistsError('Choose a new campaign directory.')
    args.campaign.mkdir(parents=True)
    rows=inventory(read(args.config),args.campaign)
    print(f'Registered {len(rows)} completed checkpoints at {args.campaign}')


if __name__=='__main__':main()
