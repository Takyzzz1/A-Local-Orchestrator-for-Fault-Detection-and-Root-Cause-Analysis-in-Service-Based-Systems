"""Write the selected CPU checkpoint checksums for one completed stage."""
import argparse
import hashlib
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('gnn0', 'gnn1', 'gnn2', 'gnnp'))
    stage = parser.parse_args().stage
    directory = Path('runs/rcaeval-v2/gnn-app') / stage
    models = sorted(directory.glob('*.pt'))
    expected = 3 if stage == 'gnn0' else 14
    if len(models) != expected:
        raise ValueError(f'Expected {expected} checkpoints, found {len(models)}')
    with (directory / 'CHECKPOINTS.sha256').open('x', encoding='ascii') as stream:
        for path in models:
            with path.open('rb') as binary:
                stream.write(f'{hashlib.file_digest(binary, "sha256").hexdigest()} {path.name}\n')


if __name__ == '__main__':
    main()
