"""Read-only legacy contracts and explicit LES/LTS input path resolution."""

import csv
import hashlib
import json
import os
import sys
from pathlib import Path


def read_path(path):
    path = str(path)
    if os.environ.get('CORA_CACHEFS') == '1' and path.startswith('/path/to/local-resource'):
        return Path('/path/to/local-resource' + path[len('/path/to/local-resource'):])
    return Path(path)


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024**2), b''):
            value.update(block)
    return value.hexdigest()


def write_new(path, value):
    with Path(path).open('x') as handle:
        json.dump(value, handle, indent=2)


def load_inputs(project):
    legacy = read_path(Path(project) / 'experiments/daadx_available_20261029_v1')
    sys.path.insert(0, str(legacy))
    from scope import load_protocol
    from train_i3d_controls import Videos, seconds
    protocol = read_path(Path(project) / 'outputs/public_bench/daadx_available_protocol_20261029_v1')
    report, records = load_protocol(protocol)
    rows = [{**row, 'paths': {key: str(read_path(value)) if value else value
                             for key, value in row['paths'].items()}} for row in records]
    timing = {}
    with read_path(report['time_csv']).open() as handle:
        for row in csv.DictReader(handle):
            timing.setdefault(Path(row['name']).stem, (seconds(row['start']), seconds(row['end'])))
    return report, rows, Videos, timing


def encoder_class(project):
    sys.path.insert(0, str(read_path(Path(project) / 'experiments/daadx_official_20261028')))
    from vlm_encoder import QwenFullTemporalEncoder
    return QwenFullTemporalEncoder
