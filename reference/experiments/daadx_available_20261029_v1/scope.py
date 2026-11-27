"""Available road/cabin media, split membership and cache contracts."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

SCOPE = 'available_paired_media_supplement_v1'
BOUNDARY = ('Available paired road/cabin media under unchanged author split assignment; '
            '139 missing pairs excluded (train 102, val 28, test 9).')


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024**2), b''):
            value.update(chunk)
    return value.hexdigest()


def fingerprint(records):
    values = [{key: row[key] for key in ('file_name', 'split', 'maneuver', 'gaze_eX', 'ego_eX')}
              for row in records]
    values.sort(key=lambda row: (row['split'], row['file_name']))
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def scope_fields(report):
    return {key: report[key] for key in ('evaluation_scope', 'full_official_reproduction',
            'retained_members_sha256', 'author_counts', 'counts', 'excluded_counts', 'boundary')}


def validate_scope(report, records):
    if report.get('evaluation_scope') != SCOPE or report.get('full_official_reproduction') is not False:
        raise ValueError('Require explicit available-media supplement, not full-official flags')
    if not report.get('ready_available_road_cabin') or any(report['overlap'].values()):
        raise ValueError('Available scope is not ready or contains split overlap')
    names = [row['file_name'] for row in records]
    if len(set(names)) != len(names) or fingerprint(records) != report['retained_members_sha256']:
        raise ValueError('Frozen available-member identity changed')
    counts = dict(Counter(row['split'] for row in records))
    if counts != report['counts'] or any(
            counts[split] + report['excluded_counts'][split] != report['author_counts'][split]
            for split in counts):
        raise ValueError('Available/excluded/author counts disagree')


def validate_cache(cache, metadata, report, records):
    validate_scope(report, records)
    if (not metadata.get('cache_complete') or metadata.get('diagnostic_only') is not False
            or metadata.get('response_view') != 'cabin'):
        raise ValueError('Require a complete, non-diagnostic road/cabin cache')
    for key, value in scope_fields(report).items():
        if metadata.get(key) != value:
            raise ValueError(f'Cache scope differs: {key}')
    if metadata['csv_sha256'] != report['csv_sha256']:
        raise ValueError('Parent author CSV hashes differ')
    if metadata['family'] not in ('resnet50', 'qwen36_vlm'):
        raise ValueError('Unsupported main backbone')
    if metadata['family'] == 'qwen36_vlm' and metadata.get('backbone_scope') != 'full_vlm':
        raise ValueError('Full Qwen VLM features are required, not vision-only features')
    expected = {row['file_name']: row for row in records}
    names = cache['names'].tolist()
    if len(names) != len(set(names)) or set(names) != set(expected):
        raise ValueError('Cache must contain all and only frozen available members')
    if cache['features'].shape[:3] != (len(names), 16, 2):
        raise ValueError('Expected 16 paired temporal features per member')
    for index, name in enumerate(names):
        row = expected[name]
        if (str(cache['splits'][index]), int(cache['labels'][index]), int(cache['gaze'][index])) != (
                row['split'], int(row['maneuver']), int(row['gaze_eX'])):
            raise ValueError('Cached member changed its author split or target')


def load_protocol(directory):
    report = json.loads((directory / 'protocol.json').read_text())
    rows = [json.loads(line) for line in (directory / 'manifest.jsonl').read_text().splitlines()]
    validate_scope(report, rows)
    return report, rows


def freeze(parent, output, time_csv):
    source = json.loads((parent / 'protocol.json').read_text())
    rows = [json.loads(line) for line in (parent / 'manifest.jsonl').read_text().splitlines()]
    if len(rows) != sum(source['counts'].values()) or any(source['overlap'].values()):
        raise ValueError('Invalid parent author manifest')
    retained, excluded = [], []
    for row in rows:
        missing = [view for view in ('road', 'cabin') if not row['paths'][view]
                   or not Path(row['paths'][view]).is_file() or not Path(row['paths'][view]).stat().st_size]
        if missing:
            excluded.append({**row, 'reason': 'missing_processed_paired_media', 'missing_views': missing})
        else:
            retained.append(row)
    counts = dict(Counter(row['split'] for row in retained))
    excluded_counts = dict(Counter(row['split'] for row in excluded))
    if counts != {'train': 994, 'val': 285, 'test': 148} or excluded_counts != {'train': 102, 'val': 28, 'test': 9}:
        raise ValueError('Available sample counts differ from the configured cohort')
    with time_csv.open() as handle:
        timing_ids = {Path(row['name']).stem for row in csv.DictReader(handle)}
    fallback = [{key: row[key] for key in ('file_name', 'split')}
                for row in retained if Path(row['file_name']).stem not in timing_ids]
    report = {**source, 'counts': counts, 'author_counts': source['counts'],
              'evaluation_scope': SCOPE, 'full_official_reproduction': False,
              'ready_road_cabin': False, 'ready_road_gaze': False,
              'ready_available_road_cabin': True, 'excluded_counts': excluded_counts,
              'retained_members_sha256': fingerprint(retained),
              'parent_protocol_sha256': digest(parent / 'protocol.json'),
              'parent_manifest_sha256': digest(parent / 'manifest.jsonl'),
              'time_csv_sha256': digest(time_csv), 'time_csv': str(time_csv),
              'timing_fallback': fallback, 'timing_fallback_policy': 'Full clip when author timing row is absent',
              'boundary': BOUNDARY,
              'authorization': 'Available paired-media subset with original splits and recorded missing counts',
              'split_source': 'Unchanged parent CSV assignments; exclusion solely by missing paired processed media, before scores'}
    validate_scope(report, retained)
    output.mkdir(parents=True, exist_ok=False)
    for name, values in (('manifest.jsonl', retained), ('excluded_manifest.jsonl', excluded)):
        (output / name).write_text(''.join(json.dumps(row) + '\n' for row in values))
    (output / 'protocol.json').write_text(json.dumps(report, indent=2))
    print(json.dumps({**scope_fields(report), 'timing_fallback': fallback}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--parent-protocol', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--time-csv', type=Path, required=True)
    args = parser.parse_args()
    freeze(args.parent_protocol, args.output_dir, args.time_csv)
