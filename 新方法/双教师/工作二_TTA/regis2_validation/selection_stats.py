#!/usr/bin/env python3
"""Print the fixed selected tuples and actual fit counts from a saved stage."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--selection-dir', required=True)
    args = parser.parse_args()
    root = Path(args.selection_dir)
    selection = json.loads((root / 'selection.json').read_text(encoding='utf-8'))
    summary = json.loads((root / 'summary.json').read_text(encoding='utf-8'))
    keys = ('lambda_rel', 'temperature', 'alpha', 'baseline_nll', 'selected_nll', 'improvement')
    result = dict(variants={name: {key: row[key] for key in keys} for name, row in selection['variants'].items()},
                  any_nonzero=selection['any_nonzero'], fit_count=summary['fit_count'],
                  temperature_fit_count=summary['temperature_fit_count'], elapsed_seconds=summary['elapsed_seconds'],
                  support_nodes=summary['support_nodes'], physical_rooms=summary['physical_rooms'],
                  selection_seal_sha256=summary['selection_seal_sha256'], query_labels_read=False,
                  source_model_forward_executed=False, source_model_update_count=0)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
