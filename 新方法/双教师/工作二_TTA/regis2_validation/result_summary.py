#!/usr/bin/env python3
"""Print the sealed two-seed regis2 aggregate without running evaluation again."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--evaluation-dir', required=True)
    args = parser.parse_args()
    root = Path(args.evaluation_dir)
    saved = json.loads((root / 'results_summary.json').read_text(encoding='utf-8'))
    keys = ('base_iou', 'novel_iou', 'hm', 'mean_iou', 'accuracy')
    aggregate = {seed: {name: {key: row['metrics'][key] for key in keys}
                        for name, row in arms.items()} for seed, arms in saved['aggregate'].items()}
    print(json.dumps(dict(aggregate=aggregate, gates=saved['gates'], mean=saved['mean_across_inference_rng_seeds'],
        elapsed_seconds=saved['elapsed_seconds'], verified_prediction_scenes=saved['verified_prediction_scenes'],
        query_labels_read=saved['query_labels_read'], source_model_update_count=saved['source_model_update_count']),
        ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
