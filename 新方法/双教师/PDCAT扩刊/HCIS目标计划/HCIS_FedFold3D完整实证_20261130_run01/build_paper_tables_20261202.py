#!/usr/bin/env python3
"""Assemble the paper-facing table JSON from the frozen aggregates (no hand-typed numbers)."""
import argparse
import json
from pathlib import Path

SC200_SITE = 'e5__site'
E5_SC200 = ('e5__clean', 'e5__uniform_label__p10', 'e5__uniform_label__p20',
            'e5__uniform_label__p30', 'e5__uniform_label__p40',
            'e5__semantic_near__p10', 'e5__semantic_near__p20',
            'e5__semantic_near__p30', 'e5__semantic_near__p40')


def agg_index(document):
    return {(row['block'], row['branch']): row for row in document['aggregates']}


def take(index, block, branches):
    out = {}
    for branch in branches:
        row = index.get((block, branch))
        out[branch] = None if row is None else {k: row[k] for k in ('n', 'mean', 'stdev', 'min', 'max')}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frozen', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    frozen = json.loads(Path(args.frozen).read_text(encoding='utf-8'))
    index = agg_index(frozen)

    e2_common = ['source_p0', 'e2__iid__local_only', 'e2__iid__fedproto', 'e2__iid__fedavg',
                 'e2__iid__fedprox', 'e2__iid__sgca', 'e2__dirichlet_b01__local_only',
                 'e2__dirichlet_b01__fedavg', 'e2__dirichlet_b01__fedprox',
                 'e2__dirichlet_b01__fedproto', 'e2__dirichlet_b01__sgca',
                 'e2__dirichlet_b05__local_only', 'e2__dirichlet_b05__fedavg',
                 'e2__dirichlet_b05__fedprox', 'e2__dirichlet_b05__sgca',
                 'e2__one_room__local_only', 'e2__one_room__fedavg', 'e2__one_room__fedprox',
                 'e2__one_room__fedproto', 'e2__one_room__sgca',
                 'e2__loso__scalar_calibrated', 'e2__loso__iid', 'e2__loso__one_room',
                 'e2__loso__dirichlet_b01', 'e2__loso__dirichlet_b05',
                 'e2__sgca_central', 'e2__central_uniform_ridge', 'e2__sgca_archived_mix']
    e4_branches = []
    for tag in ('0p5', '1', '2', '5', '10'):
        e4_branches += ['e4__W_eps%s_naive' % tag, 'e4__W_eps%s_second_order' % tag]
    e4_branches += ['e4__W_epsinf_clip_only', 'e4__W_unclipped_probe_reference']
    e4_branches += ['e4__eps%s__spectral_damping' % tag for tag in ('0p5', '1', '2', '5', '10', 'inf')]
    e4_branches += ['e4__spectral__eps%s' % tag for tag in ('0p5', '1', '2', '5', '10', 'inf')]
    e4_branches += ['e4__dp_fedavg_v2__eps%s' % tag for tag in ('0p5', '1', '2', '5', '10', 'inf')]

    document = {
        'schema': 'hcis_fedfold_paper_tables_v1',
        'source_frozen': str(args.frozen),
        'e2': {
            'sc200_dual': take(index, 'E2.sc200.dual', e2_common),
            'scpp_dual': take(index, 'E2.scpp.dual', e2_common),
            'sc200_hop3d': take(index, 'E2.sc200.hop3d', e2_common),
            'scpp_hop3d': take(index, 'E2.scpp.hop3d', e2_common),
        },
        'e3': {
            'sc200_batch_curve': take(index, 'E2.sc200.dual', ['e3__batch_%02d' % i for i in range(1, 11)]),
            'sc200_withdraw_rejoin': take(index, 'E2.sc200.dual',
                                          ['e3__withdraw_10', 'e3__withdraw_20', 'e3__withdraw_40',
                                           'e3__rejoin_10', 'e3__rejoin_20', 'e3__rejoin_40']),
        },
        'e4': {
            'sc200_dual': take(index, 'E2.sc200.dual', e4_branches),
            'sc200_hop3d': take(index, 'E2.sc200.hop3d', e4_branches),
            'scpp_dual': take(index, 'E2.scpp.dual', e4_branches),
            'scpp_dp7': take(index, 'E4.scpp.dp7', e4_branches),
        },
        'e5': {
            'pure_readout_sc200': take(index, 'E2.sc200.dual',
                                       [SC200_SITE + '__clean__' + arm for arm in
                                        ('raw_sgca', 'loso_ce_mad', 'median_psd', 'trimmed_psd')]
                                       + [SC200_SITE + '__%s__%s__%s' % (family, level, arm)
                                          for family in ('uniform_label', 'semantic_near')
                                          for level in ('p10', 'p20', 'p30', 'p40')
                                          for arm in ('raw_sgca', 'loso_ce_mad', 'median_psd', 'trimmed_psd')]),
            'fused_sc200': take(index, 'E5.sc200.fused',
                                ['%s__%s' % (base, arm) for base in E5_SC200
                                 for arm in ('raw_sgca', 'loso_gate', 'median_psd', 'trimmed_psd')]),
        },
    }
    Path(args.out).write_text(json.dumps(document, ensure_ascii=True, indent=1, allow_nan=False) + '\n',
                              encoding='utf-8')
    print(json.dumps({'out': args.out, 'bytes': Path(args.out).stat().st_size}, ensure_ascii=True))


if __name__ == '__main__':
    main()
