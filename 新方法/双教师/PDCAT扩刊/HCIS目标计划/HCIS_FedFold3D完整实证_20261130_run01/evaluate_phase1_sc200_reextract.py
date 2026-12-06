#!/usr/bin/env python3
"""CPU scoring for native SC200 Phase1 re-extraction queries, one seal per registration."""

import sys

if __name__ == '__main__' and not (sys.flags.isolated and sys.dont_write_bytecode):
    raise SystemExit('Invoke with Python -I -B.')

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from typing import NamedTuple
import zipfile
import zlib


ENTRY = Path(__file__).resolve()
ENGINE_FILE = 'evaluate_phase1_matrix.py'
ENGINE_SHA256 = '56a5181852dce8851f41f5d3b0519701bb8839a5742b692e3f12b4f4c2a4d2d9'
QUERY_SHA256 = 'f57c2ebfe1b90cf5aac5663ed006cab34f358ab9b1a71948cef7f1727412f7a7'
UNION_SHA256 = '21583db58f43969c225b1a4b25f7c8570f846a8f65db7b518319be016eb8f74d'
DUAL_SHA256 = 'e08db94d1cf934e692be19717e7e6a37975b6f0891e7329111ecc0e1ca75a243'
DUAL_LEDGER_SHA256 = 'bae05dafa62dbb7d277896c86f48583182da48274c7a620de64904a7c039d471'
DUAL_LAUNCH_SHA256 = '4ee57f495d662995bb68758dfac369fa6e853e6afe5e448e3a11173b9e199559'
DUAL_SOURCE_MAP_SHA256 = 'd71aac01d4a27513ca887a4f8085db1b0b491a0a3dbdbfa49caed8e39b8c3368'
LEGACY_PHASE1_R1_SHA256 = '0f3a135d6c64201ccac2ab00342fb79174ad01daa546bc68865e46054aa35997'
LEGACY_DUAL_R1_SHA256 = 'd7cbb97e71d539c2912af5071e156bd6639f7297fc06e7f7ce6d881a903f13a7'
UNION_SCOPE = 'HOP3D selected rows; no cross-teacher count equality asserted'
DUAL_SCOPE = 'E6 fixed HOP3D authorized train rows; not a replay of the historical dual support sampling'
COORD_POLICY = 'HOP-pinned rows rechecked against raw train coord.npy; dual bank omits coordinates'
PREDICTION_SCHEMA = 'phase1_sc200_reextract_native_query_seal_v1'
EVALUATION_SCHEMA = 'hcis_fedfold_phase1_sc200_reextract_evaluation_v1'
SUPPORT_MEMBERS = {'bank.npz', 'identity.json', 'plan.json', 'support_manifest.json', 'runtime.json'}
DUAL_CONFIGS = {
    2: '486971357b5a3620d8d70c171281cbaea5144fcc5575cd2e26b717883b378554',
    3: '449454b8ad38c89672d8468c29ce0c7e81c077b6c4a183490ed542cbbf8fc889',
    4: '6c9ea485c74be5a61e40f6ea1d3674f6c5c2cdc6c822c5090572cf192d0939c9',
    5: 'a683fbd57d5d0bf018d905cdd23055babcc86c2917ad0d7d95ba4e2a4dc4d20b',
}


class Roster(NamedTuple):
    seal: str
    keys: str
    registration: str
    entries: str
    rows: int
    scenes: int
    rooms: int


# HOP3D exact authorized train roster pins from the locked union worker.
ROSTERS = {
    1: Roster('45b8f60a43eb8aa39a4041992782bd3929142056a836c75ca6142364c5c9be45',
              'd26d5f099b043328745249f546bad6fb19de3d358a5ec31747adac7ab2d6d39a',
              'b5aee2c665bac6247f84bf2964a461523a92ce99fb73c5577bd309cbfa903945',
              '6edff36ddb06a4a707e7ba79631fc05874b6fb914e2208048eaed61c8c5dbc77', 7142, 238, 194),
    2: Roster('9ab6f05e2eb74112732d3dbd33931caeb1ad69cc72c1c9e19afb554b546c17a3',
              'bbfa010334b7192ee61708ea23c45049af2df58455a7d4de9df43b6919bc8fe3',
              'c85537b9fbfd0fb833d46f4cce4705463ea90b7dc3cd9915026129893f776ced',
              'c958f190364e014736976e4926285490ea44278b86ad62a3971619b95b39bea7', 7183, 237, 194),
    3: Roster('b792972228aad464963a8547e3c5fd40b57ded6f6fee08ab70cdc75dcb1cd249',
              '8d7c9dcaa331be61a683bfb8041b49687c77baea9a020fa92bb71b916406b694',
              '4a0875787e2d9c694faa2990c64847dd3d946f224f62495855c8318e352af15d',
              '885c6484c80a8109f0a5b08f7f07be03b5079d0a46f8547fb4e21a99a4cf4248', 7202, 235, 193),
    4: Roster('7d08e9e2f2a47bb607f6a769ccd08694e73159062594eee1ec09af8ef27ca86b',
              '61b1ee5a69d9fca6c7b42cd2c5c806d6d66e1df1b0da35f504cc496649dbf912',
              'b510b2af255e97a67af1a7c116651c08055be882f65ec618bd072b6b0ac4bd3a',
              '2dd6acb33bbcb15aef8e7cbeaa71e624441852747b55b2ebae8f248befedae6c', 7116, 237, 193),
    5: Roster('855d6ec507ba8fa92a2c8cfe10ba69129a172a977365563d0bf0afdc80e45494',
              '78779ade446049541f7f81a3ccdb6e49a0a47eb152e93443bdc11fdbae6d8fec',
              '67ad47f71c464ca4020a6614cf879f3ce2915fe755e7ced2da0fdd09961a43ed',
              '8997824468afae9aadde9799509a8b5581a1fe682e60c5f93a8a56995a559fc6', 7161, 237, 185),
}


class Receipt(NamedTuple):
    sha256: str
    hop_bank: str
    hop_plan: str
    plan: str
    model_state: str


def isolated():
    if not (sys.flags.isolated and sys.dont_write_bytecode):
        raise ValueError('Invoke with Python -I -B.')


def load_scorers():
    isolated()
    path = ENTRY.with_name(ENGINE_FILE)
    if path.resolve(strict=True) != path or not path.is_file():
        raise ValueError(f'Redirected locked scorer: {path}')
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != ENGINE_SHA256:
        raise ValueError(f'Locked scorer SHA-256 mismatch: {path}')
    spec = importlib.util.spec_from_file_location('_hcis_locked_phase1_scorer', path)
    engine = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = engine
    exec(compile(payload, str(path), 'exec'), engine.__dict__)
    return engine, engine.load_core()


def key(reg):
    return f'sc200_k5_r{reg}'


def matches(actual, expected):
    return isinstance(actual, dict) and all(k in actual and type(actual[k]) is type(v) and actual[k] == v
                                            for k, v in expected.items())


def read_json(engine, core, path, sha):
    return core.decode_seal(engine.read_bound(core, path, sha, core.SEAL_LIMIT))


def read_seal(engine, core, directory, digest, reg, stage):
    seal = read_json(engine, core, directory / 'seal.json', digest)
    core.need(set(seal) == {'schema_version', 'status', 'stage', 'key', 'seed', 'inputs', 'extra', 'files'}
              and matches(seal, dict(schema_version=1, status='complete', stage=stage, key=key(reg), seed=core.SEED))
              and all(isinstance(seal[k], dict) for k in ('inputs', 'extra', 'files'))
              and all(core.is_sha(v) for v in seal['files'].values()), f'{key(reg)}: invalid native {stage} seal')
    return seal['inputs'], seal['extra'], seal['files']


def base_tags(reg):
    return dict(dataset='sc200', key=key(reg), shot=5, regis=reg, support_sha256=ROSTERS[reg].registration)


def phase1_tags(engine, reg):
    pin = engine.PINS['sc200']
    return dict(base_tags(reg), config_sha256=pin.config, checkpoint_sha256=pin.checkpoint,
                teacher_control='frozen_exact_phase1_backbone_only', extractor_worker_sha256=pin.worker)


def check_source(engine, core, tags, expected, label):
    source = tags.get('source_sha256')
    core.need(isinstance(source, dict) and all(core.is_sha(h) for h in source.values())
              and engine.canonical_sha(core, source) == expected, f'{label}: source map differs from frozen identity')


def support_receipt(engine, core, reg, directory, digest, *, dual):
    roster = ROSTERS[reg]
    pin = engine.PINS['sc200']
    tags, extra, files = read_seal(engine, core, directory, digest, reg, 'support')
    core.need(set(files) == SUPPORT_MEMBERS, f'{key(reg)}: incomplete support receipt inventory')
    expected = base_tags(reg)
    if dual:
        state = core.DUAL_STATES[reg - 1]
        expected.update(config_sha256=DUAL_CONFIGS[reg], checkpoint_sha256=core.CHECKPOINTS['dualteacher', 'sc200'][reg - 1],
                        ledger_sha256=DUAL_LEDGER_SHA256, teacher_control='frozen_dualteacher_backbone_only',
                        support_policy='e6_fixed_hop3d_whitelist_not_legacy_sampling')
        source = DUAL_SOURCE_MAP_SHA256
        extra_pin = dict(support_scope=DUAL_SCOPE, rows=roster.rows, paired_key_sha256=roster.keys,
                         model_state_update_count=0, query_data_read=False)
    else:
        state, source = pin.state, pin.source_hash
        expected.update(phase1_tags(engine, reg))
        extra_pin = dict(support_scope=UNION_SCOPE, hop_selected_rows=roster.rows)
    expected.update(hop_seal_sha256=roster.seal, selected_key_sha256=roster.keys)
    label = f'{key(reg)} {"dual re-extract" if dual else "Phase1 union"}'
    core.need(matches(tags, expected) and matches(extra, dict(extra_pin, model_state_sha256=state, source_head_used=False,
                                                              train_segment_loaded=False, query_gt_loaded=False)),
              f'{label}: config, checkpoint, model state or HOP roster mismatch')
    check_source(engine, core, tags, source, label)
    hop_bank, hop_plan = tags.get('hop_bank_sha256'), tags.get('hop_plan_sha256')
    core.need(core.is_sha(hop_bank) and core.is_sha(hop_plan), f'{label}: missing HOP bank or plan ancestry')
    ident, runtime, plan = [read_json(engine, core, directory / n, files[n])
                            for n in ('identity.json', 'runtime.json', 'plan.json')]
    core.need(set(ident) == {'inputs', 'seed', 'model_state_sha256'}
              and matches(ident, dict(inputs=tags, seed=core.SEED, model_state_sha256=state)),
              f'{label}: support identity receipt mismatch')
    if dual:
        core.need(matches(runtime, dict(worker_sha256=DUAL_SHA256, launch_pool_sha256=DUAL_LAUNCH_SHA256,
                                        support_scope=DUAL_SCOPE, scene_passes=roster.scenes, amp=False, tf32=False))
                  and type(runtime.get('fragments')) is int and runtime['fragments'] >= roster.scenes,
                  f'{label}: re-extraction producer receipt mismatch')
    else:
        core.need(matches(runtime, dict(worker_sha256=UNION_SHA256, exact_extractor_sha256=pin.worker,
                                        source_classes=core.BASE, target_classes=core.DATASETS['sc200'].classes,
                                        source_head_used=False, train_segment_loaded=False, query_gt_loaded=False,
                                        feature_union=True, amp=False, tf32=False)), f'{label}: union producer receipt mismatch')
    plan_id = plan.get('plan_sha256')
    core.need(matches(plan, dict(version=1, split='train', shot=5, regis=reg, seed=core.SEED, num_base=core.BASE,
                                num_classes=core.DATASETS['sc200'].classes, registration_sha256=roster.registration,
                                registration_entries_sha256=roster.entries, hop_plan_sha256=hop_plan))
              and plan_id == engine.canonical_sha(core, {k: v for k, v in plan.items() if k != 'plan_sha256'}),
              f'{label}: authorized training plan mismatch')
    # The support bank and per-point data are intentionally not opened by this scorer.
    return Receipt(digest, hop_bank, hop_plan, plan_id, state)


def parse_query(engine, core, dataset, reg, directory, digest, phase1, dual):
    tags, extra, files = read_seal(engine, core, directory, digest, reg, 'query')
    pin, roster = engine.PINS['sc200'], ROSTERS[reg]
    phase_sha = LEGACY_PHASE1_R1_SHA256 if phase1 is None else phase1.sha256
    dual_sha = LEGACY_DUAL_R1_SHA256 if dual is None else dual.sha256
    producer = None if dual is None else DUAL_SHA256
    expected = dict(phase1_tags(engine, reg), query_manifest_sha256=core.SC200_MANIFEST,
                    query_inventory_sha256=core.SC200_GEOMETRY, support_seal_sha256=phase_sha,
                    paired_key_sha256=roster.keys, hop3d_support_seal_sha256=roster.seal,
                    dual_support_seal_sha256=dual_sha, dual_support_worker_sha256=producer)
    core.need(matches(tags, expected), f'{key(reg)}: query config, checkpoint, geometry or support lineage mismatch')
    check_source(engine, core, tags, pin.source_hash, key(reg))
    core.need(matches(extra, dict(model_state_sha256=pin.state, full_query_inventory=True, source_head_used=False,
                                 train_segment_loaded=False, query_gt_loaded=False, class_order='base_first',
                                 label_dtype='uint8', label_shape='one local index per original point',
                                 coordinate_rows_checked=roster.rows, coordinate_policy=COORD_POLICY))
              and type(extra.get('shared_backbone_head_count')) is int and 1 <= extra['shared_backbone_head_count'] <= 5,
              f'{key(reg)}: wrong Phase1 backbone, label layout, coordinate audit or query scope')
    pairing = extra.get('strict_pairing')
    strict = dict(hop_phase1_rows=roster.rows, dual_rows=roster.rows, matched_rows=roster.rows,
                  hop_phase1_only=0, dual_only=0, matched_classes=dataset.classes, matched_key_sha256=roster.keys,
                  same_raw_id_label_disagreements=0, identical_selected_key_sets=True)
    core.need(matches(pairing, strict) and set(pairing) == set(strict), f'{key(reg)}: strict HOP pairing differs')
    engine.check_readout(core, extra, pin)
    scenes = extra.get('scenes')
    axes = core.checked_axes(dataset, scenes)
    expected_files = {f'predictions/{s}.npy' for s, _ in axes} | {'runtime.json', 'raw_sgca.npz'}
    core.need(set(files) == expected_files, f'{key(reg)}: wrong query file inventory')
    rows = []
    for (scene, n), row in zip(axes, scenes):
        seed = int(engine.canonical_sha(core, [core.SEED, 'val', scene])[:8], 16)
        core.need(matches(row, dict(original_mapping='identity', scene_seed=seed, sha256=files[f'predictions/{scene}.npy']))
                  and core.is_sha(row.get('argmax_sha256'))
                  and all(type(row.get(k)) is int and row[k] > 0 for k in ('fragments', 'min_point_visits', 'max_point_visits'))
                  and row['min_point_visits'] <= row['max_point_visits'], f'{scene}: invalid original point-axis receipt')
        rows.append(core.Prediction(scene, n, scene + '.bin', row['argmax_sha256'], n))
    run = core.Run(directory, 'seal.json', digest, PREDICTION_SCHEMA, f'phase1_reextract_{key(reg)}', dataset,
                   'phase1', reg, pin.checkpoint, pin.state, ('raw_sgca',), tuple(rows))
    provenance = dict(config_sha256=pin.config, registration_sha256=roster.registration,
                      paired_key_sha256=roster.keys, hop3d_support_seal_sha256=roster.seal,
                      support_seal_sha256=phase_sha, dual_support_seal_sha256=dual_sha,
                      dual_support_worker_sha256=producer, union_worker_sha256=UNION_SHA256, worker_sha256=QUERY_SHA256)
    if phase1 is not None:
        provenance.update(hop_bank_sha256=phase1.hop_bank, hop_plan_sha256=phase1.hop_plan,
                          support_plan_sha256=phase1.plan)
    if dual is not None:
        provenance.update(dual_model_state_sha256=dual.model_state, dual_config_sha256=DUAL_CONFIGS[reg],
                          dual_checkpoint_sha256=core.CHECKPOINTS['dualteacher', 'sc200'][reg - 1])
    return engine.Case(run, provenance, dict(files))


def stage_query(engine, core, case, dest):
    reg = case.run.registration
    roster = ROSTERS[reg]
    runtime = read_json(engine, core, case.run.directory / 'runtime.json', case.files['runtime.json'])
    core.need(matches(runtime, dict(exact_extractor_sha256=engine.PINS['sc200'].worker, union_worker_sha256=UNION_SHA256,
                                    dual_reextract_producer_sha256=DUAL_SHA256, coordinate_policy=COORD_POLICY))
              and type(runtime.get('coordinate_scenes')) is int and runtime['coordinate_scenes'] >= roster.scenes
              and type(runtime.get('unique_coordinate_rows')) is int and runtime['unique_coordinate_rows'] >= roster.rows,
              f'{key(reg)}: query extractor, support producer or coordinate receipt mismatch')
    engine.stage_query(core, case, dest)


def indexed(core, rows, label):
    table = {}
    for raw_reg, path, sha in rows:
        core.need(raw_reg in ('1', '2', '3', '4', '5') and int(raw_reg) not in table and core.is_sha(sha),
                  f'{label} requires a distinct registration 1..5, directory and lowercase SHA-256')
        table[int(raw_reg)] = (core.absolute(path), sha)
    return table


def evaluate(engine, core, predictions, phase1_support, dual_support, out, scratch=None, *, datasets=None):
    isolated()
    datasets = core.DATASETS if datasets is None else datasets
    queries = indexed(core, predictions, '--pred')
    phase1 = indexed(core, phase1_support, '--phase1-support')
    dual = indexed(core, dual_support, '--dual-support')
    required = set(queries) - {1}
    core.need(queries and required <= set(phase1) <= set(queries) and set(dual) == required,
              'each requested r2-r5 requires one Phase1 union and one new dual support receipt; r1 has fixed legacy dual')
    roots = [path for table in (queries, phase1, dual) for path, _ in table.values()]
    _, out, scratch, _ = engine.checked_locations(core, roots, out, scratch, datasets, None)
    core.need(len({v[1] for v in queries.values()}) == len(queries), 'query seal SHA-256 values must be distinct')
    cases = []
    for reg in sorted(queries):
        a = None
        if reg in phase1:
            a = support_receipt(engine, core, reg, *phase1[reg], dual=False)
        b = support_receipt(engine, core, reg, *dual[reg], dual=True) if reg in dual else None
        core.need(b is None or (a.sha256 != b.sha256 and (a.hop_bank, a.hop_plan, a.plan) == (b.hop_bank, b.hop_plan, b.plan)),
                  f'{key(reg)}: Phase1 union and dual re-extraction do not share the exact HOP roster plan')
        cases.append(parse_query(engine, core, datasets['sc200'], reg, *queries[reg], a, b))
    return engine.run_adapted(core, cases, lambda c, case, p: stage_query(engine, c, case, p), out, scratch,
                              EVALUATION_SCHEMA, {ENTRY.name: core.sha(ENTRY.read_bytes()), ENGINE_FILE: ENGINE_SHA256,
                                                  'evaluate_multihead_matrix.py': engine.CORE_SHA256})


def main(argv=None):
    isolated()
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name, help_text in (
        ('pred', 'repeat for each re-extraction query result'),
        ('phase1-support', 'actual Phase1 union child; omit only for historical r1'),
        ('dual-support', 'actual new e08d re-extraction support result for r2-r5; do not pass for r1'),
    ):
        parser.add_argument('--' + name, action='append', nargs=3, required=name == 'pred', default=[],
                            metavar=('REGIS', 'DIR', 'SEAL_SHA256'), help=help_text)
    parser.add_argument('--out', type=Path, required=True, help='new evaluation directory')
    parser.add_argument('--scratch-dir', type=Path, help='private snapshot parent; defaults to output parent')
    args = parser.parse_args(argv)
    try:
        engine, core = load_scorers()
        digest = evaluate(engine, core, args.pred, args.phase1_support, args.dual_support, args.out, args.scratch_dir)
    except (OSError, ValueError, RuntimeError, TypeError, EOFError, OverflowError, zipfile.BadZipFile, zlib.error) as exc:
        print(f'SC200 Phase1 re-extraction evaluation failed: {exc}', file=sys.stderr)
        return 1
    print(json.dumps(dict(output=str(args.out), evaluation_seal_sha256=digest)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
