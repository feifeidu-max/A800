"""Synthetic-only tests of fixed two-view voting and sealing."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import numpy as np

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location('_standard_vote_test', HERE / 'vote.py')
vote = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(vote)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


def fixture(root):
    source, views, baseline = (root / name for name in ('source', 'views', 'baseline'))
    for folder in (source, views, baseline):
        folder.mkdir()
    scene_rows, old_rows, new_rows, base_rows = [], [], [], []
    old_files, new_files, base_files = {}, {}, {}
    for folder, files in ((source, old_files), (views, new_files)):
        write(folder / 'runtime.json', {'synthetic': True})
        files['runtime.json'] = vote.sha(folder / 'runtime.json')
    for index, scene in enumerate(vote.SCENES):
        n = 18 + index
        geometry = {name: {'sha256': str(index % 10) * 64} for name in ('coord', 'color', 'normal')}
        scene_rows.append(dict(scene=scene, physical_room=scene[:9], geometry=geometry))
        ids = np.arange(n, dtype=np.int64)
        p = np.zeros((n, 57), np.float32)
        p[:, :3] = np.asarray([.4, .35, .25], np.float32)
        p[1::2, :3] = np.asarray([.2, .7, .1], np.float32)
        other = np.zeros((2, n, 57), np.float32)
        other[0, :, :3] = [.1, .8, .1]
        other[1, :, :3] = [.1, .1, .8]
        qname = 'scenes/' + scene + '/query.npz'
        (source / qname).parent.mkdir(parents=True)
        np.savez(source / qname, point_id=ids, coord=np.zeros((n, 3), np.float32),
                 feat=np.zeros((n, 256), np.float32), prob=p)
        old_files[qname] = vote.sha(source / qname)
        old_seed = int(vote.json_sha([20261106, 'val', scene])[:8], 16)
        checks = dict(same_forward=True, query_gt_loaded=False, point_id_is_raw_row=True, amp=False,
                      scene_seed=old_seed, raw_points=n, min_point_visits=1, max_point_visits=2)
        old_commit = dict(status='committed', scene=scene, physical_room=scene[:9], split='val',
                          query_sha256=old_files[qname], points=n, source_seed=20261106, seed=old_seed,
                          model_state_sha256=vote.MODEL_SHA, labels_read=False, query_gt_loaded=False,
                          coord_bitwise_equal=True, extractor_checks=checks,
                          geometry_sha256_before={'coord': geometry['coord']['sha256']},
                          geometry_sha256_after={'coord': geometry['coord']['sha256']})
        cname = 'scenes/' + scene + '/commit.json'
        write(source / cname, old_commit)
        old_files[cname] = vote.sha(source / cname)
        old_rows.append(dict(scene=scene, points=n, query_sha256=old_files[qname], commit_sha256=old_files[cname],
                             timing=dict(fragments=2, total_s=1.), wall_seconds=1.))
        vname = 'views_' + scene + '.npz'
        np.savez(views / vname, scene=np.asarray(scene), point_id=ids, prob=other, views=np.asarray(vote.VIEWS))
        new_files[vname] = vote.sha(views / vname)
        new_seed = int(vote.json_sha([20261107, 'val', scene])[:8], 16)
        checks = dict(same_forward=True, query_gt_loaded=False, point_id_is_raw_row=True, amp=False,
                      scene_seed=new_seed, raw_points=n, min_point_visits=1, max_point_visits=2,
                      original_mapping='inverse')
        state = {'synthetic': 'unchanged'}
        details = {view: dict(angle_pi=angle, source_seed=20261107, scene_seed=new_seed,
                              extractor_checks=checks, extractor_timings=dict(fragments=2, total_s=1.),
                              wall_seconds=1., model_state_before=vote.MODEL_SHA, model_state_after=vote.MODEL_SHA,
                              rng_backend_before=state, rng_backend_after=state, coord_bitwise_equal=True,
                              peak_allocated_bytes=4, peak_reserved_bytes=8)
                   for view, angle in zip(vote.VIEWS, (0, .5))}
        digests = {key: value['sha256'] for key, value in geometry.items()}
        new_commit = dict(status='committed', scene=scene, physical_room=scene[:9], split='val',
                          sha256=new_files[vname], n_points=n, coord_sha256=digests['coord'],
                          coord_float32_sha256='b' * 64, geometry_sha256_before=digests,
                          geometry_sha256_after=digests, views=details, labels_read=False, query_gt_loaded=False, fit_count=0)
        cname = 'commits/' + scene + '.json'
        write(views / cname, new_commit)
        new_files[cname] = vote.sha(views / cname)
        new_rows.append(dict(scene=scene, path=vname, sha256=new_files[vname], n_points=n,
                             commit_path=cname, commit_sha256=new_files[cname]))
        bname = 'predictions_' + scene + '.npz'
        pred = np.tile(p.argmax(1).astype(np.uint8), (5, 1))
        np.savez(baseline / bname, scene=np.asarray(scene), point_id=ids, pred=pred, branches=np.asarray(vote.OLD_BRANCHES))
        base_files[bname] = vote.sha(baseline / bname)
        base_rows.append(dict(scene=scene, path=bname, sha256=base_files[bname], n_points=n))
    plan = root / 'plan.json'
    write(plan, dict(schema_version=1, partition='validation_development', split='val', source_seed=20261106,
                     num_classes=57, num_base=12, bank_manifest_sha256=vote.BANK_MANIFEST_SHA,
                     excluded_support_room_count=191, excluded_locked_rooms=[], scenes=scene_rows,
                     labels_read=False, selection_used_labels=False, selection_used_predictions=False))
    plan_sha = vote.sha(plan)
    protocol = root / 'protocol.txt'; protocol.write_text('synthetic protocol', encoding='utf-8')
    protocol_sha = vote.sha(protocol)
    old_ident = dict(plan_sha256=plan_sha, protocol_sha256=vote.OLD_PROTOCOL_SHA, extractor_sha256=vote.EXTRACTOR_SHA,
                     config_sha256=vote.CONFIG_SHA, checkpoint_sha256=vote.CHECKPOINT_SHA,
                     registration_sha256=vote.REGISTRATION_SHA, n7_helper_sha256=vote.HELPER_SHA,
                     source_sha256=vote.SOURCE_CODE_SHA, model_state_sha256=vote.MODEL_SHA,
                     source_seed=20261106, split='val')
    old_seal = dict(schema_version=1, status='sealed', cache_kind='source_val_development', scene_count=12,
                    scene_list=list(vote.SCENES), scenes=old_rows, files=old_files, input_identity=old_ident,
                    input_identity_sha256=vote.json_sha(old_ident), model_state_before=vote.MODEL_SHA,
                    model_state_after=vote.MODEL_SHA, labels_read=False, query_gt_loaded=False)
    write(source / 'cache_seal.json', old_seal); source_sha = vote.sha(source / 'cache_seal.json')
    identity = dict(scene_plan_sha256=plan_sha, protocol_sha256=protocol_sha, worker_sha256='c' * 64,
                    extractor_sha256=vote.EXTRACTOR_SHA, config_sha256=vote.CONFIG_SHA,
                    checkpoint_sha256=vote.CHECKPOINT_SHA, helper_sha256=vote.HELPER_SHA,
                    registration_sha256=vote.REGISTRATION_SHA, source_code_sha256=vote.SOURCE_CODE_SHA,
                    model_state_sha256=vote.MODEL_SHA, source_seed=20261107, scene_plan_source_seed=20261106,
                    views=list(vote.VIEWS), angles_pi=[0, .5], normalization='independent_per_view_original_point')
    state = {'synthetic': 'unchanged'}
    new_seal = dict(schema_version=1, status='sealed', cache_kind='standard_two_view_source', views=list(vote.VIEWS),
                    scene_count=12, scene_records=new_rows, files=new_files, input_identity=identity,
                    input_identity_sha256=vote.json_sha(identity), immutable_inputs_sha256={},
                    model_state_before=vote.MODEL_SHA, model_state_after=vote.MODEL_SHA,
                    rng_backend_before=state, rng_backend_after=state, labels_read=False, query_gt_loaded=False,
                    fit_count=0, formal_eligible=False)
    write(views / 'cache_seal.json', new_seal)
    base_seal = dict(schema_version=1, status='sealed', branches=list(vote.OLD_BRANCHES),
                     inputs=dict(scene_plan=plan_sha, cache=source_sha, dev_predictions=vote.OLD_DEV_SHA,
                                 reference_operators=vote.OLD_OPS_SHA), files=base_files, scene_predictions=base_rows,
                     query_labels_read=False, query_targets_read=False, evaluation_performed=False)
    write(baseline / 'prediction_seal.json', base_seal)
    return dict(source=source, views=views, baseline=baseline, plan=plan, protocol=protocol,
                plan_sha=plan_sha, protocol_sha=protocol_sha, source_sha=source_sha,
                view_sha=vote.sha(views / 'cache_seal.json'), baseline_sha=vote.sha(baseline / 'prediction_seal.json'))


def argv(d, out):
    values = dict(source_cache_dir=d['source'], source_cache_seal_sha256=d['source_sha'], view_cache_dir=d['views'],
                  view_cache_seal_sha256=d['view_sha'], baseline_prediction_dir=d['baseline'],
                  baseline_seal_sha256=d['baseline_sha'], scene_plan=d['plan'], scene_plan_sha256=d['plan_sha'],
                  protocol=d['protocol'], protocol_sha256=d['protocol_sha'], worker_sha256=vote.sha(vote.__file__), out_dir=out)
    return [part for key, value in values.items() for part in ('--' + key.replace('_', '-'), str(value))]


def constants(d):
    return mock.patch.multiple(vote, PLAN_SHA=d['plan_sha'], PROTOCOL_SHA=d['protocol_sha'],
                               SOURCE_CACHE_SHA=d['source_sha'], BASELINE_SHA=d['baseline_sha'])


class VoteTests(unittest.TestCase):
    def test_complete_synthetic_prediction_and_independent_recalculation(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); data = fixture(root); out = root / 'out'
            with constants(data):
                self.assertEqual(vote.main(argv(data, out)), 0)
            summary = json.loads((out / 'summary.json').read_text())
            self.assertTrue(summary['completed']); self.assertEqual(summary['scene_count'], 12)
            seal = json.loads((out / 'prediction_seal.json').read_text())
            self.assertNotIn('summary.json', seal['files'])
            vote.verify_files(out, seal['files'])
            self.assertEqual(tuple(seal['branches']), vote.BRANCHES)
            self.assertEqual(len(seal['scene_predictions']), 12)
            for row in seal['scene_predictions']:
                with np.load(out / row['path'], allow_pickle=False) as pred, \
                     np.load(out / ('sample_' + row['scene'] + '.npz'), allow_pickle=False) as sample:
                    self.assertEqual(set(pred.files), {'scene', 'point_id', 'pred', 'branches'})
                    self.assertEqual(pred['pred'].shape, (5, row['n_points']))
                    np.testing.assert_array_equal(sample['prob'][3], .5 * (sample['source0'].astype('float64') + sample['new0'].astype('float64')))
                    np.testing.assert_array_equal(sample['prob'][4], .5 * (sample['source0'].astype('float64') + sample['new90'].astype('float64')))
                    np.testing.assert_array_equal(sample['prob'].argmax(2), pred['pred'][:, :16])
            self.assertFalse(any('segment200' in str(p) for p in root.rglob('*')))

    def test_invalid_probability_axis_baseline_and_seal(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); data = fixture(root); plan = json.loads(data['plan'].read_text())
            with constants(data):
                seal, _ = vote.verify_view_cache(data['views'], data['view_sha'], plan)
                row = seal['scene_records'][0]; n = row['n_points']; scene = row['scene']
                view = vote.load_npz_fields(data['views'], row['path'], row['sha256'], ('scene', 'point_id', 'prob', 'views'))
                old = np.load(data['source'] / ('scenes/' + scene + '/query.npz'), allow_pickle=False)
                base = np.load(data['baseline'] / ('predictions_' + scene + '.npz'), allow_pickle=False)
                prior = {key: base[key] for key in base.files}
                for key in ('point_id', 'views'):
                    bad = dict(view); bad[key] = view[key][::-1].copy()
                    with self.assertRaisesRegex(ValueError, 'point axis'):
                        vote.make_predictions(scene, old['point_id'], old['prob'], bad, prior)
                bad = dict(view); bad['prob'] = view['prob'].copy(); bad['prob'][0, 0] *= .5
                with self.assertRaisesRegex(ValueError, 'normalized'):
                    vote.make_predictions(scene, old['point_id'], old['prob'], bad, prior)
                badprior = dict(prior); badprior['pred'] = prior['pred'].copy(); badprior['pred'][0, 0] = 56
                with self.assertRaisesRegex(ValueError, 'argmax'):
                    vote.make_predictions(scene, old['point_id'], old['prob'], view, badprior)
                old.close(); base.close()
                (data['views'] / row['path']).write_bytes(b'tampered')
                with self.assertRaisesRegex(ValueError, 'sealed file changed'):
                    vote.verify_view_cache(data['views'], data['view_sha'], plan)
                with self.assertRaisesRegex(ValueError, 'unsafe sealed path'):
                    vote.safe_path(data['views'], '../escape')


if __name__ == '__main__':
    unittest.main(verbosity=2)
