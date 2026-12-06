#!/usr/bin/env python3
"""Replay the sealed E7 bundle on three SC200 rooms through launch_pool.py.

Real mode takes --out from the launcher. --self-test is independent of the GPU,
remote geometry, and deployment files; it exercises the same streaming loop.
"""
import argparse
import ast
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import socket
import stat
import sys
from types import ModuleType, SimpleNamespace


USER = Path('/chencen005/users/duqifei')
RECOVERY = USER / 'work2_recovery_20261118_v1'
REPO = RECOVERY / 'repo'
DATA = Path('/chencen005/server_management/datasets/public/ScanNet200')
FROZEN = USER / 'hcis_fedfold_full_20261130_run01.k27jyP'
INPUTS = FROZEN / 'experiment_inputs.json'
SEAL = FROZEN / 'sc200_validation_gpu5/result/prediction_seal.json'
FOLD = FROZEN / 'fold_probe_pool.py'
FIO = REPO / 'dual_teacher_v4/work2_raw_four_settings_20261109/bundle_v1/joint_inference/feature_io.py'
E7 = USER / 'HCIS_fedfold3d_e7_cold_20261130.BNDtmq'
BUNDLE = E7 / 'bundle'
LOADER = E7 / 'code/fold_deployment_bundle.py'
BUNDLE_FILES = ('manifest.json', 'backbone.pt', 'folded_head.npz', 'config_inference.py', 'readout.npz',
                'sc200_regis_5_10.txt')
MANIFEST_SHA = 'f130fd7acae3d07dc2f9876fedd3dbde4293b0ee88c44dbfa4c92653227c046b'
INPUTS_SHA = '8363b43340e5323a2ec641dbf78ba3430e14583053b8264b98ee004bacf3ae43'
SEAL_SHA = 'cf15bde48891e278589cfbe1fe7af793e74fa514fc12770c97cbedc159a531f2'
FOLD_SHA = 'ac69203b49039f87462ce3a7ce8c9241a013308e1ac02a416deaaf362d51123e'
FIO_SHA = '1a110bc86badf0215f2a67a4874a8c0d4a4abeec1ef1051853653dd1091bd360'
LOADER_SHA = '0c675bd789c1bddfb484d02d676d970a1701394a57a1d00174193379aca44041'
CHECKPOINT_SHA = '9e1818014dfae8aad6389f355b0970c18c0869f59ebf5092e7e2d79022658f65'
STATE_SHA = 'a1dcbb5c3a6f5821f7c6f41f1ffea20eb72c2d4f74964f46e9fa1f6bb6064f7b'
RECIPE_SHA = 'b13a3f4b4580af8d296c9a282b87ae241f605939ff7ee5bcb4e0382a6ace2b06'
PIPELINE = {
    REPO / 'pointcept/datasets/defaults.py': '8fa1174d41d00960496f7087718557e73f77acb28719ce257a2b581fb51a76f3',
    REPO / 'pointcept/datasets/transform.py': '96102149811374dd7420c2d588d25aa5f4da9269605d627f1cb3f9bbbfb362f7',
    REPO / 'pointcept/datasets/utils.py': '5b28af152dd072088162583902ba7594611c6e4ca8fe277728787e76379cae6e',
}
GPUS = {'35': (5, 'GPU-a9259000-9518-f407-b46e-d1331b8d7018'),
        '57': (6, 'GPU-08c18383-d265-e4b2-8b59-0a3b4b7e836e')}
ROOMS = {'scene0552_01': 91978, 'scene0088_01': 145650, 'scene0549_01': 200947}
GEOM = {'coord': 'float32', 'color': 'uint8', 'normal': 'float32'}
SEED, CLASSES = 20261106, 57


def need(ok, message):
    if not ok:
        raise RuntimeError(message)


def is_under(path, root):
    return path == root or root in path.parents


def sha(data):
    return hashlib.sha256(data).hexdigest()


def regular(path):
    need(path.is_absolute() and path.resolve(strict=True) == path and stat.S_ISREG(path.stat().st_mode),
         f'expected a regular, non-symlinked file: {path}')
    return path


def pinned_bytes(path, expected):
    data = regular(path).read_bytes()
    need(sha(data) == expected, f'frozen input digest mismatch: {path.name}')
    return data


def load_module(path, digest, name):
    data = pinned_bytes(path, digest)
    module = ModuleType(name)
    module.__file__ = str(path)
    sys.modules[name] = module
    exec(compile(data, str(path), 'exec'), module.__dict__)
    return module


def guard_launch(args):
    entry = regular(Path(__file__).absolute())
    stage, out = args.stage or entry.parent, args.out
    need(stage == entry.parent == Path.cwd() and stage.parent == USER and stage.name.startswith('hcis_fedfold_full_')
         and out is not None and out.is_absolute() and out.name == 'result' and out.parent.parent == stage
         and out.resolve() == out and not out.exists() and not out.is_symlink()
         and out.parent.stat().st_uid == os.getuid(), 'expected a fresh launch_pool --out under its stage')
    reservation = os.environ.get('HCIS_GPU_RESERVATION_ID')
    need(reservation in GPUS, 'only launch_pool reservations 35 and 57 are in scope')
    idx, uuid = GPUS[reservation]
    worker_sha = sha(entry.read_bytes())
    launch = json.loads(regular(out.parent / 'launch_identity.json').read_bytes())
    booking = launch['book']
    need((booking['id'], booking['gpu'], booking['uuid']) == (int(reservation), idx, uuid)
         and launch['worker_sha256'] == worker_sha and os.environ.get('HCIS_GPU_INDEX') == str(idx)
         and os.environ.get('CUDA_VISIBLE_DEVICES') == uuid and os.environ.get('CUDA_DEVICE_ORDER') == 'PCI_BUS_ID'
         and os.environ.get('HCIS_OWNER_UID') == str(os.getuid()), 'launcher, owner or GPU identity mismatch')
    local_now = datetime.now(timezone(timedelta(hours=8))).replace(tzinfo=None)
    start, verified, end = (datetime.strptime(booking[key], '%Y-%m-%d %H:%M')
                            for key in ('starts_utc8', 'verified_utc8', 'ends_utc8'))
    need(start <= verified <= local_now < end and local_now - verified < timedelta(minutes=5),
         'launcher did not verify a currently active booking')
    original, netns = os.environ.get('HCIS_ORIGINAL_NETNS'), os.readlink('/proc/self/ns/net')
    interfaces = sorted(name for _, name in socket.if_nameindex())
    ipv4 = Path('/proc/net/route').read_text(encoding='ascii').splitlines()[1:]
    v6_table = Path('/proc/net/ipv6_route')
    ipv6 = [line for line in v6_table.read_text(encoding='ascii').splitlines() if line and line.split()[-1] != 'lo'] \
        if v6_table.is_file() else []
    need(original and original != netns and set(interfaces) <= {'lo', 'tunl0'} and not ipv4 and not ipv6,
         'disconnected network namespace required')
    return dict(gpu_index=idx, reservation_id=int(reservation), gpu_uuid=uuid, worker_sha256=worker_sha,
                network_isolated=True, netns=netns, original_netns=original, interfaces=interfaces,
                ipv4_route_entries=len(ipv4), non_loopback_ipv6_route_entries=len(ipv6))


class ReadFence:
    """Fence Python-side project inputs, independently of the dataset adapter."""

    def __init__(self, inputs, cache, report):
        self.inputs = set(inputs)
        self.cache, self.report = cache, report
        self.current = set()
        self.geometry_opens = Counter()
        self.repo_code = REPO / 'pointcept'
        self.runtimes = tuple(Path(prefix, 'lib').resolve() for prefix in (sys.prefix, sys.base_prefix))
        self.protected = tuple(Path(p) for p in ('/chencen005', '/datasets', '/home', '/root')) + (Path.home(),)

    @contextmanager
    def room(self, paths):
        need(not self.current, 'nested geometry scope')
        self.current = set(paths)
        try:
            yield
        finally:
            self.current.clear()

    def __call__(self, event, args):
        if event not in ('open', 'os.listdir', 'os.scandir') or not args or not isinstance(args[0], (str, bytes)):
            return
        lexical = Path(os.path.abspath(os.fsdecode(args[0])))
        path = lexical.resolve()
        reading = event == 'open'
        flags = (args[2] or 0) if reading else 0
        writing = bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
        if reading and path == lexical == Path(os.devnull):
            return
        if path == lexical and is_under(path, self.cache):
            return
        if writing:
            need(path == lexical == self.report, f'write outside the new job output: {lexical}')
            return
        if reading and path == lexical and path in self.current:
            self.geometry_opens[path] += 1
            return
        if reading and path == lexical and path in self.inputs:
            return
        if (any(is_under(lexical, root) and is_under(path, root) for root in self.runtimes)
                or is_under(lexical, self.repo_code) and is_under(path, self.repo_code)
                or not reading and path == lexical == REPO):
            return
        sensitive = {'.npy', '.npz', '.pt', '.pth', '.ckpt', '.pkl', '.bin', '.safetensors'}
        need(not any(is_under(lexical, p) or is_under(path, p) for p in self.protected)
             and path.suffix.lower() not in sensitive, f'unapproved read or enumeration: {lexical}')


def sealed_three():
    inp = json.loads(pinned_bytes(INPUTS, INPUTS_SHA))
    seal = json.loads(pinned_bytes(SEAL, SEAL_SHA))
    need((inp['seed'], inp['checkpoint_sha256'], inp['model_state_sha256'], inp['extractor_sha256'], inp['recipe_sha256'])
         == (SEED, CHECKPOINT_SHA, STATE_SHA, FIO_SHA, RECIPE_SHA), 'frozen geometry protocol mismatch')
    rows = seal['rows']
    need(seal['schema'] == 'hcis_fold_sc200_prediction_seal_v1' and seal['status'] == 'sealed'
         and seal['manifest_sha256'] == INPUTS_SHA and seal['seed'] == SEED and seal['arm'] == 'folded_stream'
         and seal['checkpoint_sha256'] == CHECKPOINT_SHA and seal['model_state_sha256'] == STATE_SHA
         and seal['query_labels_read'] is False and seal['evaluation_performed'] is False and seal['network_isolated'] is True
         and seal['point_order'] == 'original raw NPY rows; uint8 local vocabulary'
         and len(rows) == len({r['scene'] for r in rows}) == 312 and sum(r['points'] for r in rows) == 49540568,
         'expected the new complete SC200 folded prediction seal')
    old = {r['scene']: r for r in rows if r['scene'] in ROOMS}
    plan = {r['scene']: r for r in inp['scenes'] if r['scene'] in ROOMS}
    need(old.keys() == plan.keys() == ROOMS.keys(), 'missing required room')
    for scene, points in ROOMS.items():
        row, planned = old[scene], plan[scene]
        ref = inp['references'][scene]
        need(row['points'] == planned['points'] == ref['points'] == points
             and row['archived_sgca_label_equal'] is True and row['native_fallback_for_degenerate_scores'] is False
             and row['sha256'] == row['labels_sha256'] == ref['labels']['fp64'], f'not a sealed exact match: {scene}')
        geom = planned['geometry']
        need(set(geom) == set(GEOM), f'{scene}: only coord/color/normal are permitted')
        for name, meta in geom.items():
            need(meta['path'] == f'/datasets/public/ScanNet200/val/{scene}/{name}.npy'
                 and meta['shape'] == [points, 3] and meta['dtype'] == GEOM[name], 'unexpected geometry metadata')
    return plan, old


def stamp(st):
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def checked_geometry(paths):
    result = {}
    for path, meta in paths.items():
        digest = hashlib.sha256()
        with regular(path).open('rb') as f:
            initial = stamp(os.fstat(f.fileno()))
            for block in iter(lambda: f.read(1024 * 1024), b''):
                digest.update(block)
        need(initial[2] == meta['bytes'] and digest.hexdigest() == meta['sha256'], f'geometry mismatch: {path}')
        result[path] = initial
    return result


class RecipeFields(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None


def recipe_fields(value):
    if isinstance(value, dict):
        return RecipeFields((key, recipe_fields(child)) for key, child in value.items())
    if isinstance(value, list):
        return [recipe_fields(child) for child in value]
    return value


class InferenceRecipe(dict):
    def __init__(self, test, empty_cache):
        super().__init__(empty_cache=empty_cache)
        self.data = SimpleNamespace(test=recipe_fields(test))


def load_recipe(path):
    # Materialize only the fields consumed by the pinned fragment adapter and loop.
    text = pinned_bytes(path, RECIPE_SHA).decode('utf-8')
    values = {}
    for node in ast.parse(text).body:
        need(isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name),
             'expected only frozen recipe assignments')
        values[node.targets[0].id] = ast.literal_eval(node.value)
    test = values['data']['test']
    need(values['k_shot'] == 5 and values['regis_train_list'] == ['regis1'] and Path(test['data_root']) == DATA,
         'bundle inference recipe is not the frozen SC200 trial')
    return InferenceRecipe(test, values['empty_cache'])


def geometry_extractor(fio, torch, cfg, backbone, device, data_root=DATA):
    # Only inherit the geometry and seeded-fragment helpers, never the native initializer.
    class ThreeRooms(fio.FrozenExtractor):
        def __init__(self):
            fio._validate_test_recipe(cfg.data.test)
            self.cfg, self.data_root, self.device, self.seed = cfg, data_root, device, SEED
            self._torch, self._datasets = torch, {}
            self.model = SimpleNamespace(backbone=backbone)

        def list_scenes(self, split):
            need(split == 'val', 'only validation geometry is approved')
            return list(ROOMS)

        def _scene_path(self, scene_id, split):
            need(split == 'val' and scene_id in ROOMS, 'room is outside the three-scene scope')
            return self.data_root / 'val' / scene_id

        def _read_labels(self, *args, **kwargs):
            raise RuntimeError('label readers are disabled')

        def _ensure_model(self):
            raise RuntimeError('old model initialization is disabled')

    return ThreeRooms()


def compare_prediction(np, scene, n, expected, row, pred):
    need(row['scene'] == scene and row['points'] == n and row['selected_fragment_payload_d2h_bytes'] == n
         and pred.shape == (n,) and pred.dtype == np.uint8 and pred.flags.c_contiguous
         and int(pred.max()) < CLASSES, f'{scene}: unexpected raw point or vocabulary axis')
    digest = sha(pred)
    need(digest == row['labels_sha256'], f'{scene}: streaming digest disagrees with returned bytes')
    return dict(row, prediction_bytes=n, full_seal_prediction_sha256=expected, sha256=digest,
                exact_full_seal_match=digest == expected, native_fallback_used=False)


def replay(args):
    launcher = guard_launch(args)
    need(args.bundle == BUNDLE and args.bundle.resolve(strict=True) == BUNDLE and args.manifest_sha256 == MANIFEST_SHA,
         'only the sealed E7 cold-start bundle is approved')
    cache = args.out.parent / 'cache'
    need(cache.is_dir() and cache.resolve(strict=True) == cache and os.environ.get('TMPDIR') == str(cache / 'tmp'),
         'expected launch_pool job-local cache')
    report = args.out / 'bundle_replay.json'
    audit = ReadFence([Path(__file__).absolute(), INPUTS, SEAL, FIO, FOLD, LOADER, *PIPELINE,
                       *(BUNDLE / name for name in BUNDLE_FILES)], cache, report)
    sys.addaudithook(audit)
    plan, expected = sealed_three()
    for path, digest in PIPELINE.items():
        pinned_bytes(path, digest)
    fio = load_module(FIO, FIO_SHA, '_e7_geometry')
    fold = load_module(FOLD, FOLD_SHA, '_e7_stream')
    deployment = load_module(LOADER, LOADER_SHA, '_e7_deployment')
    np, torch = fold.np, fold.torch
    torch.set_num_threads(4)
    pack = deployment.load_bundle(args.bundle, args.manifest_sha256)
    need(tuple(pack.class_names) == fio.CLASS_NAMES, 'bundle vocabulary differs from the official point axis')
    cfg = load_recipe(pack.config_path)
    need(torch.cuda.device_count() == 1, 'launch_pool must expose exactly the reserved device')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = 'cuda:0'
    ex = geometry_extractor(fio, torch, cfg, pack.backbone.to(device), device)
    head = pack.head.to(device)
    out_rows, required = [], set()
    for scene, n in ROOMS.items():
        paths = {DATA / 'val' / scene / (name + '.npy'): meta for name, meta in plan[scene]['geometry'].items()}
        with audit.room(paths):
            before = checked_geometry(paths)
            row, pred = fold.run_scene(fio, ex, head, head.readout, pack.temperature, pack.alpha, scene, 'folded_stream')
            need(all(stamp(regular(p).stat()) == s and audit.geometry_opens[p] >= 2 for p, s in before.items()),
                 f'{scene}: geometry changed or was not consumed')
            out_rows.append(compare_prediction(np, scene, n, expected[scene]['sha256'], row, pred))
            del pred
        required.update(paths)
    need(set(audit.geometry_opens) == required and len(required) == 9, 'unexpected set of geometry reads')
    matched = all(row['exact_full_seal_match'] for row in out_rows)
    doc = dict(launcher, schema='hcis_e7_direct_bundle_replay_v1', status='matched' if matched else 'mismatch',
               bundle_manifest_sha256=MANIFEST_SHA, full_prediction_seal_sha256=SEAL_SHA, inputs_sha256=INPUTS_SHA,
               checkpoint_sha256_from_identity_not_loaded=CHECKPOINT_SHA, frozen_model_state_sha256=STATE_SHA,
               source='serialized_backbone_and_fp64_folded_head', seed=SEED, geometry_files_read=len(required),
               query_labels_read=False, historical_prediction_bytes_read=False, predictions_or_features_written=False,
               native_fallback_used=False, exact_rooms=sum(r['exact_full_seal_match'] for r in out_rows),
               point_order='original raw NPY rows; uint8 local vocabulary', rows=out_rows)
    args.out.mkdir(mode=0o700, exist_ok=False)
    with report.open('x', encoding='utf-8', newline='\n') as dest:
        json.dump(doc, dest, allow_nan=False, indent=2)
        dest.write('\n')
    print(json.dumps(dict(report=str(report), status=doc['status'], exact_rooms=doc['exact_rooms'])), flush=True)
    return 0 if matched else 2


def self_test(feature_io):
    from unittest.mock import patch

    here = Path(__file__).resolve().parent
    fold_path, loader_path = here / FOLD.name, here / LOADER.name
    fold = load_module(fold_path if fold_path.is_file() else FOLD, FOLD_SHA, '_synthetic_e7_stream')
    d = load_module(loader_path if loader_path.is_file() else LOADER, LOADER_SHA, '_synthetic_e7_deployment')
    fio = load_module((feature_io or FIO).resolve(), FIO_SHA, '_synthetic_e7_geometry')
    np, torch = fold.np, fold.torch
    need(not torch.cuda.is_initialized(), 'synthetic test must start on CPU')
    torch.set_num_threads(2)

    class CpuTorch:
        cuda = SimpleNamespace(**{name: lambda: 0 for name in ('synchronize', 'reset_peak_memory_stats',
                                                                'max_memory_allocated', 'max_memory_reserved')})

        def __getattr__(self, name):
            return getattr(torch, name)

    class Point(dict):
        pass

    scene = next(iter(ROOMS))
    root = (here / '_synthetic_implicit_data').resolve()
    requested = []
    allowed = root / 'val' / scene / 'coord.npy'
    fence = ReadFence([], root / 'cache', root / 'result.json')
    fence.protected += (root,)
    with fence.room([allowed]):
        fence('open', (str(allowed), 'r', os.O_RDONLY))
        for event, path in (('open', allowed.with_name('segment200.npy')),
                            ('open', root / 'val' / 'unregistered' / 'coord.npy'),
                            ('open', root / 'old_checkpoint.pth'),
                            ('open', root / 'archived_prediction.bin'), ('os.listdir', root / 'val')):
            try:
                fence(event, (str(path), 'r', os.O_RDONLY))
            except RuntimeError as err:
                need(str(err).startswith('unapproved read or enumeration:'), str(err))
            else:
                raise RuntimeError(f'synthetic fence accepted {path}')
    need(fence.geometry_opens == {allowed: 1}, 'synthetic geometry counters disagree')

    class SyntheticNumpy:
        def __getattr__(self, name):
            return getattr(np, name)

        def load(self, path, *, allow_pickle):
            p = Path(path)
            need(not allow_pickle and p.parent == root / 'val' / scene and p.stem in GEOM, 'wrong synthetic geometry read')
            requested.append(p.stem)
            return np.zeros((3, 3), dtype=GEOM[p.stem])

    def fragment(indices, values):
        f = torch.zeros(len(indices), 256)
        f[:, :2] = torch.tensor(values)
        return dict(index=torch.tensor(indices), feat=f, coord=torch.zeros(len(indices), 3),
                    grid_coord=torch.zeros(len(indices), 3, dtype=torch.int32), offset=torch.tensor([len(indices)]))

    chunks = [fragment([2, 0], [[-2, 1], [3, 1]]), fragment([1, 2], [[-2, 3], [1, -1]])]

    class SyntheticDataset:
        def __init__(self, **cfg):
            need(cfg['split'] == 'val' and not cfg['cache'], 'unexpected synthetic dataset configuration')
            self.data_list = self.get_data_list()

        def prepare_test_data(self, idx):
            data = self.get_data(idx)
            return dict(segment=data['segment'], inverse=np.arange(3), fragment_list=chunks)

    modules = {name: ModuleType(name) for name in ('pointcept', 'pointcept.datasets', 'pointcept.datasets.defaults',
                                                   'pointcept.datasets.utils', 'pointcept.models',
                                                   'pointcept.models.default', 'resource')}
    modules['pointcept.datasets.defaults'].DefaultDataset = SyntheticDataset
    modules['pointcept.datasets.utils'].collate_fn = lambda xs: xs[0]
    modules['pointcept.models.default'].Point = Point
    modules['resource'].RUSAGE_SELF = 0
    modules['resource'].getrusage = lambda _: SimpleNamespace(ru_maxrss=0)
    # The synthetic test does not need any of the shipped assets.
    test = dict(type='ScanNet200Dataset_TEST', test_mode=True,
                transform=[dict(type='CenterShift', apply_z=True), dict(type='NormalizeColor')],
                test_cfg=dict(voxelize=dict(type='GridSample', grid_size=0.02, hash_type='fnv', mode='test',
                                            keys=('coord', 'color', 'normal'), return_grid_coord=True),
                              crop=dict(type='SphereCrop', point_max=102400, mode='all'),
                              post_transform=[dict(type='CenterShift', apply_z=False), dict(type='ToTensor'),
                                              dict(type='Collect', keys=('coord', 'grid_coord', 'index', 'color'),
                                                   feat_keys=('color', 'normal'))],
                              aug_transform=[[dict(type='RandomRotateTargetAngle', angle=[0], axis='z',
                                                  center=[0, 0, 0], p=1)]]))

    projection = torch.zeros(256, CLASSES, dtype=torch.float64)
    projection[0, 0] = projection[1, 1] = 1
    pos, neg = (torch.zeros(CLASSES, dtype=torch.float64) for _ in range(2))
    pos[:2] = torch.tensor([5., 3.])
    neg[:2] = torch.tensor([-2., -3.])
    head = d.PackedFoldedHead(dict(project=projection, pos=pos, neg=neg), projection.clone()).eval()
    fold.torch, fio.np = CpuTorch(), SyntheticNumpy()
    with patch.dict(sys.modules, modules):
        ex = geometry_extractor(fio, torch, InferenceRecipe(test, False), lambda point: point['feat'], 'cpu', root)
        row, pred = fold.run_scene(fio, ex, head, head.readout, .75, .4, scene, 'folded_stream')
        need(requested == list(GEOM) and row['visits'] == 4 and row['fragments'] == 2
             and pred.tolist() == [0, 1, 0], 'CPU streaming or original-point ordering mismatch')
        expected = sha(bytes([0, 1, 0]))
        need(compare_prediction(np, scene, 3, expected, row, pred)['exact_full_seal_match']
             and not compare_prediction(np, scene, 3, '0' * 64, row, pred)['exact_full_seal_match'], 'SHA comparison failed')
        ex.model.backbone = lambda point: torch.zeros_like(point['feat'])
        try:
            fold.run_scene(fio, ex, head, head.readout, .75, .4, scene, 'folded_stream')
        except RuntimeError as err:
            need(str(err) == 'stream needs the reference fallback for degenerate readout rows', str(err))
        else:
            raise RuntimeError('degenerate readout unexpectedly passed')
    need(not torch.cuda.is_initialized(), 'synthetic test initialized a GPU')
    print(json.dumps(dict(status='synthetic_cpu_pass', fragments=2, visits=4, raw_points=3, sha256=expected,
                          degenerate_readout_rejected=True, gpu_run=False, real_query_data_read=False)), flush=True)


def main():
    need(sys.flags.isolated and sys.flags.dont_write_bytecode, 'run with python -I -B')
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, help='fresh result directory injected by launch_pool.py')
    ap.add_argument('--stage', type=Path, help='launcher stage; defaults to the directory of this entry')
    ap.add_argument('--bundle', type=Path, default=BUNDLE)
    ap.add_argument('--manifest-sha256', default=MANIFEST_SHA)
    ap.add_argument('--self-test', action='store_true')
    ap.add_argument('--synthetic-feature-io', type=Path, help='local copy of the pinned feature_io.py for CPU tests')
    args = ap.parse_args()
    if args.self_test:
        need(args.out is None and args.stage is None, 'synthetic mode never writes launcher outputs')
        self_test(args.synthetic_feature_io)
        return 0
    need(args.synthetic_feature_io is None, 'synthetic dependencies are not allowed in replay')
    return replay(args)


if __name__ == '__main__':
    sys.exit(main())
