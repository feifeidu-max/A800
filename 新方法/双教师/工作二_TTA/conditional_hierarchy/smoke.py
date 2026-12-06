#!/usr/bin/env python3
"""N12-A fixed engineering smoke; legal context labels only, never query GT."""
import argparse
import contextlib
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import pickle
import random
import re
import sys
import threading
import time
import zipfile
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'): os.environ[_key] = '4'
sys.dont_write_bytecode = True
import numpy as np

SOURCE_SHA = '3352d37b3b9436b136cd286165c5e884c96f869c3b87a855b5399364eefd3920'
BANK_SHA = '0dc5c1a1a507b46d3740af1100f45faa5e56b5aea93568070b811756e3ee189a'
MANIFEST_SHA = 'ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42'
WEIGHTS_SHA = 'f5bae1d31181a1bb4ab8e97d2a5e62a504e856f23b4ea62c7fcc2f8eec4995b6'
POINTS, SCANS, ROOMS, CLASSES, BUDGET = 7135, 237, 191, 57, 300
MANAGERS = ('COL_CONFIG', 'ROW_CONFIG', 'ICL_CONFIG')
MEMORY = dict(min_batch_size=50000, offload=False, device='cuda:0', use_amp=True, verbose=True)
API = dict(n_estimators=1, norm_methods=['none'], feat_shuffle_method='random', class_shift=False,
           batch_size=1, use_hierarchical=True, use_amp=True, softmax_temperature=.9, average_logits=True,
           allow_auto_download=False, checkpoint_version='tabicl-classifier-v1-0208.ckpt', device='cuda:0', random_state=42, n_jobs=4)
FLAGS = dict(held_labels_read=False, held_scored=False, method_success=False, formal_eligible=False, automatic_next_stage=False)
DEPENDENCIES = ('tabicl', 'torch', 'numpy', 'scikit-learn', 'huggingface-hub', 'packaging', 'einops', 'psutil', 'tqdm', 'scipy', 'threadpoolctl')


def need(ok, message):
    if not bool(ok): raise ValueError(message)
def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''): h.update(block)
    return h.hexdigest()
def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def write(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', encoding='utf-8') as stream: json.dump(value, stream, indent=2, allow_nan=False)
    os.replace(tmp, path)


def labels_at(bank, mask):
    """Independent stream reader: skipped ZIP bytes may decompress, never become labels."""
    selected = np.flatnonzero(mask)
    with zipfile.ZipFile(bank) as archive, archive.open('label.npy') as stream:
        version = np.lib.format.read_magic(stream); need(version in ((1, 0), (2, 0)), 'label header version')
        header = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        shape, order, dtype = header(stream); need(shape == mask.shape and not order and dtype.kind in 'iu', 'label schema')
        start = stream.tell(); result = np.empty(len(selected), np.int64)
        cuts = np.r_[0, np.flatnonzero(np.diff(selected) != 1) + 1, len(selected)]
        for a, b in zip(cuts[:-1], cuts[1:]):
            if a == b: continue
            stream.seek(start + int(selected[a]) * dtype.itemsize); raw = stream.read(int(b-a) * dtype.itemsize)
            need(len(raw) == (b-a)*dtype.itemsize, 'truncated labels'); result[a:b] = np.frombuffer(raw, dtype=dtype)
    need(np.all((result >= 0) & (result < CLASSES)), 'unauthorized train label'); return result


def load_inputs(paths, check):
    expected = dict(source_support=SOURCE_SHA, bank=BANK_SHA, bank_manifest=MANIFEST_SHA, model_path=WEIGHTS_SHA)
    for key, digest in expected.items(): check(); need(sha(paths[key]) == digest, 'input SHA mismatch: ' + key)
    with np.load(paths['source_support'], allow_pickle=False) as z:
        need(len(z.files) == 6 and set(z.files) == {'row_index','scene','point_id','coord','feat','prob'}, 'source schema'); data = {k:z[k] for k in z.files}
    with np.load(paths['bank'], allow_pickle=False) as z: identity = {k:z[k] for k in ('scene','point_id','coord')}
    need(np.array_equal(data['row_index'], np.arange(POINTS)) and data['row_index'].dtype == np.int64, 'bank row mapping')
    for key in identity: need(data[key].dtype == identity[key].dtype and data[key].shape == identity[key].shape and data[key].tobytes() == identity[key].tobytes(), 'identity mismatch: ' + key)
    scenes, ids, coord = (data[k] for k in ('scene','point_id','coord'))
    need(scenes.shape == ids.shape == (POINTS,) and scenes.dtype.kind == 'U' and ids.dtype == np.int64 and np.all(ids >= 0), 'point identity schema')
    need(coord.shape == (POINTS,3) and coord.dtype == np.float32 and np.isfinite(coord).all(), 'coordinate schema')
    rooms = np.asarray([s[:9] for s in scenes]); need(len(np.unique(scenes)) == SCANS and len(np.unique(rooms)) == ROOMS and len(set(zip(scenes,ids))) == POINTS and all(re.fullmatch(r'scene\d{4}_\d{2}',s) for s in scenes), '7135/237/191 identity')
    for key, dim in (('feat',256),('prob',57)): need(data[key].shape == (POINTS,dim) and data[key].dtype == np.float32 and np.isfinite(data[key]).all(), key + ' schema/finite')
    p = data['prob']; need(np.all((p >= 0)&(p <= 1)) and np.max(np.abs(p.sum(1,dtype=np.float64)-1)) <= 1e-5, 'source probability simplex')
    manifest = read(paths['bank_manifest']); need(manifest['status'] == 'completed' and manifest['control_memory_sha256'] == BANK_SHA, 'bank manifest binding')
    return data, rooms, manifest, expected


def split_labels(data, rooms, bank, manifest, out, inputs, check=lambda:None):
    unique, counts = np.unique(rooms, return_counts=True); held = min(zip(unique,counts), key=lambda x:(-x[1],x[0]))[0]
    query = rooms == held; train = ~query; train_rows, query_rows = np.flatnonzero(train), np.flatnonzero(query)
    np.savez(out/'split.npz', train_rows=train_rows, query_rows=query_rows)
    plan = dict(query_room=str(held), train_points=int(train.sum()), query_points=int(query.sum()), rule='most support points; ties ascending physical room')
    write(out/'split_seal.json',dict(status='sealed',plan=plan,files={'split.npz':sha(out/'split.npz')},inputs=inputs,labels_read=False))
    check(); labels = labels_at(bank,train)
    for scene in np.unique(data['scene'][train]): need(set(labels[data['scene'][train] == scene]).issubset(set(manifest['allowed_labels_by_scene'][str(scene)])), 'train label authorization')
    need(np.array_equal(np.unique(labels),np.arange(CLASSES)), 'all 57 context classes required')
    return train_rows, query_rows, labels, plan


def configuration(clf):
    need(np.array_equal(clf.classes_,np.arange(CLASSES)), 'classes_ must be 0..56')
    actual = {name:{key:getattr(getattr(clf.inference_config_,name),key) for key in MEMORY} for name in MANAGERS}
    need(all(v == MEMORY and type(v['min_batch_size']) is int and all(v[k] is MEMORY[k] for k in ('offload','use_amp','verbose')) for v in actual.values()), 'inference manager configuration changed')
    for key,value in API.items(): need(getattr(clf,key) == value, 'classifier parameter changed: ' + key)
    return actual


class Runtime:
    def __init__(self):
        import torch
        from tabicl import TabICLClassifier
        from threadpoolctl import threadpool_info, threadpool_limits
        self.t, self.factory, self.pool_info, self.pool_limits = torch, TabICLClassifier, threadpool_info, threadpool_limits
        self.versions = {name:metadata.version(name) for name in DEPENDENCIES}
        need(sys.version_info[:2] == (3,10) and self.versions['tabicl'] == '0.1.3' and torch.__version__.split('+')[0] == '2.2.2' and torch.version.cuda == '11.8', 'frozen runtime version')
        need(os.environ.get('CUDA_VISIBLE_DEVICES') == '7' and torch.cuda.is_available() and torch.cuda.device_count() == 1, 'one visible physical GPU7 required')
    def snapshot(self):
        t = self.t
        backend = dict(benchmark=t.backends.cudnn.benchmark, deterministic=t.backends.cudnn.deterministic, cudnn_tf32=t.backends.cudnn.allow_tf32, matmul_tf32=t.backends.cuda.matmul.allow_tf32,
                       algorithms=t.are_deterministic_algorithms_enabled(), warn_only=t.is_deterministic_algorithms_warn_only_enabled(), precision=t.get_float32_matmul_precision(), threads=t.get_num_threads(), dtype=t.get_default_dtype())
        return (random.getstate(),np.random.get_state(),t.get_rng_state(),t.cuda.get_rng_state(0),backend)
    def receipt(self, state):
        payloads = (pickle.dumps(state[0],protocol=4),pickle.dumps(state[1],protocol=4),state[2].cpu().numpy().tobytes(),state[3].cpu().numpy().tobytes(),pickle.dumps(state[4],protocol=4))
        return dict(zip(('python_sha256','numpy_sha256','torch_cpu_sha256','cuda0_sha256','backend_sha256'),(hashlib.sha256(v).hexdigest() for v in payloads)))
    @contextlib.contextmanager
    def scope(self, out):
        t = self.t; before = self.snapshot(); t.cuda.reset_peak_memory_stats(0)
        try:
            random.seed(42); np.random.seed(42); t.manual_seed(42); t.cuda.manual_seed(42); t.set_num_threads(4)
            with self.pool_limits(limits=4):
                pools = self.pool_info(); need(bool(pools) and all(p['num_threads'] == 4 for p in pools), 'CPU4 pools required')
                write(out/'runtime.json',dict(python=sys.version,executable=sys.executable,versions=self.versions,cuda=t.version.cuda,gpu=t.cuda.get_device_name(0),physical_gpu=7,threadpools=pools))
                yield self
        finally:
            random.setstate(before[0]); np.random.set_state(before[1]); t.set_rng_state(before[2]); t.cuda.set_rng_state(before[3],0); b = before[4]
            t.backends.cudnn.benchmark=b['benchmark']; t.backends.cudnn.deterministic=b['deterministic']; t.backends.cudnn.allow_tf32=b['cudnn_tf32']; t.backends.cuda.matmul.allow_tf32=b['matmul_tf32']
            t.use_deterministic_algorithms(b['algorithms'],warn_only=b['warn_only']); t.set_float32_matmul_precision(b['precision']); t.set_num_threads(b['threads']); t.set_default_dtype(b['dtype'])
            after = self.snapshot(); a,z = self.receipt(before),self.receipt(after); write(out/'rng_state.json',dict(before=a,after=z,restored=a == z)); need(a == z, 'RNG/backend restore failed')
    def create(self, path): return self.factory(**API,model_path=str(path),inference_config={k:dict(MEMORY) for k in MANAGERS})
    def call(self, function, *args):
        with self.t.inference_mode(): value = function(*args)
        self.t.cuda.synchronize(0); return value
    def place_model(self, clf):
        need(isinstance(clf.model_,self.t.nn.Module) and str(clf.device_) == 'cuda:0', 'model/device interface')
        clf.model_.to(clf.device_); self.t.cuda.synchronize(0)
    def model_hash(self, clf):
        t = self.t; model = clf.model_; need(isinstance(model,t.nn.Module) and all(not m.training for m in model.modules()) and str(clf.device_) == 'cuda:0', 'model eval/device')
        h = hashlib.sha256(); tensors = dict(model.state_dict()); tensors.update({'buffer:'+k:v for k,v in model.named_buffers()}); need(bool(tensors), 'empty model state')
        for key,value in sorted(tensors.items()):
            need(value.device.type == 'cuda' and value.device.index == 0, 'model tensor outside cuda0'); h.update((key+str(value.dtype)+str(tuple(value.shape))).encode()); h.update(value.detach().contiguous().reshape(-1).view(t.uint8).cpu().numpy().tobytes())
        return h.hexdigest()
    def memory(self): return dict(peak_allocated_bytes=self.t.cuda.max_memory_allocated(0),peak_reserved_bytes=self.t.cuda.max_memory_reserved(0))


def probability(value, count):
    p = np.asarray(value); need(p.shape == (count,CLASSES) and p.dtype.kind == 'f' and np.isfinite(p).all() and np.all((p >= 0)&(p <= 1)) and np.max(np.abs(p.sum(1,dtype=np.float64)-1)) <= 1e-5, 'prediction schema/simplex'); return p


def inference(runtime, data, train, query, labels, model_path, out, check):
    x, q = data['feat'][train].copy(), data['feat'][query].copy(); y = labels.copy(); initial = (x.copy(),q.copy(),y.copy())
    need(len(x)+len(q) < 50000 and x.shape[1] < 50000, 'direct whole-batch memory contract')
    cost = dict(calls=[],fit_seconds=None,full_query_seconds=None,parity_extra_seconds=0.,cost_definition='Each official predict includes context computation; parity calls are extra engineering cost, not deployment cost.')
    clf = runtime.create(model_path); state = None; hashes = []
    def timed(function, args, name):
        check(); started = time.perf_counter(); item = dict(name=name,rows=len(args[0]),status='failed'); cost['calls'].append(item)
        try: value = runtime.call(function,*args); item['status']='completed'; return value
        finally:
            item['seconds']=time.perf_counter()-started
            if name == 'fit': cost['fit_seconds']=item['seconds']
            elif name == 'full_query': cost['full_query_seconds']=item['seconds']
            else: cost['parity_extra_seconds'] += item['seconds']
    def predict(values, name):
        p = probability(timed(clf.predict_proba,(values,),name),len(values)).copy()
        need(configuration(clf) == actual and runtime.model_hash(clf) == state, 'model/config mutated during prediction'); hashes.append(state); check(); return p
    try:
        timed(clf.fit,(x,y),'fit'); actual = configuration(clf)
        started = time.perf_counter(); runtime.place_model(clf); cost['model_move_seconds']=time.perf_counter()-started
        state = runtime.model_hash(clf); hashes.append(state)
        write(out/'configuration.json',dict(api=dict(API,model_path=str(model_path)),inference_config=actual,classes=list(range(CLASSES)),leaf_class_sizes=[10,10,10,9,9,9],implicit_retry_allowed=False))
        full = predict(q,'full_query')
        np.savez(out/'predictions.npz',**{k:data[k][query] for k in ('row_index','scene','point_id','coord')},prob=full,source_prob=data['prob'][query],classes=np.asarray(clf.classes_))
        n = min(16,len(q)); small = q[:n]; sizes = [min(a,n-s) for s,a in ((0,1),(1,7),(8,8)) if s < n]; chunks, offset = [],0
        for size in sizes: chunks.append(predict(small[offset:offset+size], 'chunk_'+str(size))); offset += size
        chunk = np.concatenate(chunks); reverse = predict(small[::-1].copy(),'reverse')[::-1].copy(); reference = full[:n]
        parity = {name:dict(maxabs=float(np.max(np.abs(p-reference))),argmax_differences=int(np.count_nonzero(p.argmax(1) != reference.argmax(1))),passed=bool(np.allclose(p,reference,atol=1e-5,rtol=1e-5))) for name,p in (('chunks',chunk),('reverse',reverse))}
        np.savez(out/'parity.npz',row_index=data['row_index'][query[:n]],chunk_sizes=np.asarray(sizes,np.int64),chunk_prob=chunk,reverse_prob=reverse)
        write(out/'parity.json',dict(checks=parity,atol=1e-5,rtol=1e-5,held_scored=False))
        need(all(p['passed'] and p['argmax_differences'] == 0 for p in parity.values()), 'chunk/reverse parity failed')
        need(all(np.array_equal(a,b) for a,b in zip(initial,(x,q,y))), 'classifier mutated caller inputs')
    finally:
        cost.update(runtime.memory()); write(out/'cost.json',cost)
        if state is not None:
            after = runtime.model_hash(clf); write(out/'model_state.json',dict(before=state,after=after,prediction_state_sha256=hashes,unchanged=after == state,eval=True,compute_device='cuda:0')); need(after == state, 'final model mutation')
    return cost


class Terminal:
    def __init__(self,out): self.out,self.started,self.lock,self.finished = out,time.monotonic(),threading.RLock(),False
    def check(self):
        if time.monotonic()-self.started >= BUDGET: raise TimeoutError('fixed inner300 budget exceeded')
    def record(self,result):
        errors = []
        for name in ('summary.json','run.json','progress.json'):
            try: write(self.out/name,dict(FLAGS,**result))
            except Exception as error: errors.append(str(error)); print(str(error),file=sys.stderr)
        return errors
    def fail(self,error):
        with self.lock:
            self.record(dict(status='timeout' if isinstance(error,TimeoutError) else 'failed',completed=False,decision='stop',error=type(error).__name__+': '+str(error))); self.finished=True
    def expire(self):
        with self.lock:
            if not self.finished:
                try: self.fail(TimeoutError('fixed inner300 budget exceeded'))
                finally: os._exit(124)
    def complete(self,result):
        with self.lock:
            self.check(); errors = self.record(dict(result,status='completed',completed=True,engineering_passed=True,decision='engineering_only',elapsed_seconds=time.monotonic()-self.started))
            if errors: raise OSError('; '.join(errors))
            self.check(); self.finished=True


def execute(args, terminal, runtime_factory=Runtime):
    out = terminal.out; paths = {k:Path(getattr(args,k)).resolve() for k in ('source_support','bank','bank_manifest','model_path')}
    data,rooms,manifest,inputs = load_inputs(paths,terminal.check)
    train,query,labels,plan = split_labels(data,rooms,paths['bank'],manifest,out,inputs,terminal.check); terminal.check()
    runtime = runtime_factory()
    with runtime.scope(out): cost = inference(runtime,data,train,query,labels,paths['model_path'],out,terminal.check)
    for key,digest in inputs.items(): terminal.check(); need(sha(paths[key]) == digest, 'input changed during smoke: '+key)
    write(out/'input_identity.json',dict(input_sha256=inputs,all_inputs_unchanged=True,row_mapping='arange7135; bank identity bitwise equal',labels_used='context only',query_labels_interpreted=False))
    write(out/'cost.json',dict(cost,elapsed_before_seal_seconds=time.monotonic()-terminal.started,inner_budget_seconds=BUDGET,outer_budget_seconds=330))
    names = ('split.npz','split_seal.json','predictions.npz','parity.npz','parity.json','configuration.json','model_state.json','runtime.json','rng_state.json','input_identity.json','cost.json')
    files = {name:sha(out/name) for name in names}; source = {name:sha(Path(__file__).with_name(name)) for name in ('smoke.py','test_smoke.py')}
    write(out/'output_seal.json',dict(FLAGS,status='sealed',files=files,input_sha256=inputs,source_sha256=source))
    return dict(plan=plan,cost=cost,output_seal_sha256=sha(out/'output_seal.json'))


def main(argv=None, runtime_factory=Runtime):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('source-support','bank','bank-manifest','model-path','out-dir'): parser.add_argument('--'+key,required=True)
    args = parser.parse_args(argv); out = Path(args.out_dir).resolve(); roots = [Path(getattr(args,k)).resolve().parent for k in ('source_support','bank','bank_manifest','model_path')]
    need(not out.exists() and all(out != p and out not in p.parents and p not in out.parents for p in roots), 'fresh separate output required')
    out.mkdir(parents=True); terminal = Terminal(out); timer = threading.Timer(BUDGET,terminal.expire); timer.daemon=True; timer.start()
    try:
        need(not terminal.record(dict(status='running',completed=False,stage='N12-A')), 'initial receipt write failed')
        result = execute(args,terminal,runtime_factory); terminal.complete(result); print(json.dumps(dict(FLAGS,**result))); return 0
    except Exception as error: terminal.fail(error); print(str(error),file=sys.stderr); return 1
    finally: timer.cancel()


if __name__ == '__main__': raise SystemExit(main())
