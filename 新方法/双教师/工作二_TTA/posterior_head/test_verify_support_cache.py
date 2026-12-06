#!/usr/bin/env python3
"""Five full-cache auditor fixtures; no live cache, producer, model or raw GT."""
import ast
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from unittest import mock
sys.dont_write_bytecode=True
spec=importlib.util.spec_from_file_location('_fullcache_auditor_fixture',Path(__file__).with_name('verify_support_cache.py'))
m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)


class FullCacheFixtures(unittest.TestCase):
    def test_fixed_independent_helper_and_exact716_inventory(self):
        v=m.load_helper()
        self.assertEqual(m.sha(Path(v.__file__)),m.HELPER_SHA)
        self.assertEqual(len(m.files_for(['scene%04d_00'%i for i in range(237)])),716)
        self.assertEqual(m.MAX_BYTES,3*1024**3)
        source=Path(m.__file__).read_text(encoding='utf-8'); tree=ast.parse(source,feature_version=(3,8))
        self.assertLessEqual(len(source.splitlines()),260)
        names=[a.name for n in ast.walk(tree) if isinstance(n,ast.Import) for a in n.names]
        self.assertNotIn('torch',names); self.assertNotIn('cache_support',names)

    def test_own_scope_rng_can_differ_but_backend_must_match(self):
        backend={'cpu_threads':4,'matmul':'fixed'}
        def state(seed):
            before={'backend':dict(backend),'rng':{'cpu':seed}}
            return dict(model_before='model',model_after='model',parameters_and_buffers_unchanged=True,
                        rng_backend_before=before,rng_backend_after=dict(before))
        m.state_ok(state('Bseed'),backend,'model')
        m.state_ok(state('Cseed'),backend,'model')
        altered=state('Cseed'); altered['rng_backend_after']={'backend':dict(backend),'rng':{'cpu':'mutated'}}
        with self.assertRaisesRegex(ValueError,'scope'): m.state_ok(altered,backend,'model')
        with self.assertRaisesRegex(ValueError,'backend'): m.state_ok(state('Bseed'),{'cpu_threads':1},'model')

    def test_reuse_origin_strict_SHA_and_windows_path_binding(self):
        origin=dict(engineering_dir='C:\\old\\B',summary_sha256=m.B_SUMMARY,seal_sha256=m.B_SEAL,
                    audit_sha256=m.B_AUDIT,producer_projected_sha256=m.PROJECTED)
        inputs={'C:/old/B/summary.json':m.B_SUMMARY,'C:/old/B/seal.json':m.B_SEAL,'C:/old/audit.json':m.B_AUDIT}
        m.origin_ok(origin,inputs)
        for key in ('summary_sha256','seal_sha256','audit_sha256','producer_projected_sha256'):
            bad=dict(origin); bad[key]='0'*64
            with self.subTest(key=key),self.assertRaisesRegex(ValueError,'origin'): m.origin_ok(bad,inputs)
        with self.assertRaisesRegex(ValueError,'input binding'):
            m.origin_ok(origin,{'C:/other/summary.json':m.B_SUMMARY,'C:/old/B/seal.json':m.B_SEAL,'audit':m.B_AUDIT})

    def test_B_audit_rejects_unbound_passed_and_checks_old_verified_paths(self):
        v=m.load_helper()
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); files=m.files_for(v.SCENES)
            for name in files:
                path=root/name; path.parent.mkdir(parents=True,exist_ok=True); path.write_text('{}',encoding='utf-8')
            digests={name:m.sha(root/name) for name in files}
            (root/'seal.json').write_text(json.dumps(dict(status='sealed',files=digests)),encoding='utf-8')
            seal_sha=m.sha(root/'seal.json')
            (root/'summary.json').write_text(json.dumps(dict(status='completed',completed=True,engineering_cache_passed=True,
                labels_read=False,seal_sha256=seal_sha,artifact_sha256=digests)),encoding='utf-8')
            summary_sha=m.sha(root/'summary.json'); old='C:\\archived\\B'; basis='C:\\archived\\span'
            verified={old+'\\'+name.replace('/','\\'):digest for name,digest in dict(digests,**{
                'summary.json':summary_sha,'seal.json':seal_sha}).items()}
            verified.update({basis+'\\span_arrays.npz':v.BASIS_SHA,basis+'\\span_report.json':v.REPORT_SHA})
            audit=dict(passed=True,summary_sha256=summary_sha,seal_sha256=seal_sha,verifier_sha256=m.HELPER_SHA,
                       scenes={s:{} for s in v.SCENES},verified_sha256=verified,out_dir=old,basis_dir=basis)
            auditpath=root/'audit.json'
            def bind(path,expected=None):
                actual=m.sha(path)
                if expected is not None: m.need(actual==expected,'SHA mismatch')
                return path
            def run(value):
                auditpath.write_text(json.dumps(value),encoding='utf-8')
                with mock.patch.multiple(m,B_SUMMARY=summary_sha,B_SEAL=seal_sha,B_AUDIT=m.sha(auditpath)):
                    return m.engineering_gate(root,auditpath,v,bind)
            self.assertTrue(run(audit)[2]['passed'])
            for key,value in (('passed',1),('summary_sha256','0'*64),('seal_sha256','0'*64),('verifier_sha256','0'*64)):
                bad=dict(audit); bad[key]=value
                with self.subTest(key=key),self.assertRaises(ValueError): run(bad)
            bad=dict(audit,verified_sha256=dict(verified)); bad['verified_sha256'][old+'\\summary.json']='0'*64
            with self.assertRaisesRegex(ValueError,'artifact identity'): run(bad)

    def test_full_incomplete_rejected_before_scene_array_access(self):
        v=m.load_helper()
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'summary.json').write_text(json.dumps(dict(status='failed',completed=False,full_cache_completed=False)),encoding='utf-8')
            (root/'seal.json').write_text('{}',encoding='utf-8')
            args=SimpleNamespace(out_dir=str(root),basis_dir=str(root/'basis'),engineering_dir=str(root/'B'),
                                 summary_sha256=m.sha(root/'summary.json'),seal_sha256=m.sha(root/'seal.json'))
            with mock.patch.object(v.np,'load',side_effect=AssertionError('must not load arrays')):
                with self.assertRaisesRegex(ValueError,'incomplete full cache'): m.audit(args,v)


if __name__=='__main__': unittest.main(verbosity=2)
