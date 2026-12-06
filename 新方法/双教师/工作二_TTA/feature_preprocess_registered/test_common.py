#!/usr/bin/env python3
"""Bounded CPU tests for common identity and archive handling."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('_registered_common_test', str(HERE/'common.py'))
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)


class Tests(unittest.TestCase):
    def test_external_seal_sha_required(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            C.write_json(root/'seal.json', dict(schema_version=1, status='sealed', files={}))
            with self.assertRaises(ValueError):
                C.verify_seal(root, 'seal.json', '0'*64)

    def test_member_change_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'x.bin').write_bytes(b'a')
            C.write_json(root/'seal.json', dict(schema_version=1, status='sealed', stage='select', regis=2,
                         inputs={'key':'value'}, files={'x.bin':C.sha(root/'x.bin')}))
            digest = C.sha(root/'seal.json')
            C.verify_seal(root, 'seal.json', digest, 'select', 2, {'key':'value'}, {'x.bin'})
            (root/'x.bin').write_bytes(b'b')
            with self.assertRaises(ValueError):
                C.verify_seal(root, 'seal.json', digest)

    def test_unsafe_member_and_duplicate_key_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with self.assertRaises(ValueError):
                C.safe_path(root, '../x')
            (root/'a.json').write_text('{"a":1,"a":2}', encoding='utf-8')
            with self.assertRaises(ValueError):
                C.read_json(root/'a.json')

    def test_registered_ledger_counts_and_devices(self):
        ledger_path = HERE/'source_ledger.json'
        if not ledger_path.is_file():
            ledger_path = HERE.parent/'plans_v1/source_ledger.json'
        ledger = C.read_json(ledger_path)
        for number in (2,3,4,5):
            entry = ledger['entries'][str(number)]
            C._validate_entry(entry, number)
            wrong = dict(entry, physical_gpu=7 if entry['physical_gpu']==1 else 1)
            with self.assertRaises(ValueError):
                C._validate_entry(wrong, number)

    def test_skip_oof_is_explicit(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'support_oof.npz').write_bytes(b'original')
            (root/'identity.json').write_text('{}', encoding='utf-8')
            seal = dict(schema_version=1,status='sealed',files={n:C.sha(root/n) for n in ('support_oof.npz','identity.json')})
            C.write_json(root/'seal.json', seal); expected=C.sha(root/'seal.json')
            (root/'support_oof.npz').write_bytes(b'changed')
            C.rebind_seal(root, 'seal.json', expected, seal, skip=('support_oof.npz',))
            with self.assertRaises(ValueError):
                C.rebind_seal(root, 'seal.json', expected, seal)

    def test_checked_npz_and_fresh_write(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); path=root/'x.npz'
            C.write_npz(path, {'x':np.arange(3,dtype=np.int64)})
            np.testing.assert_array_equal(C.checked_npz(path,C.sha(path))['x'],np.arange(3))
            with self.assertRaises(FileExistsError):
                C.write_npz(path, {'x':np.arange(3)})
            C.write_json(root/'progress.json', {'n':1}, replace=True)
            C.write_json(root/'progress.json', {'n':2}, replace=True)
            self.assertEqual(C.read_json(root/'progress.json'), {'n':2})


if __name__ == '__main__':
    unittest.main()
