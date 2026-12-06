"""CPU-only tests for stage/audit identity gates."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

SPEC = importlib.util.spec_from_file_location('n8_dispatch_tested', str(Path(__file__).with_name('dispatch.py')))
DISPATCH = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(DISPATCH)


class DispatchGateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.old_root = DISPATCH.ROOT
        DISPATCH.ROOT = Path(self.temp.name)
        self.out = DISPATCH.ROOT / 'runs/smoke_attempt1'
        self.out.mkdir(parents=True)
        (DISPATCH.ROOT / 'audits').mkdir()
        (DISPATCH.ROOT / 'audit_code_v1').mkdir()
        (DISPATCH.ROOT / 'audit_code_v1/verify_probe.py').write_text('synthetic fixture verifier')
        (self.out / 'summary.json').write_text(json.dumps(dict(status='completed', smoke_passed=True)))
        (self.out / 'prediction_seal.json').write_text('{"immutable":true}')
        self.audit = dict(passed=True, out_dir=str(self.out),
                          verifier_sha256=DISPATCH.sha(DISPATCH.ROOT / 'audit_code_v1/verify_probe.py'),
                          summary_sha256=DISPATCH.sha(self.out / 'summary.json'),
                          seal_name='prediction_seal.json',
                          seal_sha256=DISPATCH.sha(self.out / 'prediction_seal.json'))

    def tearDown(self):
        DISPATCH.ROOT = self.old_root
        self.temp.cleanup()

    def save(self):
        (DISPATCH.ROOT / 'audits/check.json').write_text(json.dumps(self.audit))

    def test_exact_identity_passes(self):
        self.save()
        evidence = DISPATCH.audit_gate(1, 'check.json')
        self.assertEqual(len(evidence), 3)

    def test_different_receipt_or_truthy_integer_is_rejected(self):
        original = dict(self.audit)
        for key, value in [('passed', 1), ('out_dir', 'different-attempt'),
                           ('summary_sha256', '0' * 64), ('seal_sha256', '0' * 64),
                           ('verifier_sha256', '0' * 64),
                           ('seal_name', '../prediction_seal.json')]:
            self.audit = dict(original, **{key: value})
            self.save()
            with self.assertRaises(ValueError, msg=key):
                DISPATCH.audit_gate(1, 'check.json')

    def test_failed_smoke_cannot_be_overridden_by_audit(self):
        (self.out / 'summary.json').write_text(json.dumps(dict(status='completed', smoke_passed=False)))
        self.audit['summary_sha256'] = DISPATCH.sha(self.out / 'summary.json')
        self.save()
        with self.assertRaises(ValueError):
            DISPATCH.audit_gate(1, 'check.json')

    def test_invalid_stage_and_path_rejected(self):
        for value in ('../check.json', '/tmp/check.json', 'check.txt'):
            with self.assertRaises(ValueError):
                DISPATCH.audit_gate(1, value)
        for stage, attempt in [('locked', 1), ('smoke', 0), ('smoke', True)]:
            with self.assertRaises(ValueError):
                DISPATCH.name_for(stage, attempt)


if __name__ == '__main__':
    unittest.main()
