"""Offline checks only: no model, repository code, container or verification execution."""
from pathlib import Path
import ast
import importlib.util
import json
import tempfile
import unittest
import zipfile

from amq_bench.scoring import score_record
from amq_bench.repositories import materialize_snapshot

ROOT=Path(__file__).resolve().parents[1]


class ReleaseTests(unittest.TestCase):
    def test_unavailable_has_no_conditional_usability(self):
        z=score_record(dict(d1_build_success=False,d1_service_health=False,d3_pass=False))
        self.assertEqual((z['A'],z['U'],z['V'],z['Q']),(0,None,0,0))

    def test_error_specificity_is_gated_by_error_handling(self):
        r=dict(d1_build_success=True,d1_service_health=True,d3_pass=True,d3_method='verify_script',
            d2_tool_schemas=[dict(description='Return result',inputSchema={'properties':{}})],
            gov_probe_details=[dict(structured=True,error_handled=False,error_specific=True)])
        z=score_record(r)
        self.assertEqual(z['s'],0)
        self.assertEqual(z['EFQ'],0)
        self.assertEqual(z['V'],1)
        self.assertAlmostEqual(z['Q'],(z['U']+1)/2)

    @unittest.skipUnless((ROOT/'data/amq_bench.jsonl').exists(), 'Install the separate dataset to check its files.')
    def test_installed_english_release(self):
        spec=importlib.util.spec_from_file_location('validate',ROOT/'scripts/validate_dataset.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        rows=module.validate()
        self.assertEqual(len(rows),269)
        self.assertEqual(len({r['sample_id'] for r in rows}),269)

    @unittest.skipUnless((ROOT/'data/repository_snapshots/manifest.json').exists(), 'Install the separate dataset to check its source snapshot.')
    def test_snapshot_contents_and_pinning(self):
        spec=json.loads((ROOT/'data/repository_snapshots/manifest.json').read_text())['artifact://linezolid']
        with tempfile.TemporaryDirectory() as tmp:
            target=Path(tmp)/'source'
            self.assertTrue(materialize_snapshot('artifact://linezolid',spec['commit_sha'],target))
            with zipfile.ZipFile(ROOT/spec['file']) as z:
                files=[n for n in z.namelist() if not n.endswith('/')]
                self.assertEqual(len(files),4)
                for name in files:self.assertEqual((target/name).read_bytes(),z.read(name))
            self.assertFalse((target/'.git/config').read_text().find('[remote ')>=0)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(AssertionError):materialize_snapshot('artifact://linezolid','wrong',tmp)

    def test_python_sources_parse(self):
        for p in ROOT.rglob('*.py'):
            if '.git' not in p.parts:ast.parse(p.read_text(),filename=str(p.relative_to(ROOT)))


if __name__=='__main__':unittest.main()
