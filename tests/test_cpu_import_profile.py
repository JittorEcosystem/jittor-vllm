"""Exact CPU import admission is distinct from device/function acceptance."""
import copy
import importlib.util
import json
from pathlib import Path
import tomllib
import unittest
from jittor_vllm import version_contract as version

ROOT=Path(__file__).parents[1]
spec=importlib.util.spec_from_file_location('source_contract_checker',ROOT/'tools/check_compatibility.py')
checker=importlib.util.module_from_spec(spec);spec.loader.exec_module(checker)

class TestCpuImportProfile(unittest.TestCase):
    def test_explicit_cpu_pair_required(self):
        for backend,platform in [('cpu','cpu'),('cpu','acl'),('acl','cpu'),('cuda','cuda'),('', '')]:
            env={'JT_BACKEND':backend,'JITTOR_VLLM_PLATFORM':platform}
            self.assertIs(version.cpu_variant_selected(env),backend==platform=='cpu')

    def test_exact_cpu_wheel_pair(self):
        self.assertTrue(version.supported_version_pair('0.29.0+cpu','0.29.0',cpu_mode=True))
        for dist,module in [('0.29.0+cuda','0.29.0'),('0.30.0+cpu','0.30.0'),('0.29.0+cpu','0.29.0+cpu'),(None,'0.29.0')]:
            self.assertFalse(version.supported_version_pair(dist,module,cpu_mode=True))

    def test_truthy_values_do_not_admit_cpu_variant(self):
        for flag in (1,'cpu','true',None):
            self.assertFalse(version.supported_version_pair('0.29.0+cpu','0.29.0',cpu_mode=flag))

    def test_old_default_and_acl_contract_unchanged(self):
        self.assertTrue(version.supported_version_pair('0.29.0','0.29.0'))
        self.assertFalse(version.supported_version_pair('0.29.0+cpu','0.29.0'))
        self.assertTrue(version.supported_version_pair('0.29.0+cpu','0.29.0',acl_mode=True))
        self.assertFalse(version.acl_variant_selected({'JT_BACKEND':'cpu','JITTOR_VLLM_PLATFORM':'cpu'}))

    def test_declared_native_and_frontend_archives(self):
        matrix=json.loads((ROOT/'compatibility.json').read_text())
        project=tomllib.loads((ROOT/'pyproject.toml').read_text())['project']
        checker.validate_framework_source(matrix,project)
        self.assertEqual(matrix['frontend_source']['native_base_commit'],matrix['framework_source']['commit'])
        self.assertFalse(matrix['frontend_source']['upstream_merged'])

    def test_frontend_source_cannot_be_undocumented_override(self):
        matrix=json.loads((ROOT/'compatibility.json').read_text())
        project=tomllib.loads((ROOT/'pyproject.toml').read_text())['project']
        for field,value in [('commit','main'),('native_base_commit','0'*40),('version','9.9.9'),('repository','https://invalid.example/repo')]:
            changed=copy.deepcopy(matrix);changed['frontend_source'][field]=value
            with self.subTest(field=field), self.assertRaises(ValueError):
                checker.validate_framework_source(changed,project)

    def test_dependency_must_match_declared_frontend(self):
        matrix=json.loads((ROOT/'compatibility.json').read_text())
        project=tomllib.loads((ROOT/'pyproject.toml').read_text())['project']
        changed=copy.deepcopy(project)
        changed['dependencies']=[value.replace(matrix['frontend_source']['commit'],'f'*40) if value.startswith('jittor-compat ') else value for value in changed['dependencies']]
        with self.assertRaises(ValueError):checker.validate_framework_source(matrix,changed)

if __name__=='__main__':unittest.main()
