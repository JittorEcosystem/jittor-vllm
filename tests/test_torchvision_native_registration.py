"""Native-only registration is optional; no dispatch API or flag is fabricated."""
import ast
import hashlib
from pathlib import Path
import unittest
from unittest.mock import patch
from jittor_vllm import torchvision_onnx as vision

class TestNativeRegistrationBoundary(unittest.TestCase):
    SOURCE=b'''from . import extension
from torchvision import (_autograd_registrations, _meta_registrations,
 datasets, io, models, ops, transforms, utils)
sentinel = 19
'''
    def compile(self,source=None,version='0.28.0+cpu'):
        source=self.SOURCE if source is None else source
        return vision._compile_root_source(source,'original-root.py',version)

    def test_only_native_registration_imports_are_guarded(self):
        captured=[]
        def capture(tree,*args,**kwargs):captured.append(tree);return tree
        with patch.object(vision,'PACKAGE_SHA256',hashlib.sha256(self.SOURCE).hexdigest()), patch.object(vision,'compile',capture,create=True):
            tree=self.compile()
        branch=tree.body[1]
        self.assertIsInstance(branch,ast.If)
        self.assertEqual(ast.unparse(branch.test),'extension._has_ops()')
        self.assertEqual([a.name for a in branch.body[0].names],['_autograd_registrations','_meta_registrations'])
        self.assertEqual([a.name for a in tree.body[2].names],['datasets','io','models','ops','transforms','utils'])
        self.assertEqual(ast.unparse(tree.body[-1]),'sentinel = 19')

    def test_changed_original_source_is_rejected(self):
        with patch.object(vision,'PACKAGE_SHA256',hashlib.sha256(self.SOURCE).hexdigest()):
            with self.assertRaises(vision.UnsupportedOnnxImport):self.compile(self.SOURCE+b'\n')

    def test_wrong_version_rejected(self):
        with patch.object(vision,'PACKAGE_SHA256',hashlib.sha256(self.SOURCE).hexdigest()):
            with self.assertRaises(vision.UnsupportedOnnxImport):self.compile(version='0.29.0+cpu')

    def test_consumers_cannot_be_silently_removed(self):
        for symbol in ('_autograd_registrations','_meta_registrations'):
            source=self.SOURCE+('\nconsumer = '+symbol+'\n').encode()
            with self.subTest(symbol=symbol), patch.object(vision,'PACKAGE_SHA256',hashlib.sha256(source).hexdigest()):
                with self.assertRaises(vision.UnsupportedOnnxImport):self.compile(source)

    def test_extension_must_be_initialized_first(self):
        source=self.SOURCE.replace(b'from . import extension\n',b'')
        with patch.object(vision,'PACKAGE_SHA256',hashlib.sha256(source).hexdigest()):
            with self.assertRaises(vision.UnsupportedOnnxImport):self.compile(source)

    def test_aliases_are_not_accepted(self):
        source=self.SOURCE.replace(b'_meta_registrations,',b'_meta_registrations as changed,')
        with patch.object(vision,'PACKAGE_SHA256',hashlib.sha256(source).hexdigest()):
            with self.assertRaises(vision.UnsupportedOnnxImport):self.compile(source)

if __name__=='__main__':unittest.main()
