"""Host argument/source contracts; no simulated Worker or inference claim."""
import hashlib
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from jittor_vllm import acl_batch, acl_upstream, runtime


class BatchEntryHostTests(unittest.TestCase):
    def profile(self):
        return patch.dict(os.environ, {"JT_BACKEND":"acl", "JITTOR_VLLM_PLATFORM":"acl", "JITTOR_VLLM_ACL_TENSORIZER":"1"}, clear=True)

    def test_original_model_and_all_input_options_untouched(self):
        argv=["run-batch","-i","https://example.invalid/input.jsonl","-o","s3://bucket/results.jsonl","--model","/real-qualified-checkpoint","--load-format","tensorizer","--max-num-seqs","1"]
        before=list(argv)
        with self.profile():
            self.assertEqual(acl_batch.model_argument(argv),"/real-qualified-checkpoint")
        self.assertEqual(argv,before)

    def test_inline_original_options(self):
        with self.profile():
            self.assertEqual(acl_batch.model_argument(["run-batch","--model=/model","--load-format=tensorizer"]),"/model")

    def test_wrong_commands_rejected(self):
        for argv in ([],["serve","/model"],["not-run-batch","--model","/model"]):
            with self.subTest(argv=argv),self.assertRaises(ValueError):acl_batch.model_argument(argv)

    def test_missing_model_rejected(self):
        with self.profile(),self.assertRaisesRegex(ValueError,"--model"):
            acl_batch.model_argument(["run-batch","-i","input","-o","output"])

    def test_original_llama_is_not_silently_replaced(self):
        argv=["run-batch","--model","meta-llama/Meta-Llama-3-8B-Instruct"]
        with self.profile(),self.assertRaisesRegex(runtime.PrerequisiteError,"not qualified"):
            acl_batch.model_argument(argv)
        self.assertEqual(argv[-1],"meta-llama/Meta-Llama-3-8B-Instruct")

    def test_other_loaders_rejected(self):
        for value in ("auto","dummy","bitsandbytes"):
            with self.subTest(value=value),self.profile(),self.assertRaises(runtime.PrerequisiteError):
                acl_batch.model_argument(["run-batch","--model","/model","--load-format",value])

    def test_non_target_profiles_rejected(self):
        for env in ({},{"JT_BACKEND":"cpu","JITTOR_VLLM_PLATFORM":"cpu","JITTOR_VLLM_ACL_TENSORIZER":"1"},{"JT_BACKEND":"acl","JITTOR_VLLM_PLATFORM":"acl","JITTOR_VLLM_ACL_TENSORIZER":"0"}):
            with self.subTest(env=env),patch.dict(os.environ,env,clear=True),self.assertRaises(runtime.PrerequisiteError):
                acl_batch.model_argument(["run-batch","--model","/model","--load-format","tensorizer"])

    def test_real_upstream_source_and_each_change_rejected(self):
        site=Path(os.environ["JITTOR_VLLM_TEST_VLLM_SITE"])
        acl_batch.verify_sources(site)
        with tempfile.TemporaryDirectory()as tmp:
            root=Path(tmp)
            for name in acl_batch.SOURCES:
                p=root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((site/name).read_bytes())
            acl_batch.verify_sources(root)
            for name in acl_batch.SOURCES:
                p=root/name;original=p.read_bytes();p.write_bytes(original+b"\n# Changed-source negative control\n")
                with self.assertRaisesRegex(runtime.PrerequisiteError,"source changed"):acl_batch.verify_sources(root)
                p.write_bytes(original)
            name=next(iter(acl_batch.SOURCES));p=root/name;p.unlink();p.symlink_to(site/name)
            with self.assertRaisesRegex(runtime.PrerequisiteError,"source changed"):acl_batch.verify_sources(root)

    def test_help_documents_original_command(self):
        from contextlib import redirect_stdout
        from io import StringIO
        buffer=StringIO()
        with redirect_stdout(buffer):self.assertEqual(acl_upstream.main(["--help"]),0)
        self.assertIn("run-batch -i INPUT -o OUTPUT",buffer.getvalue())


if __name__=="__main__":unittest.main()
