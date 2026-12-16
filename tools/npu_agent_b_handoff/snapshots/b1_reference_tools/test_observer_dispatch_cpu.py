"""Synthetic provider-entry callback fixtures only; no Tensor/Framework/Core."""
import types,unittest
import basic_batch as b

def official():pass
class Provider:
    def forward(self):pass

def observer(node,context='cuda:0'):
    o=object.__new__(b.BasicObserver);o.node=node;o.provider=Provider;o.method=Provider.forward;o.code=official.__code__;o.metadata_scope=None;o.input=None;o.output=None;o.tensors={};o.types=types.SimpleNamespace(active_device_context=lambda:context)
    o.e=dict(calls=0,returns=0,official_returns=0,assertion_lines=[146,148,149],observed_assertion_lines=[]);o.official_frame=types.SimpleNamespace(f_code=o.code,f_locals={});o.history=lambda:'native-history-placeholder';o.captures=[];o.capture=lambda name,value,stage:o.captures.append((name,value,stage))
    spec=b.SPECS[node];value=object();frame=types.SimpleNamespace(f_code=o.method.__code__,f_lineno=59,f_locals={'self':Provider(),spec['input_arg']:value});return o,frame,value

class ProviderEntry(unittest.TestCase):
    def test_two_mixed_provider_entries_do_not_read_badwords_locals(self):
        for node in b.SERIAL_MATH_NODES[2:]:
            o,f,x=observer(node);assert 'bad_words_last_tokens' not in o.official_frame.f_locals
            o.observe(f,'call',None);self.assertIs(o.input,x);self.assertEqual(o.e['calls'],1);self.assertEqual(o.e['returns'],0);self.assertEqual(o.e['assertion_lines'],[146,148,149]);self.assertEqual(o.captures,[('input',x,'graph')]);self.assertNotIn('expected_mask_tokens',o.e);self.assertNotIn('first_error',o.e)
    def test_exact_badwords_implementation_still_captures_unchanged_expectation(self):
        node=b.BAD_WORDS_NODES[0];o,f,x=observer(node);o.official_frame.f_locals['bad_words_last_tokens']={0:[7,9]};o.observe(f,'call',None)
        self.assertEqual(o.e['expected_mask_tokens'],{'0':[7,9]});self.assertTrue(o.e['target_mask_expected']);self.assertEqual(o.e['assertion_lines'],[448,450]);self.assertIs(o.input,x)
    def test_wrong_provider_and_public_context_still_reject(self):
        node=b.SERIAL_MATH_NODES[2]
        for mode in ['provider','context']:
            o,f,x=observer(node,context='cpu' if mode=='context' else 'cuda:0')
            if mode=='provider':f.f_locals['self']=object()
            with self.assertRaises(RuntimeError):o.observe(f,'call',None)
            self.assertTrue(o.e['first_error']);self.assertEqual(o.e['returns'],0)
if __name__=='__main__':unittest.main(verbosity=2)
