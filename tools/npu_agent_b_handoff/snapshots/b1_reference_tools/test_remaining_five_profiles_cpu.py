"""Only original parameter metadata and real first callspec reject gate; no Tensor/Core."""
import ast,types,unittest
import basic_batch as b
import remaining_batch as scope

class ProfileBinding(unittest.TestCase):
    def test_five_exact_unpassed_parameters_and_pinned_math_sources(self):
        self.assertEqual(len(scope.NODES),5);self.assertEqual(len(set(scope.NODES)),5)
        self.assertNotIn('tests/v1/sample/test_sampler.py::test_sampler_allowed_token_ids[1-32-cuda:0]',scope.NODES)
        tree=ast.parse(b.SAMPLER_TEST.read_text());fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='test_sampler_bad_words');decorators={ast.literal_eval(d.args[0]):ast.literal_eval(d.args[1]) for d in fn.decorator_list if isinstance(d,ast.Call) and getattr(d.func,'attr',None)=='parametrize' and isinstance(d.args[1],(ast.List,ast.Tuple))}
        self.assertIn(32,decorators['batch_size']);self.assertEqual(decorators['bad_words_lengths'],[(1,),(1,3),(2,2)])
        for n in scope.NODES:
            s=b.SPECS[n];self.assertIn(n,b.TARGET_VISIBLE_SAMPLER_NODES);self.assertEqual(s['callspec']['batch_size'],32);self.assertTrue(s['original_inplace'])
            self.assertEqual(s['roles']['input'],[32,1024]);self.assertEqual(s['roles']['output'],[32,1024]);self.assertEqual(s['method'],'apply_logits_processors')
            if 'bad_words[' in n:self.assertEqual(s['implementation'],b.BAD_WORDS);self.assertEqual(s['sites'],[27]);self.assertEqual(s['early_line'],443)
            else:self.assertEqual(s['implementation'],b.SAMPLER);self.assertEqual(s['sites'],[394]);self.assertEqual(s['early_line'],402);self.assertEqual(s['roles']['mask'],[32,1024]);self.assertEqual(s['role_dtypes']['mask'],'torch.bool')
    def test_existing_six_badwords_profiles_keep_original_parameters(self):
        for k,lengths in enumerate(((1,),(1,3),(2,2))):
            for batch in (1,2):
                n=f'tests/v1/sample/test_sampler.py::test_sampler_bad_words[bad_words_lengths{k}-{batch}-cuda:0]';s=b.SPECS[n]
                self.assertEqual(s['callspec'],dict(device='cuda:0',batch_size=batch,bad_words_lengths=lengths));self.assertEqual(s['roles'],{'input':[batch,1024],'output':[batch,1024]})
    def test_real_observer_entry_rejects_wrong_batch_or_lengths_before_framework_use(self):
        for n in scope.NODES[2:]:
            correct=b.SPECS[n]['callspec']
            for field,value in [('batch_size',2),('bad_words_lengths',(99,)),('device','cuda:1')]:
                p=dict(correct);p[field]=value;item=types.SimpleNamespace(nodeid=n,callspec=types.SimpleNamespace(params=p))
                with self.assertRaisesRegex(RuntimeError,'fixed original callspec'):b.BasicObserver(item,None,{},None)
if __name__=='__main__':unittest.main(verbosity=2)
