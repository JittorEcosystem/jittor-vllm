"""Only B callback logic, declared synthetic CPU frame/history fixtures; no Tensor/Core."""
import ast,copy,hashlib,json,os,types,unittest
import basic_batch as b

def dummy():pass

def history(seq,site):
    return '\n[Recent launch candidates] backend=acl device=0 stream=unknown (device-wide error); candidates are not proof of the faulting launch; overwritten=0; unavailable_threads=0; unrecorded_origin_captures=0\n  seq=%d stream=99 op=fused_op id=0 fused_ids=[13,2] python=%s'%(seq,site)

class FirstAssertBoundary(unittest.TestCase):
    def observer(self,node,report=None):
        o=object.__new__(b.BasicObserver);o.node=node;o.code=dummy.__code__;o.input=object();o.output=object();o.sealed=None
        spec=b.SPECS[node];tree=ast.parse(spec['official'].read_text());cls,fn=node.split('::')[-2:];body=next(v for v in tree.body if isinstance(v,ast.ClassDef) and v.name==cls);function=next(v for v in body.body if isinstance(v,ast.FunctionDef) and v.name==fn);o.assertions=sorted(v.lineno for v in ast.walk(function) if isinstance(v,ast.Assert))
        o.e=dict(calls=1,returns=1,observed_assertion_lines=[],before=history(3,'probe.py:1'));o.history=lambda: report if report is not None else history(6,str(b.ACT)+':110')
        o.frame=types.SimpleNamespace(f_code=o.code,f_lineno=0,f_locals={'x':o.input,'out':o.output});return o
    def lines(self,o):
        for line in o.assertions:o.frame.f_lineno=line;o.trace(o.frame,'line',None)
    def test_exact_unchanged_assertion_boundaries_and_own_seal(self):
        for node in b.SERIAL_MATH_NODES[2:]:
            o=self.observer(node);self.lines(o);self.assertIsNotNone(o.sealed);b.validate_witness(o.e['witness'],node);self.assertEqual(o.e['observed_assertion_lines'],o.assertions);self.assertEqual(o.e['assertion_counts'],{str(n):1 for n in o.assertions});self.assertEqual(o.e['early_boundary']['completed_assertion_line'],b.SPECS[node]['completed_assertion_line'])
    def test_missing_exact_source_preserves_later_original_assert_count(self):
        for node in b.SERIAL_MATH_NODES[2:]:
            o=self.observer(node,history(6,'unrelated.py:1'));self.lines(o);self.assertIsNone(o.sealed);self.assertIn('ACL submit missing',o.e['first_error']['message']);self.assertEqual(o.e['observed_assertion_lines'],o.assertions);self.assertEqual(o.e['assertion_counts'],{str(n):1 for n in o.assertions})
    def test_wrong_locals_and_missing_previous_assertion_reject(self):
        node=b.SERIAL_MATH_NODES[2]
        for mode in ['locals','previous_assert']:
            o=self.observer(node)
            if mode=='locals':o.frame.f_locals['x']=object();self.lines(o)
            else:o.frame.f_lineno=b.SPECS[node]['early_line'];o.trace(o.frame,'line',None)
            self.assertIsNone(o.sealed);self.assertTrue(o.e['first_error'])
    def test_existing_fresh_source_window_and_envelope_negative_gates(self):
        node=b.SERIAL_MATH_NODES[2]
        for seq in [2,68]:
            o=self.observer(node,history(seq,str(b.ACT)+':110'));self.lines(o);self.assertIsNone(o.sealed)
        o=self.observer(node);self.lines(o)
        for key,value in [('backend','cpu'),('physical',2),('node',b.SERIAL_MATH_NODES[3])]:
            w=copy.deepcopy(o.e['witness']);w[key]=value;w['sha256']=hashlib.sha256(b.canonical({k:v for k,v in w.items() if k!='sha256'})).hexdigest()
            with self.assertRaises(RuntimeError):b.validate_witness(w,node)
if __name__=='__main__':unittest.main(verbosity=2)
