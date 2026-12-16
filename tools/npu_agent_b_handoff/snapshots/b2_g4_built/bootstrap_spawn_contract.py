"""Source-bound prospective bootstrap command checks, Host metadata only.
Metadata-only helpers shared by the separately source-bound lease executor.
"""
import ast
import hashlib
from pathlib import Path
from types import CodeType


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_contract(path):
    path=Path(path);source=path.read_bytes();tree=ast.parse(source)
    assignments={n.targets[0].id:ast.literal_eval(n.value)for n in tree.body
                 if isinstance(n,ast.Assign)and len(n.targets)==1 and isinstance(n.targets[0],ast.Name)
                 and n.targets[0].id in('_PROBE','_RERUN')}
    compiled=compile(source,str(path),'exec',dont_inherit=True)
    main=next(c for c in compiled.co_consts if isinstance(c,CodeType)and c.co_name=='main')
    loops=[n for n in ast.walk(tree)if isinstance(n,ast.For)and ast.unparse(n.iter)=='range(2)']
    assert len(loops)==1,'original two-child bootstrap policy changed'
    calls=[n for n in ast.walk(tree)if isinstance(n,ast.Call)and isinstance(n.func,ast.Attribute)
           and isinstance(n.func.value,ast.Name)and n.func.value.id=='subprocess'and n.func.attr=='run']
    assert len(calls)==1 and ast.unparse(calls[0].args[0])=="[sys.executable, '-c', _PROBE]"
    assert not any(k.arg in('pass_fds','close_fds','start_new_session','preexec_fn')for k in calls[0].keywords)
    assert 'import os, jittor'in assignments['_PROBE'] and 'jittor.ones(3) * 2'in assignments['_PROBE']
    return dict(path=str(path),sha256=hashlib.sha256(source).hexdigest(),probe=assignments['_PROBE'],
                probe_sha256=hashlib.sha256(assignments['_PROBE'].encode()).hexdigest(),main_code=main,
                original_children_max=2,original_default_close_fds=True)


def validate_prospective_spawn(argv,env,original,parent_code,parent_globals,python,private_home):
    """Admission rule for a future scoped Host hook; never starts a child."""
    info=source_contract(original.__file__)
    assert parent_code==info['main_code'] and parent_code is original.main.__code__
    assert parent_globals is vars(original),'foreign original bootstrap globals'
    assert argv==[str(python),'-c',info['probe']],'original bootstrap probe argv changed'
    assert env['JT_BACKEND']=='acl' and env['JT_BUILD_USE_ACL']=='1' and env['JITTOR_NO_BUILD']=='0'
    assert env['JT_BUILD_USE_MPI']=='0' and env['JT_AUTO_GRAPH_REPLAY']=='0'
    assert env['JITTOR_HOME']==str(private_home)
    assert not any(env.get(k)for k in('JITTOR_SOURCE_ROOT','JITTOR_TORCH_RUNTIME_ROOT','JITTOR_TORCH_PROJECT_ROOT'))
    return dict(status='PASS_SOURCE_AND_PROSPECTIVE_ARGV_ONLY_NOT_LIFECYCLE',probe_sha256=info['probe_sha256'],
                Framework_imports=0,Core_imports=0,NPU_calls=0)
