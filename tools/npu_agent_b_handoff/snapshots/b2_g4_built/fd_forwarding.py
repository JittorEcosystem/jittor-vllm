"""Scoped real Popen descriptor forwarding. No Runtime/source modifications.

Caller must source-bind the original bootstrap/probe commands before install.
Unknown Python commands refuse. Native popen/fork inherit the explicitly
inheritable descriptor; actual compiler-chain retention must be independently
proven. This module does NOT assert that proof merely from Python forwarding.
"""
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

HERE=Path('/beegfs/home/tuser028/qwen35-jittor/third_party/jittor-lab/_state/b2-http955e-bootstrap-corrected-request-20261214')
sp=importlib.util.spec_from_file_location('source_bound_f2b_host_lifecycle',HERE/'host_lifecycle.py')
h=importlib.util.module_from_spec(sp);sp.loader.exec_module(h)
_HANDLES=[]


def install(fd,binding,allowed_python_argv,*,role,python_authorizer=None,command_authorizer=None):
    if _HANDLES:raise ValueError('duplicate descriptor forwarding installation')
    if binding['schema']!='F2B_PRIVATE_BOOTSTRAP_HOST_LEASE_V1':raise ValueError('foreign lease schema')
    deadline=binding['deadline'];maximum=binding['max_seconds']
    if type(maximum) not in(int,float)or not 0<maximum<=1500 or not 0<deadline-time.monotonic()<=maximum:
        raise ValueError('expired or extended finite lease')
    parent=binding['parent'];me=h.identity(os.getpid())
    if me['ppid']!=parent['pid'] or not h.same_process(parent):raise ValueError('not exact live direct child')
    h.validate_lock(fd,binding['lock_path'],binding['metadata'])
    if any(x in sys.modules for x in('jittor','jittor_core','jit_utils_core','torch','vllm','acl')):raise ValueError('late lease installation')
    os.set_inheritable(fd,True)
    watch=h.ParentWatch(parent,shutdown_signal=signal.SIGTERM,deadline=deadline)
    original=subprocess.Popen
    allowed=[list(a)for a in allowed_python_argv]
    class LeasePopen(original):
        def __init__(self,args,*pos,**kwargs):
            h.validate_lock(fd,binding['lock_path'],binding['metadata'])
            purpose=command_authorizer(args,kwargs)if command_authorizer is not None else None
            if purpose and purpose['kind']in('ldconfig','uname','original_build_run_cmd','python-config-headers','readonly-file'):
                if purpose['kind']=='readonly-file':
                    args=['/beegfs/home/tuser028/qwen35-jittor/third_party/jittor-lab/_state/b2-http955e-bootstrap-corrected-request-20261214/metadata/lease-file','-b',purpose['argv'][2]]
                elif purpose['kind']in('ldconfig','uname'):args=[str(HERE/('compiler-candidate/lease-'+purpose['kind'])),'-p']
                elif purpose['kind']=='python-config-headers':
                    args=[str(HERE/'compiler-candidate/lease-python-config'),'--includes']
                else:
                    args=[str(HERE/'compiler-candidate/lease-build-shell'),'-c',args]
                    kwargs['shell']=False
                env=dict(os.environ if kwargs.get('env')is None else kwargs['env'])
                env.update(F2B_HOST_LEASE=json.dumps(binding),F2B_HOST_LEASE_FD=str(fd),F2B_HOST_RECEIPT_DIR=os.environ['F2B_HOST_RECEIPT_DIR'])
                if purpose['kind']=='readonly-file':env['F2B_METADATA_PYTHON_TARGET']=purpose['argv'][2]
                kwargs['env']=env
            if kwargs.get('preexec_fn') is not None or kwargs.get('close_fds')is False:
                raise ValueError('preexec/blanket descriptor inheritance forbidden')
            command=list(args)if isinstance(args,(list,tuple))else None
            if command and Path(command[0]).resolve()==Path(sys.executable).resolve():
                if command not in allowed:
                    if not purpose or purpose['kind']not in('official-bootstrap','bootstrap-probe','auxiliary'):raise ValueError('unapproved Python child command')
                    allowed.append(command)
                if python_authorizer is not None:python_authorizer(command,kwargs.get('env'))
                child=dict(binding,parent=h.identity(os.getpid()))
                env=dict(os.environ if kwargs.get('env')is None else kwargs['env'])
                env['F2B_HOST_LEASE']=json.dumps(child,separators=(',',':'))
                env['F2B_HOST_LEASE_FD']=str(fd)
                env['F2B_ALLOWED_PYTHON_ARGV']=json.dumps(allowed,separators=(',',':'))
                if purpose and purpose['kind']=='auxiliary':env['F2B_AUXILIARY_TOOL_IMPORT']=json.dumps(purpose['admission'])
                paths=[x for x in env.get('PYTHONPATH','').split(os.pathsep)if x]
                site=str(HERE/'lease_site')
                paths=[site]+[x for x in paths if x!=site]
                env['PYTHONPATH']=os.pathsep.join(paths)
                kwargs['env']=env
            forwarded=tuple(kwargs.get('pass_fds',()))
            kwargs['pass_fds']=tuple(sorted(set(forwarded+(fd,))))
            self._f2b_purpose=purpose
            super().__init__(args,*pos,**kwargs)
            if purpose and purpose['kind']in('official-bootstrap','auxiliary','bootstrap-probe'):self._f2b_child_identity=h.identity(self.pid)
        def wait(self,*args,**kwargs):
            status=super().wait(*args,**kwargs)
            purpose=getattr(self,'_f2b_purpose',None)
            if purpose and purpose['kind']in('official-bootstrap','auxiliary','bootstrap-probe'):
                if purpose['kind']=='official-bootstrap':name='BOOTSTRAP_PARENT_PROCESS_EXIT.json'
                elif purpose['kind']=='auxiliary':name='AUXILIARY_IMPORT_PROCESS_EXIT.json'
                else:name='bootstrap-probe-process-%d.json'%purpose['admission']['index']
                target=Path(os.environ['F2B_HOST_RECEIPT_DIR'])/name
                if not target.exists():
                    with target.open('x')as stream:json.dump(dict(process=self._f2b_child_identity,returncode=status,natural_exit=status==0,admission=purpose['admission']),stream)
            return status
    subprocess.Popen=LeasePopen
    _HANDLES.append((fd,watch,original,LeasePopen))
    # Fork-pool children do not rerun sitecustomize. They inherit the same OFD;
    # install a new parent monitor because parent threads do not survive fork.
    fork_parent=[]
    def before_fork():
        fork_parent[:]=[h.identity(os.getpid())]
    def after_fork():
        # Capture before fork: an already reparented child must never adopt
        # init as its authorized parent. at-fork exceptions are swallowed by
        # CPython, so refusal must exit before any caller code resumes.
        try:
            parent=fork_parent[0]
            if os.getppid()!=parent['pid'] or not h.same_process(parent):
                raise ValueError('fork parent disappeared before child admission')
            h.validate_lock(fd,binding['lock_path'],binding['metadata'])
            child_watch=h.ParentWatch(parent,shutdown_signal=signal.SIGTERM,deadline=deadline)
            _HANDLES.append((fd,child_watch))
            if binding.get('enforce_source_purpose')is True:
                output=Path(os.environ['F2B_HOST_RECEIPT_DIR'])/('fork-lease-%d.json'%os.getpid())
                with output.open('x')as stream:json.dump(dict(process=h.identity(os.getpid()),parent=parent,deadline=deadline,metadata=h.lock_metadata(fd),inherited_modules=[n for n in('jit_utils_core','jittor_core','jittor')if n in sys.modules],imports_added_by_hook=0),stream)
        except BaseException:
            os._exit(74)
    os.register_at_fork(before=before_fork,after_in_child=after_fork)
    return dict(role=role,pid=os.getpid(),parent=parent,fd=fd,metadata=h.lock_metadata(fd),
                Framework_imports_before_lease=[],same_OFD='Popen pass_fds plus native inheritable fd')


def from_environment():
    binding=json.loads(os.environ['F2B_HOST_LEASE']);fd=int(os.environ['F2B_HOST_LEASE_FD'])
    allowed=json.loads(os.environ['F2B_ALLOWED_PYTHON_ARGV'])
    # The immutable command list is frozen by the outer source-bound executor.
    # Python's startup argv must equal one exact command; no injected -c payload.
    if list(sys.orig_argv)not in allowed:raise ValueError('foreign Python startup argv')
    authorizer=None;command_authorizer=None
    if binding.get('enforce_source_purpose')is True:
        purpose_spec=importlib.util.spec_from_file_location('f2b_exact_spawn_purpose',HERE/'source_purpose.py')
        purpose=importlib.util.module_from_spec(purpose_spec);purpose_spec.loader.exec_module(purpose)
        command_authorizer=purpose.authorize
    elif list(sys.orig_argv)==[sys.executable,'-B','-m','jittor_utils.bootstrap']:
        gate_spec=importlib.util.spec_from_file_location('exact_original_bootstrap_gate',HERE/'bootstrap_gate.py')
        gate=importlib.util.module_from_spec(gate_spec);gate_spec.loader.exec_module(gate)
        authorizer=gate.authorize_probe
    handle=install(fd,binding,allowed,role='source-bound-python-child',python_authorizer=authorizer,command_authorizer=command_authorizer)
    if os.environ.get('F2B_AUXILIARY_TOOL_IMPORT'):
        aux_spec=importlib.util.spec_from_file_location('f2b_exact_aux_child_guard',HERE/'auxiliary_import_guard.py')
        aux=importlib.util.module_from_spec(aux_spec);aux_spec.loader.exec_module(aux);aux.attach()
    return handle
