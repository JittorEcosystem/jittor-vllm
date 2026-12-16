"""Prospective explicit cc_path tool, never a transparent system-compiler alias."""
import hashlib,importlib.util,json,os,pathlib,sys,time
HERE=pathlib.Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('exact_compiler_host_lease',HERE.parent/'host_lifecycle.py');h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h)
try:
 config=json.loads((HERE/'TOOLCHAIN.json').read_text())
 for key in ['compiler','timeout','interpreter','shell','ldconfig','build_shell','python_config','uname','ccec_metadata']:
  row=config[key];assert hashlib.sha256(pathlib.Path(row['path']).read_bytes()).hexdigest()==row['sha256'],'tool changed'
 binding=json.loads(os.environ['F2B_HOST_LEASE']);fd=int(os.environ['F2B_HOST_LEASE_FD'])
 assert binding['schema']=='F2B_PRIVATE_BOOTSTRAP_HOST_LEASE_V1'
 maximum_limit=1500
 if binding.get('stage_role')=='support11':
  phase_path=HERE.parent/'support11_compiler_lease.py';phase_spec=importlib.util.spec_from_file_location('exact_support11_compiler_policy',phase_path);phase=importlib.util.module_from_spec(phase_spec);phase_spec.loader.exec_module(phase);maximum_limit=phase.validate_tool_binding(binding)
 assert type(binding['max_seconds'])in(int,float)and 0<binding['max_seconds']<=maximum_limit
 remaining=binding['deadline']-time.monotonic()
 assert 0<remaining<=binding['max_seconds'],'expired/extended lease'
 h.validate_lock(fd,binding['lock_path'],binding['metadata']);os.set_inheritable(fd,True)
 # Reserve kill-after inside the original absolute deadline. No deadline
 # extension is allowed even after TERM-ignoring compiler children.
 grace=min(1.0,remaining/4);duration=remaining-grace
 output=pathlib.Path(os.environ['F2B_HOST_RECEIPT_DIR'])
 receipt=dict(pid=os.getpid(),parent=os.getppid(),metadata=h.lock_metadata(fd),deadline=binding['deadline'],duration=duration,kill_after=grace,toolchain=config,argv=sys.argv[1:],tool_role=os.environ.get('F2B_HOST_TOOL_ROLE','compiler'))
 with(output/('compiler-timeout-%d.json'%os.getpid())).open('x')as stream:json.dump(receipt,stream)
 role=os.environ.get('F2B_HOST_TOOL_ROLE','compiler')
 if role not in('compiler','ldconfig','build-shell','uname','python-config'):raise ValueError('unknown finite tool role')
 if role in('ldconfig','uname')and sys.argv[1:]!=['-p']:raise ValueError('foreign ldconfig argv')
 if role=='build-shell'and (len(sys.argv)!=3 or sys.argv[1]!='-c' or not sys.argv[2]):raise ValueError('foreign build-shell argv')
 if role=='python-config'and sys.argv[1:]!=['--includes']:raise ValueError('foreign python-config metadata argv')
 if binding.get('stage_role')=='support11':
  if role=='compiler':
   policy_path=HERE.parent/'support11_compiler_output.py';policy_spec=importlib.util.spec_from_file_location('exact_support11_compiler_outputs',policy_path);policy=importlib.util.module_from_spec(policy_spec);policy_spec.loader.exec_module(policy);policy.validate(sys.argv[1:],os.environ['JITTOR_HOME'])
  elif role=='build-shell':
   policy_path=HERE.parent/'support11_compiler_output.py';policy_spec=importlib.util.spec_from_file_location('exact_support11_shell_outputs',policy_path);policy=importlib.util.module_from_spec(policy_spec);policy_spec.loader.exec_module(policy);policy.validate_shell(sys.argv[1:],os.environ['JITTOR_HOME'],config)
 target=config[{'compiler':'compiler','ldconfig':'ldconfig','build-shell':'build_shell','uname':'uname','python-config':'python_config'}[role]]['path']
 argv=[config['timeout']['path'],'--signal=TERM','--kill-after=%.9fs'%grace,'%.9fs'%duration,target]+sys.argv[1:]
 os.environ['CCACHE_DISABLE']='1'
 os.execve(argv[0],argv,dict(os.environ))
except BaseException as error:
 print('F2B explicit compiler lease refused: %s: %s'%(type(error).__name__,error),file=sys.stderr);sys.exit(74)
