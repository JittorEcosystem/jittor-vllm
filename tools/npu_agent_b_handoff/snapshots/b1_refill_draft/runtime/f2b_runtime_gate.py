"""Exact preserved f2b/ce3 runtime gate. Called only within admitted real worker."""
import inspect,os
from pathlib import Path
from screening_common import require,sha,read
FRAMEWORK='f2b5739f149f80c13d696f45f6c282bcee115296'
ADAPTER='9456fed63b973ebd082163bb52016c11a1cf1c0e'

def require_npu(cfg,torch,jt,record):
 require(cfg['candidate']['framework_compat']==FRAMEWORK and cfg['candidate']['adapter']==ADAPTER,'wrong f2b cohort')
 import jittor_vllm
 from importlib import metadata
 review=read(cfg['fixed_candidate_review']['path']);target=Path(review['adapter_target'])
 require(Path(jittor_vllm.__file__).resolve()==target/'jittor_vllm/__init__.py','actual isolated Adapter source path differs')
 distribution=metadata.distribution('jittor-vllm')
 require(Path(distribution.locate_file('jittor_vllm/__init__.py')).resolve()==target/'jittor_vllm/__init__.py','actual Adapter distribution root differs')
 record['actual_adapter_target']=str(target)
 require(jt.compiler.has_acl and jt.compiler.build_config.backend=='acl','actual ACL build required')
 require(jt.compiler.core_build_is_current(),'Core is not current for installed source')
 capability=jt.capability.accelerator('acl');require(capability.enabled and capability.evidence.get('build_backend')=='acl','ACL capability disabled')
 from jittor.compat.torch import namespace_owner
 require(namespace_owner(torch)is jt,'actual namespace owner mismatch')
 # The frozen original unpack uses view(dtype). The exact frontend source
 # would use a NumPy path only if this native export were absent; reject
 # that condition before the original test instead of silently falling back.
 require(callable(getattr(jt,'reinterpret_view',None)),'original unpack requires actual native reinterpret_view; NumPy view fallback forbidden')
 record['unpack_native_reinterpret_view_present']=True
 require(Path(jt.core.__file__).resolve()==Path(cfg['Core']['path']).resolve() and sha(jt.core.__file__)==cfg['Core']['sha256'],'actual loaded Core differs')
 require(sha(cfg['stamp']['path'])==cfg['stamp']['sha256'],'actual stamp differs')
 from jittor_vllm import acl_platform,_acl_platform
 expected={'acl_platform.py':'2ceb3cb297bbe473bc11943acb4171d16f10d7cef92f8539466afcca44f5e2f7','_acl_platform.py':'380f51b035293e1ed526dc618b707cee63e13e9c7ada760879b74357f1243c2c'}
 for module in (acl_platform,_acl_platform):require(sha(module.__file__)==expected[Path(module.__file__).name],'formal ce3 platform source differs')
 require(acl_platform.AclPlatform is _acl_platform.AclPlatform,'public platform alias differs')
 from jittor_vllm.acl_installation import verify
 installation=verify();require(all(installation.get(r,{}).get('version')=='2.0.2'for r in ('jittor','jittor-compat'))and installation.get('critical_source_files_checked')==48 and installation.get('Core_imported')is False,'formal installation source metadata differs')
 require(torch.cuda.is_available()and int(jt.core.backend_device_count('acl'))>0,'ACL device unavailable')
 require(int(jt.core.backend_fallback_count())==0 and str(jt.flags.backend_fallback)=='error','fallback detected/policy differs')
 record.update(preassert_actual_use_jit_pch=int(jt.flags.use_jit_pch),preassert_shared_cache_environment=os.environ.get('JITTOR_SHARED_CACHE'))
 require(int(jt.flags.use_jit_pch)==0 and not os.environ.get('JITTOR_SHARED_CACHE'),'PCH/shared cache forbidden for bounded runtime contract')
 require(inspect.isbuiltin(jt.core.async_launch_history),'actual launch history is not native')
 from vllm.platforms import current_platform
 require(type(current_platform)is acl_platform.AclPlatform and current_platform.device_type=='cuda'and current_platform.physical_backend=='acl'and current_platform.dist_backend=='hccl','formal ACL platform contract differs')
 require(current_platform.is_cuda()is False,'reviewed original OOT branch differs')
 current_platform.set_device('cuda:0');identity=acl_platform.device_identity(0)
 require(identity.get('backend')=='acl'and identity.get('api_device_type')=='cuda'and identity.get('user_device')==0 and identity.get('runtime_masked')is True,'actual public API to ACL mapping differs')
 require(str(identity.get('physical_device'))==str(cfg['physical_devices'][0]),'actual physical device differs')
 require(identity.get('pci')is None or str(identity['pci']).lower()==cfg['expected_pci_bus'].lower(),'actual PCI differs')
 record.update(framework_installation=installation,npu_identity=identity,original_platform_is_cuda=False,actual_use_jit_pch=int(jt.flags.use_jit_pch),actual_shared_cache_environment=os.environ.get('JITTOR_SHARED_CACHE'),cohort_identity=cfg['candidate'])
