"""Public native Var.data only. Import is CPU-safe; execution needs a grant."""
from pathlib import Path
import argparse
import ctypes
import gc
import hashlib
import inspect
import json
import os
import sys
import traceback
import weakref
from types import GetSetDescriptorType

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def require(ok,message):
    if not ok:raise RuntimeError('Native DataView refused: '+message)

def sdk_mapping(jt,toolkit):
    """Actual public CANN queries; no init, context switch or fake API."""
    library=(Path(toolkit)/'lib64/libascendcl.so').resolve(strict=True)
    require(library.is_relative_to(Path(toolkit).resolve()),'SDK path')
    lib=ctypes.CDLL(str(library),mode=os.RTLD_NOLOAD|os.RTLD_NOW)
    current=int(jt.core.current_device());require(current==0,'native user ordinal')
    calls=[]
    def query(name,value=None):
        fn=getattr(lib,name);out=ctypes.c_int32(-1)
        fn.argtypes=([ctypes.POINTER(ctypes.c_int32)] if value is None else [ctypes.c_int32,ctypes.POINTER(ctypes.c_int32)])
        fn.restype=ctypes.c_int
        code=fn(ctypes.byref(out)) if value is None else fn(value,ctypes.byref(out))
        calls.append(dict(api=name,input=value,return_code=code,output=out.value))
        require(code==0 and out.value>=0,'SDK query '+name);return out.value
    require(query('aclrtGetDevice')==0,'SDK current ordinal')
    logical=query('aclrtGetLogicDevIdByUserDevId',0)
    physical=query('aclrtGetPhyDevIdByLogicDevId',0)
    require(query('aclrtGetUserDevIdByLogicDevId',logical)==0 and query('aclrtGetLogicDevIdByPhyDevId',physical)==0,'SDK inverse mapping')
    require(logical==physical==3 and os.environ.get('ASCEND_RT_VISIBLE_DEVICES')=='3','SDK physical mapping')
    return dict(user=0,logical=logical,physical=physical,backend='acl',calls=calls,library=str(library))

def native(config,record):
    import jittor as jt
    import numpy as np
    require(Path(jt.__file__).resolve().parent==Path(config['framework_directory']),'installed source')
    require(Path(jt.core.__file__).resolve()==Path(config['core_file']) and sha(jt.core.__file__)==config['core_sha256'],'actual frozen Core')
    require(jt.compiler.has_acl and jt.compiler.build_config.backend=='acl' and jt.compiler.core_build_is_current(),'current ACL Core')
    require(Path(jt.compiler.cache_path).resolve()==Path(config['core_file']).parent,'original cache')
    descriptor=inspect.getattr_static(jt.Var,'data')
    require(isinstance(descriptor,GetSetDescriptorType) and descriptor.__objclass__ is jt.core.Var and jt.Var is jt.core.Var,'public native descriptor')
    record['native_identity']=dict(jittor_file=jt.__file__,core_file=jt.core.__file__,core_sha256=sha(jt.core.__file__),cache=jt.compiler.cache_path,source_current=True,descriptor='native jt.core.Var.data')
    def live():
        c=jt.introspection.counters
        return dict(held_vars=c.held_vars,live_vars=c.live_vars,live_ops=c.live_ops)
    def expect(kind,action,label):
        try:action()
        except kind as error:record['rejections'].append(dict(case=label,type=type(error).__name__,message=str(error)))
        else:raise AssertionError('required rejection missing: '+label)
    record['fallback_before']=int(jt.core.backend_fallback_count());require(record['fallback_before']==0,'initial fallback')
    with jt.runtime.scope(use_cuda=1,backend_fallback='error'):
        require(str(jt.flags.backend_fallback)=='error','fallback policy')
        record['sdk_mapping']=sdk_mapping(jt,config['environment']['ASCEND_TOOLKIT_HOME'])
        before=int(jt.flags.use_cuda)
        with jt.flag_scope(use_acl=0):
            require(int(jt.flags.use_cuda)==0,'explicit public Host context')
            tensor=jt.array(np.arange(6,dtype=np.int32).reshape(2,3));view=tensor.data
            pointer=int(view.__array_interface__['data'][0]);second=tensor.data
            require(tensor.location()=='cpu' and tensor.placement_backend==0,'Host allocation')
            assert pointer==tensor.raw_ptr and not view.flags.owndata and view.base is not None and view.flags.writeable
            assert tuple(view.shape)==(2,3) and view.dtype==np.dtype('int32') and np.shares_memory(view,second)
            view[0,0]=101;assert int(tensor.numpy()[0,0])==101
            tensor.data=np.full((2,3),7,dtype=np.int32);assert tensor.raw_ptr==pointer and np.all(view==7)
            record['cases'].append(dict(case='shared_pointer_two_views_bidirectional_writes',pointer=pointer,shape=list(view.shape),dtype=str(view.dtype),passed=True))
            expect(IndexError,lambda:view.__getitem__((2,0)),'out_of_bounds_read')
            expect(IndexError,lambda:view.__setitem__((0,3),1),'out_of_bounds_write')
            expect(ValueError,lambda:view.__setitem__(Ellipsis,np.zeros((5,5),dtype=np.int32)),'view_shape')
            expect(ValueError,lambda:view.__setitem__((0,0),'not-an-int'),'view_dtype')
            expect(TypeError,lambda:descriptor.__get__(object(),jt.Var),'foreign_holder')
            expect(RuntimeError,lambda:setattr(tensor,'data',np.zeros((2,3),dtype=np.float32)),'native_setter_dtype')
            expect(RuntimeError,lambda:setattr(tensor,'data',np.zeros((1,),dtype=np.int32)),'native_setter_size')
            tensor.assign(jt.array(np.full((4,2),9,dtype=np.int32)));current=tensor.data
            assert int(current.__array_interface__['data'][0])!=pointer and np.all(view==7) and np.all(current==9)
            del tensor,second
            gc.collect()
            churn=[jt.array(np.zeros((2,3),dtype=np.int32)) for _ in range(8)]
            for v in churn:v.sync()
            view[1,2]=33;assert view[1,2]==33 and np.all(current==9)
            record['cases'].append(dict(case='old_allocation_retained_across_holder_rebind_delete',passed=True,old_pointer=pointer))
            del v,churn,view,current
            gc.collect()
            # Official test_array.py::test_data uses these same public counters
            # to test release. Never dereference an address after final release.
            owner=jt.array([1,2,3]);held=owner.data;watch=weakref.ref(held);retained=live()
            del owner;gc.collect();assert live()==retained
            del held;gc.collect();released=live()
            assert watch() is None and released!=retained
            record['cases'].append(dict(case='last_DataView_release',retained=retained,released=released,array_collected=True,freed_pointer_dereferenced=False,passed=True))
        record['Host_context_restored']=int(jt.flags.use_cuda)==before
        require(record['Host_context_restored'],'Host context restoration')
        record['fallback_after']=int(jt.core.backend_fallback_count())
    record['fallback_after_scope']=int(jt.core.backend_fallback_count())
    require(record['fallback_after']==record['fallback_after_scope']==0,'fallback')
    require(not any(n in sys.modules for n in ('jittor_vllm.acl_host_storage','vllm')),'A helper/Engine imported')

def validate_result(record):
    require(record.get('status')=='PASS_NATIVE_DATAVIEW_ONLY' and record.get('Host_context_restored') is True,'native completion')
    require({c['case'] for c in record.get('cases',[]) if c.get('passed')}=={'shared_pointer_two_views_bidirectional_writes','old_allocation_retained_across_holder_rebind_delete','last_DataView_release'},'all native cases')
    require(len(record.get('rejections',[]))==7,'original negative cases')
    require(all(record.get(k)==0 for k in ('fallback_before','fallback_after','fallback_after_scope','fallback_finally')),'zero fallback')
    require(record.get('sdk_mapping',{}).get('physical')==3 and record['sdk_mapping'].get('user')==0 and record['sdk_mapping'].get('logical')==3,'mapping')

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--receipt-only',action='store_true');p.add_argument('--native',action='store_true');p.add_argument('--grant',type=Path)
    args=p.parse_args();c=json.loads(args.config.read_text())
    if args.receipt_only:
        require(not args.native,'exclusive mode')
        print(json.dumps(dict(script=str(Path(__file__).resolve()),sha256=sha(__file__),python=sys.executable,framework_modules=[n for n in ('jittor','torch','vllm','jittor_core') if n in sys.modules],native_called=False)));return 0
    require(args.native and args.grant,'new exact native grant required')
    stage=args.config.resolve().parent;g=json.loads(args.grant.read_text())
    require(g.get('execution_authorized') is True and g.get('manifest_sha256')==sha(stage/'RUN_MANIFEST.json') and g.get('native_workers')==1,'new native scope')
    admission=json.loads((stage/'future-run/RESOURCE_ADMISSION.json').read_text());require(admission['snapshot']['physical_device']==3,'held admission')
    require(os.environ.get('JITTOR_NO_BUILD')=='1' and os.environ.get('ASCEND_RT_VISIBLE_DEVICES')=='3','no build/mask')
    r=dict(status='FAIL_NATIVE_DATAVIEW',pid=os.getpid(),start_ticks=int(Path('/proc/self/stat').read_text().rsplit(') ',1)[1].split()[19]),entry_file=str(Path(__file__).resolve()),entry_sha256=sha(__file__),python_executable=sys.executable,cases=[],rejections=[],Engine='NOT_RUN',A_helper='NOT_IMPORTED')
    try:
        native(c,r);r['status']='PASS_NATIVE_DATAVIEW_ONLY'
    except BaseException:
        r['first_error']=traceback.format_exc();sys.stderr.write(r['first_error'])
    finally:
        jt=sys.modules.get('jittor');r['fallback_finally']=int(jt.core.backend_fallback_count()) if jt is not None and hasattr(jt,'core') else None
        if r['status']=='PASS_NATIVE_DATAVIEW_ONLY':
            try:validate_result(r)
            except BaseException:
                r.update(status='FAIL_NATIVE_DATAVIEW',first_error=traceback.format_exc());sys.stderr.write(r['first_error'])
        with (stage/'future-run/native.json').open('x') as f:json.dump(r,f,indent=2);f.write('\n')
    return 0 if r['status']=='PASS_NATIVE_DATAVIEW_ONLY' else 1

if __name__=='__main__':raise SystemExit(main())
