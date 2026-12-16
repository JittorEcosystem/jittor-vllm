"""Read actual initialized SDK mapping. No Tensor operation/readback."""
import ctypes,hashlib,json,pathlib
sha=lambda p:hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def capture(jt,path,c):
 r={'Core':str(jt.core.__file__),'Core_sha256':sha(jt.core.__file__),'stamp_sha256':sha(c['core_stamp']),'SDK_queries':[]}
 assert pathlib.Path(jt.core.__file__).resolve()==pathlib.Path(c['core_file']).resolve()
 assert r['Core_sha256']==c['core_sha256']and r['stamp_sha256']==c['core_stamp_sha256']
 assert jt.compiler.core_build_is_current()and jt.compiler.build_config.backend=='acl'
 def save():path.write_text(json.dumps(r,indent=2)+'\n')
 acl=ctypes.CDLL('libascendcl.so')
 def query(name,value=None):
  api=getattr(acl,name);api.restype=ctypes.c_int;api.argtypes=([ctypes.c_int]if value is not None else[])+[ctypes.POINTER(ctypes.c_int)];out=ctypes.c_int(-1)
  code=api(*(([value]if value is not None else[])+[ctypes.byref(out)]));r['SDK_queries'].append({'api':name,'input':value,'code':code,'output':out.value});save();assert code==0;return out.value
 mapping=collect_mapping(query,c['physical_device'])
 r.update(mapping=mapping,fallback=int(jt.core.backend_fallback_count()),source_current=True)
 assert r['fallback']==0;save();return r

def collect_mapping(query,expected_physical):
 """Use the bound CANN9.0.1/public Adapter's two separate inverse pairs.

 Legacy *PhyDevIdByLogicDevId applies visibility to its input USER ordinal.
 Legacy *LogicDevIdByPhyDevId returns USER ordinal, despite its symbol name.
 Do not feed true/unmasked logical ID through legacy visibility a second time.
 This is source/evidence qualified for the pinned existing installation, not
 a claim about every future CANN version. No set-device or Runtime init here.
 """
 assert type(expected_physical)is int and expected_physical>=0
 user=query('aclrtGetDevice')
 assert type(user)is int and user==0
 logical=query('aclrtGetLogicDevIdByUserDevId',user)
 assert type(logical)is int and logical>=0
 physical=query('aclrtGetPhyDevIdByLogicDevId',user)
 assert type(physical)is int and physical==expected_physical
 assert query('aclrtGetLogicDevIdByPhyDevId',physical)==user
 assert query('aclrtGetUserDevIdByLogicDevId',logical)==user
 return {'user_device':user,'logical_device':logical,'physical_device':physical,'reciprocal':True}
