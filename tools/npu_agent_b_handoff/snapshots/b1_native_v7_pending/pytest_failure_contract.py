"""Persist real pre-test pytest nonzero exit evidence; never a product assertion."""
def pretest_failure(result,stderr):
 if result.get('original_function_entered')or result.get('pytest_exit',0)==0:return None
 lines=stderr.splitlines();effective=next((s.strip()[4:]for s in reversed(lines)if s.startswith('E   ')),None)
 return {'schema':'NATIVE_PRETEST_PYTEST_EXIT_EVIDENCE_V1','type':'OriginalPytestPreCallExit','error':effective or 'Original pytest exited %s before entering requested official function'%result.get('pytest_exit'),'pytest_exit':result.get('pytest_exit'),'stderr_tail':stderr[-65536:],'failure_class':'PRETEST_COLLECTION_OR_CONFIGURATION_ERROR','product_FAIL':False,'strict_pair_eligible':False,'fallback_count':'UNKNOWN','original_function_entered':False}
