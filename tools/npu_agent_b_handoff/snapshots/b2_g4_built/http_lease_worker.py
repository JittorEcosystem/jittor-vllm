"""Source-qualified parent/OFD lease before original HTTP worker imports Runtime."""
import os,pathlib,sys,runpy
D=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(D))
import executor_support
c=os.environ['B2_ENGINE_SOURCE_CONFIG']
executor_support.lease(pathlib.Path(os.environ['F2B_HOST_RECEIPT_DIR']))
sys.argv=[str(D/'http-tools/received_engine_worker.py'),'--config',c]
runpy.run_path(sys.argv[0],run_name='__main__')
