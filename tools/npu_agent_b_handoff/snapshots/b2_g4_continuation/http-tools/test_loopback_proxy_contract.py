"""Actual Host OTLP/gRPC transport regression; no Jittor, ACL, or model import."""
import concurrent.futures, copy, importlib.util, json, os, socket, subprocess, sys, threading, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('real_proxy_projection', HERE/'host_proxy_projection.py')
projection = importlib.util.module_from_spec(spec); spec.loader.exec_module(projection)

def run(output):
    import grpc
    from opentelemetry.proto.collector.trace.v1 import trace_service_pb2, trace_service_pb2_grpc
    output.mkdir(parents=True, exist_ok=False)
    received = []
    class Receiver(trace_service_pb2_grpc.TraceServiceServicer):
        def Export(self, request, context):
            received.append(request.SerializeToString())
            return trace_service_pb2.ExportTraceServiceResponse()
    server = grpc.server(concurrent.futures.ThreadPoolExecutor(max_workers=1))
    trace_service_pb2_grpc.add_TraceServiceServicer_to_server(Receiver(), server)
    port = server.add_insecure_port('127.0.0.1:0'); assert port > 0
    server.start()
    # This owned closed-connection proxy is a transport negative, not a product replacement.
    proxy = socket.socket(); proxy.bind(('127.0.0.1',0)); proxy.listen(8); proxy.settimeout(.2)
    proxy_port = proxy.getsockname()[1]; proxy_calls=[]; stop=threading.Event()
    def reject_proxy():
        while not stop.is_set():
            try:
                connection, address = proxy.accept(); proxy_calls.append(address); connection.close()
            except socket.timeout: pass
            except OSError: break
    thread=threading.Thread(target=reject_proxy); thread.start()
    child = """import json,sys
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
provider=TracerProvider(); span=provider.get_tracer('host-contract-only').start_span('loopback-probe');span.end()
exporter=OTLPSpanExporter(endpoint=sys.argv[1],insecure=True,timeout=1)
result=exporter.export([span]);exporter.shutdown();provider.shutdown()
assert not any(k in sys.modules for k in ('jittor','jittor_core','torch','vllm'))
print(json.dumps({'result':result.name,'Core_loads':0,'NPU_calls':0}))
"""
    hosts={k:'http://127.0.0.1:'+str(proxy_port) for k in projection.KEYS}
    base={'PATH':os.environ.get('PATH','/usr/bin:/bin'),'PYTHONDONTWRITEBYTECODE':'1'}
    config={'environment':dict(base), 'host_proxy_projection':{'allowed_keys':list(projection.KEYS),'required_nonempty_keys':list(projection.KEYS),'persist_values':False,'loopback_bypass':{'keys':list(projection.BYPASS_KEYS),'value':projection.BYPASS_VALUE}}}
    checks=[]
    try:
        red_env=dict(base,**hosts)
        red=subprocess.run([sys.executable,'-I','-B','-c',child,'http://127.0.0.1:'+str(port)],env=red_env,capture_output=True,text=True,timeout=10)
        (output/'RED.stdout').write_text(red.stdout);(output/'RED.stderr').write_text(red.stderr)
        assert red.returncode==0 and json.loads(red.stdout)['result']=='FAILURE', red.stdout+red.stderr
        assert not received and proxy_calls, 'RED must prove real proxy dial and no receiver delivery'
        red_proxy_calls=len(proxy_calls)
        config['environment'].update({k:projection.BYPASS_VALUE for k in projection.BYPASS_KEYS})
        green_env=projection.project(config,hosts)
        assert all(green_env[k]==hosts[k] for k in projection.KEYS), 'external proxy changed'
        green=subprocess.run([sys.executable,'-I','-B','-c',child,'http://127.0.0.1:'+str(port)],env=green_env,capture_output=True,text=True,timeout=10)
        (output/'GREEN.stdout').write_text(green.stdout);(output/'GREEN.stderr').write_text(green.stderr)
        assert green.returncode==0 and json.loads(green.stdout)['result']=='SUCCESS', green.stdout+green.stderr
        assert len(received)==1 and len(proxy_calls)==red_proxy_calls
        for key in projection.BYPASS_KEYS:
            bad=copy.deepcopy(config);del bad['environment'][key]
            try:projection.project(bad,hosts)
            except AssertionError:checks.append('REJECT_MISSING_'+key)
            else:raise AssertionError('missing bypass accepted')
            bad=copy.deepcopy(config);bad['environment'][key]='*'
            try:projection.project(bad,hosts)
            except AssertionError:checks.append('REJECT_WIDENED_'+key)
            else:raise AssertionError('widened bypass accepted')
        for key in projection.KEYS:
            bad=copy.deepcopy(config);bad['environment'][key]=hosts[key]
            try:projection.project(bad,hosts)
            except AssertionError:checks.append('REJECT_PERSISTED_'+key)
            else:raise AssertionError('persisted proxy accepted')
        missing=dict(hosts);missing.pop('HTTPS_PROXY')
        try:projection.project(config,missing)
        except AssertionError:checks.append('REJECT_MISSING_EXTERNAL_PROXY')
        else:raise AssertionError('missing external proxy accepted')
        r={'status':'PASS_ACTUAL_OTLP_GRPC_LOOPBACK_RED_GREEN_AND_EXACT_ENV_NEGATIVES','RED':'Real grpc exporter FAILURE, owned proxy contacted, no receiver request','GREEN':'Same installed grpc exporter SUCCESS, exactly one receiver request, zero additional proxy contacts','negative_checks':checks,'negative_count':len(checks),'external_proxy_preserved':True,'no_product_modules_imported':True,'Core_builds':0,'Core_loads':0,'NPU_calls':0,'not_Support_PASS':True}
        (output/'RESULT.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r));return 0
    finally:
        stop.set();proxy.close();thread.join(timeout=2);server.stop(0).wait(timeout=3)

if __name__=='__main__':
    assert len(sys.argv)==2
    raise SystemExit(run(Path(sys.argv[1])))
