"""Closed normal-install/CLI/lifecycle provenance, no Framework import."""
import hashlib,json,os,sys,sysconfig
from importlib import metadata
from pathlib import Path

def verify(c):
 assert c['support62_fastapi_cli'] is True
 f=c['fastapi_cli_contract']
 expected=json.loads((Path(__file__).parent/'FASTAPI_SOURCE_EXPECTATIONS.json').read_text())
 assert f['source_bindings']==expected,'closed official source/pth/receiver identity'
 assert f['entry']==expected[0]['path']
 assert c['official_instrument_prefix']==[f['entry'],'--']
 assert c['worker_command'][0]==f['worker_python']
 assert f['worker_python']==str(Path(c['installed_product_target']).parents[2]/'bin/python'),'original physical formal Python'
 assert f['physical_purelib']==c['installed_product_target']
 assert f['launcher_python']==str(Path(f['environment'])/'bin/python')
 assert {str(Path(sysconfig.get_path(n)).resolve())for n in ('purelib','platlib')}=={f['physical_purelib']},'actual formal physical installation roots'
 assert Path(f['entry'])==Path(f['environment'])/'bin/opentelemetry-instrument'
 lines=Path(f['entry']).read_text().splitlines()
 # uv uses its standard shell/Python trampoline for this long absolute path.
 expected_exec="'''exec' '"+f['launcher_python']+"' \"$0\" \"$@\""
 assert lines[:3]==['#!/bin/sh',expected_exec,"' '''"],'exact normal installed CLI trampoline/interpreter'
 assert c['environment']['JITTOR_NO_BUILD']=='1' and c['environment']['JT_PROBE_CACHE']=='0'
 for r in f['source_bindings']:
  p=Path(r['path']);assert p.is_file() and not p.is_symlink() and p.stat().st_size==r['bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256'],str(p)
 assert Path(f['source_pth']).read_text()==c['installed_product_target']+'\n'
 assert f['pre_instrument_entrypoint']=='support62_lifecycle_entry:install'
 assert hashlib.sha256(Path(f['receiver_wheel']['path']).read_bytes()).hexdigest()==f['receiver_wheel']['sha256']
 original=c['environment']['PYTHONPATH'].split(os.pathsep)
 assert original[0]==c['installed_product_target']
 assert c['output'] in original and str(Path(c['output']).parent) in original
 assert f['auto_site'] not in original
 assert f['direct_original_client_parent_required'] is True
 return dict(status='PASS_FASTAPI_REAL_CLI_AND_NORMAL_SHARED_SOURCE_LAYOUT',Core_loads=0,NPU_calls=0)

def require_launch(c,environ):
 verify(c);f=c['fastapi_cli_contract']
 assert environ['PYTHONPATH'].split(os.pathsep)==[f['auto_site']]+c['environment']['PYTHONPATH'].split(os.pathsep),'exact official CLI PYTHONPATH projection'
 assert sys.executable==c['worker_command'][0]
 assert environ.get('JT_PROBE_CACHE')=='0' and environ['JITTOR_HOME']==c['environment']['JITTOR_HOME'],'actual probe/Core-home policy'
 assert environ.get('CCACHE_DIR')==c['environment']['CCACHE_DIR'],'actual exact device CCACHE_DIR policy'
 marker=getattr(sys,'_support62_startup_chain',None)
 assert marker and marker['source']==c['http_receiver_hook']['path'] and marker['sha256']==c['http_receiver_hook']['sha256']
 entries=[e for e in metadata.entry_points(group='opentelemetry_pre_instrument')if e.name=='support62_lifecycle']
 assert len(entries)==1 and entries[0].value==f['pre_instrument_entrypoint']
 from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
 assert FastAPIInstrumentor().is_instrumented_by_opentelemetry
 return dict(status='PASS_ACTUAL_OFFICIAL_INSTRUMENT_CLI_STARTUP_AND_LIFECYCLE',startup=marker,official_FastAPI_auto_instrumentation=True)
