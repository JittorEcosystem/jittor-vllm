"""Require real collector retrieval of the original client and beam server spans."""
def tags(span):
 rows=span.get('tags',[]);assert len({x['key']for x in rows})==len(rows)
 return {x['key']:x['value']for x in rows}
def validate(body,receipt,c):
 assert not body.get('errors'),body.get('errors')
 traces=body['data'];assert len(traces)==1
 t=traces[0];traceid=receipt['trace_id'];assert t['traceID'].lower().zfill(32)==traceid
 spans=t['spans'];assert spans and len({s['spanID']for s in spans})==len(spans)
 assert all(s['traceID'].lower().zfill(32)==traceid for s in spans)
 def service(s):return t['processes'][s['processID']]['serviceName']
 clients=[s for s in spans if s['spanID'].lower().zfill(16)==receipt['client_span_id']]
 assert len(clients)==1
 client=clients[0];ct=tags(client)
 assert service(client)=='client-service'and client['operationName']=='client-span'and ct.get('span.kind')=='client'and ct.get('prompt')=='San Francisco is a'
 servers=[s for s in spans if service(s)=='vllm-server'and s['operationName']=='llm_request']
 assert 0<len(servers)<=28,'missing server tracing or internal beam request bound exceeded'
 ids=[];total=0;keys=c['span_attribute_keys']
 for s in servers:
  st=tags(s);assert st.get('span.kind')=='server'
  assert any(r['refType']=='CHILD_OF'and r['traceID'].lower().zfill(32)==traceid and r['spanID'].lower().zfill(16)==receipt['client_span_id']for r in s.get('references',[])),'server must directly inherit original client trace context'
  req=st[keys['GEN_AI_REQUEST_ID']];assert isinstance(req,str)and req.startswith(receipt['response']['id']+'-')and '-beam-'in req
  count=st[keys['GEN_AI_USAGE_COMPLETION_TOKENS']];assert type(count)is int and count==1
  assert st[keys['GEN_AI_USAGE_PROMPT_TOKENS']]>0
  total+=count;ids.append(req)
 assert len(set(ids))==len(ids)and total<=28
 fastapi=[]
 if c.get('support62_fastapi_cli'):
  for s in spans:
   st=tags(s)
   if service(s)=='vllm-server' and s['operationName']=='POST /v1/completions' and st.get('http.route')=='/v1/completions':
    assert st.get('span.kind')=='server' and st.get('http.method')=='POST' and st.get('http.status_code')==200
    assert any(r['refType']=='CHILD_OF' and r['traceID'].lower().zfill(32)==traceid and r['spanID'].lower().zfill(16)==receipt['client_span_id']for r in s.get('references',[])),'FastAPI server span must directly inherit original client remote header'
    fastapi.append(s['spanID'])
  assert len(fastapi)==1,'exact real FastAPI completion route SERVER span required'
 return dict(fastapi_server_span_ids=fastapi,status='PASS_REAL_JAEGER_ORIGINAL_CLIENT_AND_SERVER_BEAM_TRACE',trace_id=traceid,client_span_id=receipt['client_span_id'],server_span_ids=[s['spanID']for s in servers],beam_request_ids=ids,actual_traced_internal_generation_tokens=total,source_bound_internal_generation_tokens_max=28,final_returned_usage=receipt['response']['usage'],additional_model_requests=0)
