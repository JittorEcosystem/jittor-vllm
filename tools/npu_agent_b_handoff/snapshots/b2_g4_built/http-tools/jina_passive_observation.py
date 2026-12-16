"""Bounded passive observation of original Jina frontend calls and main output.
Never calls a Tensor operation, sync, model API, request, or shutdown method.
"""
import hashlib,json,os,sys,traceback
from pathlib import Path
from jina_observation_contract import offline_pairs
from jina_native_launch_observation import NativeLaunchObservation

class JinaObservation:
    def __init__(self,config):
        self.native=NativeLaunchObservation(config)
        self.c=config;self.output=Path(config['output']);self.previous=None
        self.calls=[];self.returns=[];self.identities=[];self.errors=[];self.main=[]
        self.main_calls=0;self.main_returns=0;self._active=set();self.dropped=0
        self.official=str(Path(config['official_entry']).resolve())
        site=Path(config['installed_product_directory'])
        self.encoder=str(site/'acl_jina.py');self.identity=str(site/'acl_platform.py')
        self.bound={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in (self.official,self.encoder,self.identity)}
        assert self.bound[self.official]==config['official_entry_sha256']
        assert self.bound[self.encoder]==config['product_payload']['acl_jina.py']
        assert self.bound[self.identity]==config['product_payload']['acl_platform.py']
    def persist(self,name,value):
        with (self.output/name).open('a') as stream:stream.write(json.dumps(value,ensure_ascii=False)+'\n')
    def profile(self,frame,event,value):
        if self.previous is not None:self.previous(frame,event,value)
        self.native.profile(frame,event,value)
        if event not in ('call','return'):return
        code=frame.f_code
        try:
            if code.co_filename==self.official and code.co_name=='main':
                if event=='call':self.main_calls+=1
                else:
                    self.main_returns+=1;loc=frame.f_locals
                    # Read only the Python output already produced by original embed.
                    prompts=loc.get('prompts');outputs=loc.get('outputs')
                    raw=dict(event='original_main_return_boundary',pid=os.getpid(),prompts=prompts,output_type=type(outputs).__module__+'.'+type(outputs).__qualname__,outputs=[])
                    if type(prompts)is list and type(outputs)is list:
                        for index,output in enumerate(outputs):
                            embeds=output.outputs.embedding
                            raw['outputs'].append(dict(index=index,prompt=prompts[index] if index<len(prompts)else None,request_id=getattr(output,'request_id',None),actual_output_type=type(output).__module__+'.'+type(output).__qualname__,embedding=embeds))
                    self.persist('ACTUAL_JINA_ORIGINAL_OUTPUTS.jsonl',raw)
                    self.main.append(raw)
            elif code.co_filename==self.encoder and code.co_name=='encoder_attention':
                row=dict(pid=os.getpid(),event=event,source=code.co_filename,source_sha256=self.bound[self.encoder],firstlineno=code.co_firstlineno)
                if event=='call':
                    if len(self.calls)>=512:self.dropped+=1;return
                    self._active.add(id(frame));self.calls.append(row)
                    row['operand_types']={key:type(frame.f_locals.get(key)).__module__+'.'+type(frame.f_locals.get(key)).__qualname__ for key in ('query','key','value','cumulative')}
                elif id(frame)in self._active:
                    self._active.remove(id(frame));row['actual_return_type']=type(value).__module__+'.'+type(value).__qualname__;self.returns.append(row)
                else:return
                self.persist('ACTUAL_JINA_ENCODER_BOUNDARIES.jsonl',row)
            elif code.co_filename==self.identity and code.co_name=='tensor_identity' and event=='return':
                # Only residency already checked by the original encoder frontend.
                parent=frame.f_back;within=False
                while parent is not None:
                    if parent.f_code.co_filename==self.encoder and parent.f_code.co_name=='encoder_attention':within=True;break
                    parent=parent.f_back
                if within and type(value)is dict:
                    if len(self.identities)<512:
                        row=dict(pid=os.getpid(),source=code.co_filename,source_sha256=self.bound[self.identity],firstlineno=code.co_firstlineno,actual_identity=dict(value));self.identities.append(row);self.persist('ACTUAL_JINA_ENCODER_RESIDENCY.jsonl',row)
                    else:self.dropped+=1
        except (KeyboardInterrupt,SystemExit,GeneratorExit):raise
        except Exception as error:
            row=dict(type=type(error).__name__,error=str(error),traceback=traceback.format_exc(),event=event,source=code.co_filename,line=frame.f_lineno)
            self.errors.append(row)
            try:self.persist('JINA_OBSERVER_ERRORS.jsonl',row)
            except OSError:pass
    def start(self):
        self.previous=sys.getprofile();sys.setprofile(self.profile);return self
    def finish(self):
        sys.setprofile(self.previous)
        native=self.native.finish()
        row=dict(native_submission=native,main_calls=self.main_calls,main_returns=self.main_returns,actual_main=self.main,encoder_calls=self.calls,encoder_returns=self.returns,actual_encoder_residency=self.identities,observer_errors=self.errors,dropped=self.dropped,observer_tensor_operations=0,observer_syncs=0,observer_model_calls=0,return_boundary='Profile return can be exception unwind; require original public entry exit0, worker natural exit0 and unchanged original assertions.')
        with (self.output/'OFFICIAL_JINA_RECEIPT.json').open('x')as stream:json.dump(row,stream,indent=2,ensure_ascii=False)
        return row
