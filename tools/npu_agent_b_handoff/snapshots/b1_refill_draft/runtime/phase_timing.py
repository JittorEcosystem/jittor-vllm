"""Passive monotonic timings. Inclusive intervals and union-based exclusive durations."""
from contextlib import contextmanager
import time
class PhaseTimings:
 def __init__(self,clock=time.monotonic_ns):self.clock=clock;self.started=clock();self.events=[];self.stack=[]
 def begin(self,name):
  event=dict(id=len(self.events),name=name,parent=self.stack[-1]if self.stack else None,start_ns=self.clock(),end_ns=None);self.events.append(event);self.stack.append(event['id']);return event['id']
 def end(self,token):
  if not self.stack or self.stack[-1]!=token:raise RuntimeError('timing spans must close in stack order')
  self.events[token]['end_ns']=self.clock();self.stack.pop()
 @contextmanager
 def span(self,name):
  token=self.begin(name)
  try:yield
  finally:self.end(token)
 def call(self,name,fn,*args,**kwargs):
  with self.span(name):return fn(*args,**kwargs)
 def interval(self,name,start,end):
  if end<start:raise RuntimeError('negative timing interval')
  self.events.append(dict(id=len(self.events),name=name,parent=self.stack[-1]if self.stack else None,start_ns=start,end_ns=end))
 @staticmethod
 def union(intervals):
  merged=[]
  for start,end in sorted(intervals):
   if not merged or start>merged[-1][1]:merged.append([start,end])
   else:merged[-1][1]=max(merged[-1][1],end)
  return sum(end-start for start,end in merged)
 def report(self):
  stopped=self.clock();rows=[]
  for event in self.events:
   end=event['end_ns'];complete=end is not None;end=end if complete else stopped
   children=[(max(event['start_ns'],x['start_ns']),min(end,x['end_ns']if x['end_ns']is not None else stopped))for x in self.events if x['parent']==event['id']]
   overlap=self.union([(a,b)for a,b in children if b>=a]);rows.append(dict(event,inclusive_seconds=(end-event['start_ns'])/1e9,exclusive_seconds=max(0,end-event['start_ns']-overlap)/1e9,complete=complete))
  roots=[(x['start_ns'],x['end_ns']if x['end_ns']is not None else stopped)for x in self.events if x['parent']is None];accounted=self.union(roots);total=stopped-self.started
  return dict(schema='PASSIVE_MONOTONIC_STAGE_TIMING_V1',clock='monotonic_ns',process_wall_seconds=total/1e9,top_level_accounted_seconds=accounted/1e9,unscoped_seconds=max(0,total-accounted)/1e9,intervals=rows,warning='Inclusive parents include child intervals; never sum inclusive nested stages. Across-process reports are nested, not additive. Test call includes any JIT/ACL/Host work; device kernel time is not independently measured.')
