"""Bounded Host-only pre-Worker resource waiting for the existing controller.

No Runtime imports. Never retries any Worker. The original classified Guard and
V2 binding perform the actual queries/locking when called by the controller.
"""
import os
from pathlib import Path
import stat
import time
from screening_common import read,sha

class AuthorizationBlocked(RuntimeError):pass
class PrelaunchStopped(Exception):
 def __init__(self,reason):self.reason=reason;super().__init__(reason)
class B2Waiting(Exception):pass

RESOURCE_BUSY_MESSAGES=(
 'Insufficient current free HBM','Unknown or unapproved external device process ',
 'Driver-listed external PID not visible','Other compute observed before our context or during admission',
 'External CPU activity resumed','External context memory increased',
)

def validate_policy(cfg):
 p=cfg['prelaunch_wait']
 if not(p.get('schema')=='PRELAUNCH_CUMULATIVE_RESOURCE_WAIT_V2'and p.get('poll_interval_seconds')==120 and type(p.get('max_wait_seconds'))is int and 0<p['max_wait_seconds']<=min(1800,cfg['device_seconds'])):raise RuntimeError('Invalid finite prelaunch wait contract')
 receipt=Path(p['b2_priority_receipt'])
 if not receipt.is_absolute():raise RuntimeError('B2 priority path must be absolute')
 return p

def b2_priority(path,now=None,grant_expires=None):
 """Dynamic Root receipt: retain owner/canonical/TTL/evidence checks, not fixed SHA."""
 now=time.time()if now is None else now;p=Path(path)
 if not p.exists():raise B2Waiting('B2 priority receipt absent')
 if p.resolve(strict=True)!=p or p.is_symlink()or not stat.S_ISREG(p.stat().st_mode)or p.stat().st_uid!=os.getuid():raise RuntimeError('B2 priority receipt identity differs')
 r=read(p)
 if r.get('schema')!='ROOT_B2_DEVICE_PRIORITY_RECEIPT_V1'or r.get('uid')!=os.getuid()or type(r.get('B2_READY'))is not bool:raise RuntimeError('B2 priority receipt schema/owner differs')
 begin=r.get('recorded_epoch');end=r.get('expires_epoch')
 if type(begin)not in(int,float)or type(end)not in(int,float)or not 0<end-begin<=3601:raise RuntimeError('B2 priority receipt TTL contract differs')
 if grant_expires is not None and end>grant_expires:raise RuntimeError('B2 priority expiry exceeds current grant')
 if not begin<=now<end:raise B2Waiting('B2 priority receipt expired/not active')
 source=r['evidence'];q=Path(source['path'])
 if not q.is_absolute()or q.resolve(strict=True)!=q or q.is_symlink()or q.stat().st_uid!=os.getuid()or sha(q)!=source['sha256']:raise RuntimeError('B2 priority source evidence changed')
 if r['B2_READY']:raise B2Waiting('B2 ready; retain complete Support priority')
 return r

def await_admission(cfg,grant,summary,*,authorize,check,acquire,release,emit,stop_requested,resource_error,clock=time.monotonic,wall=time.time,sleep=time.sleep):
 """Charge only time inside prelaunch admission, cumulatively across batches.
 Worker/pytest time does not consume this budget. Absolute grant and phase budgets
 remain enforced by authorize(). No Worker retry or counter reset is performed.
 """
 policy=validate_policy(cfg);prior=summary.get('resource_wait_seconds',0.)
 if type(prior)not in(int,float)or not 0<=prior<=policy['max_wait_seconds']:raise RuntimeError('Invalid persisted cumulative resource wait')
 entered=clock()
 def charged():return prior+max(0.,clock()-entered)
 def persist():summary['resource_wait_seconds']=charged()
 remaining=policy['max_wait_seconds']-prior
 # Per-admission diagnostic deadline, never reused as a phase-wide wait deadline.
 summary['prelaunch_wait_deadline_epoch']=min(wall()+remaining,grant['expires'])
 def active():
  persist()
  if stop_requested():raise PrelaunchStopped('USER_STOP')
  if not grant['not_before']<=wall()<grant['expires']:
   summary.update(status='BLOCKED_AUTHORIZATION',stop_reason='GRANT_EXPIRED_OR_NOT_ACTIVE');emit(summary);raise AuthorizationBlocked('Grant expired/not active during resource wait')
  if charged()>=policy['max_wait_seconds']:raise PrelaunchStopped('RESOURCE_WAIT_BUDGET_EXHAUSTED')
 def pause(status,reason):
  persist();summary.update(status=status,last_prelaunch_resource_error=reason,prelaunch_no_worker_retry=True);emit(summary)
  until=min(wall()+policy['poll_interval_seconds'],wall()+max(0.,policy['max_wait_seconds']-charged()),grant['expires'])
  while wall()<until:
   active();authorize();sleep(min(1.,until-wall()))
  active()
 try:
  while True:
   fd=None
   try:
    active();authorize();b2_priority(policy['b2_priority_receipt'],wall(),grant['expires'])
    check('resource_admission_observation1');sleep(min(5.,max(0.,policy['max_wait_seconds']-charged())))
    active();authorize();b2_priority(policy['b2_priority_receipt'],wall(),grant['expires']);check('resource_admission_observation2')
    fd=acquire();active();authorize();b2_priority(policy['b2_priority_receipt'],wall(),grant['expires']);check('resource_admission_locked');active();authorize()
    persist();summary.update(status='RUNNING',last_prelaunch_resource_error=None);emit(summary)
    return fd
   except B2Waiting as error:
    if fd is not None:release(fd);fd=None
    pause('WAITING_B2',str(error))
   except BlockingIOError as error:
    if fd is not None:release(fd);fd=None
    pause('WAITING_RESOURCE','V2 collaboration lock busy: '+str(error))
   except resource_error as error:
    if fd is not None:release(fd);fd=None
    if not any(str(error).startswith(message)for message in RESOURCE_BUSY_MESSAGES):raise
    pause('WAITING_RESOURCE',str(error))
   except BaseException:
    if fd is not None:release(fd)
    raise
 finally:
  persist();emit(summary)


def check_running_authorization(grant_path,expected_sha,now=None):
 """Small exact-GO check in the existing five-second supervisor callback."""
 if sha(grant_path)!=expected_sha:raise AuthorizationBlocked('Running grant identity changed')
 grant=read(grant_path)
 if grant.get('parent_derived'):
  from parent_controller_adapter import check_running
  check_running(grant_path,expected_sha)
 now=time.time()if now is None else now
 if not grant['not_before']<=now<grant['expires']:raise AuthorizationBlocked('Running grant expired/not active')
 return grant
