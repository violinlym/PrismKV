"""Cross-process task leasing; release on process exit, publish output atomically."""
import fcntl,json,os,time
from pathlib import Path
P=Path(__file__).resolve().parent

def claim(out):
 name=out.name
 if (P/'claims'/(name+'.failed')).exists():return None
 lease=(P/'claims'/(name+'.lock')).open('a+')
 try:fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
 except BlockingIOError:lease.close();return None
 if out.exists():lease.close();return None
 active=P/'claims'/f'worker_{os.getpid()}.json'
 temp=active.with_suffix('.tmp');temp.write_text(json.dumps(dict(output=str(out),pid=os.getpid(),started=time.time())));temp.replace(active)
 return lease
