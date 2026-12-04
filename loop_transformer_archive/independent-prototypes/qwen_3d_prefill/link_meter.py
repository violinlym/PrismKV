import ctypes as c
import threading,time,statistics,re,subprocess,json
from pathlib import Path
lib=c.CDLL('libnvidia-ml.so.1')
def call(fn,*args):
    status=getattr(lib,fn)(*args)
    if status: raise RuntimeError((fn,status))
call('nvmlInit_v2')
handles=[]
for i in range(8):
    h=c.c_void_p()
    call('nvmlDeviceGetHandleByIndex_v2',i,c.byref(h))
    handles.append(h)
def nv():
    txt=subprocess.check_output(['nvidia-smi','nvlink','-gt','d'],text=True)
    return [sum(map(int,re.findall('Data '+direction+r': (\d+) KiB',txt))) for direction in ['Tx','Rx']]
def meter(rows,stop):
    while not stop.is_set():
        t=time.monotonic()
        totals=[0,0]
        for h in handles:
            for k in (0,1):
                v=c.c_uint()
                call('nvmlDeviceGetPcieThroughput',h,k,c.byref(v))
                totals[k]+=v.value
        rows.append([t,*totals])
        stop.wait(.04)
def start():
    global stop,thread,rows,base,pre,start_time
    rows=[];stop=threading.Event();thread=threading.Thread(target=meter,args=(rows,stop));thread.start()
    time.sleep(1)
    base=rows[:]
    pre=nv()
    start_time=time.monotonic()
def end(start,end):
    post=nv();stop.set();thread.join()
    active=[row for row in rows if start+.05<row[0]<end-.05]
    report=dict(seconds=end-start,samples=len(active),pcie_KiB_s=[statistics.mean(row[i] for row in active) for i in [1,2]],idle_KiB_s=[statistics.mean(row[i] for row in base) for i in [1,2]],nvlink_delta_KiB=[b-a for a,b in zip(pre,post)],active_samples=active)
    Path(__file__).with_name('link_metrics.json').write_text(json.dumps(report))
    print({k:v for k,v in report.items() if k!='active_samples'},flush=True)
