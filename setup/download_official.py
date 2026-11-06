import os,json,time,hashlib,threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import requests
from importlib import import_module
get_url=import_module('gdown.download').get_url_from_gdrive_confirmation
root=Path(__file__).resolve().parent.parent
manifest=json.loads((root/'setup'/'official-files.json').read_text())
lock=threading.Lock()
def log(s):
 with lock: print(s,flush=True)
def resolve(row):
 s=requests.Session();u='https://drive.google.com/uc?id='+row['id']
 for _ in range(4):
  r=s.get(u,stream=True,timeout=(20,60))
  if 'Content-Disposition' in r.headers:
   u=r.url;r.close();return s,u
  r.raise_for_status();u=get_url(r.text);r.close()
 raise RuntimeError('Cannot resolve '+row['name'])
def fetch(row):
 name=row['name'];size=row['size'];dest=root/name
 if dest.exists():
  if dest.stat().st_size!=size: raise RuntimeError('Existing size mismatch: '+name)
  log('COMPLETE '+name);return
 nested=root/'WenHai'/name
 if nested.exists() and nested.stat().st_size==size:
  nested.rename(dest);log('COMPLETE '+name);return
 partial=root/(name+'.download')
 state=root/(name+'.download.json')
 if state.exists():
  done=json.loads(state.read_text());prefix=done['prefix']
 else:
  candidates=list(root.glob(name+'*.part'))+list((root/'WenHai').glob(name+'*.part'))
  prefix=0
  if candidates:
   src=max(candidates,key=lambda p:p.stat().st_size)
   prefix=src.stat().st_size;src.rename(partial)
  else: partial.touch()
  done={'prefix':prefix,'segments':[]};state.write_text(json.dumps(done))
 session,url=resolve(row)
 state_lock=threading.Lock();fd=os.open(partial,os.O_WRONLY)
 def segment(start,end):
  if start in done['segments']: return
  for attempt in range(5):
   try:
    with requests.get(url,headers={'Range':f'bytes={start}-{end}'},cookies=session.cookies,stream=True,timeout=(20,60)) as r:
     r.raise_for_status()
     if r.status_code!=206 or r.headers.get('Content-Range')!=f'bytes {start}-{end}/{size}':
      raise RuntimeError('Range response mismatch: '+str(r.status_code)+' '+str(r.headers.get('Content-Range')))
     pos=start
     for chunk in r.iter_content(1024*1024):
      if pos+len(chunk)>end+1: raise RuntimeError('Range overflow')
      view=memoryview(chunk)
      while view:
       n=os.pwrite(fd,view,pos);pos+=n;view=view[n:]
     if pos!=end+1: raise RuntimeError('Truncated range')
    with state_lock:
     done['segments'].append(start)
     tmp=state.with_suffix('.tmp');tmp.write_text(json.dumps(done));tmp.replace(state)
     completed=prefix+sum(min(64*1024*1024,size-x) for x in done['segments'])
     log(f'{name}: {completed/size:.0%} ({completed/1e9:.2f}/{size/1e9:.2f} GB)')
    return
   except Exception as e:
    log(f'Retry {name} segment {start}: {type(e).__name__}: {e}')
    if attempt==4: raise
    time.sleep(2*(attempt+1))
 try:
  with ThreadPoolExecutor(max_workers=3) as pool:
   futures=[pool.submit(segment,x,min(x+64*1024*1024-1,size-1)) for x in range(prefix,size,64*1024*1024)]
   for f in as_completed(futures):f.result()
  os.fsync(fd)
 finally: os.close(fd);session.close()
 if partial.stat().st_size!=size: raise RuntimeError('Final size mismatch')
 partial.replace(dest);state.unlink();log('COMPLETE '+name)
rows=[r for r in manifest if r['name'] not in ('inference.py','Readme.md')]
rows.sort(key=lambda r: 0 if r['name']=='WenHai_env.tgz' else 1)
with ThreadPoolExecutor(max_workers=3) as pool:
 futures=[pool.submit(fetch,r) for r in rows]
 for f in as_completed(futures):f.result()
log('ALL NINE FILES COMPLETE')
