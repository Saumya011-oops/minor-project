"""Download CCMT Raw Data/Tomato from Mendeley (doi:10.17632/bwh3zbpkpv.1) with SHA-256 checks.
Usage: python src/00_download_ccmt.py data/ccmt_tomato   [--list]
The public API caps listings at 1000 files; we page with $start/$limit."""
import json, hashlib, sys, urllib.request, concurrent.futures as cf
from pathlib import Path
OUT = Path(sys.argv[1])
FOLDERS = {"healthy":"aa41f1e8-8303-4e3a-8fb6-61828fd133a7","leaf blight":"0d6b83ec-62b7-4dd2-86a9-17fdef0b83e7",
 "leaf curl":"03ac0d50-4313-47f2-9afb-4bf3166f7fa1","septoria leaf spot":"558d9ee5-c2f2-4dd1-9240-12d45a0532d7",
 "verticulium wilt":"3f6a4437-0e7a-4047-978f-78c313b0b900"}
UA={"User-Agent":"Mozilla/5.0"}
def op(u,**k): return urllib.request.urlopen(urllib.request.Request(u,headers=UA),**k)
API="https://data.mendeley.com/public-api/datasets/bwh3zbpkpv/files?folder_id={}&version=1"
jobs=[]; manifest={}
for cls,fid in FOLDERS.items():
    files=[]
    while True:
        page=json.load(op(API.format(fid)+"&%24start="+str(len(files))+"&%24limit=1000"))
        files+=page
        if len(page)<1000: break
    manifest[cls]={"n":len(files),"bytes":sum(f["size"] for f in files)}
    for f in files:
        name=Path(f["filename"]).name
        if not name.lower().endswith((".jpg",".jpeg",".png")): continue
        jobs.append((cls,name,f["content_details"]["download_url"],f["content_details"]["sha256_hash"]))
print(json.dumps(manifest,indent=1), "total MB", sum(m["bytes"] for m in manifest.values())/1e6, flush=True)
if "--list" in sys.argv: sys.exit()
def get(j):
    cls,name,url,sha=j; p=OUT/cls/name; p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists() and hashlib.sha256(p.read_bytes()).hexdigest()==sha: return "skip"
    for _ in range(3):
        try:
            b=op(url,timeout=60).read()
            if hashlib.sha256(b).hexdigest()==sha: p.write_bytes(b); return "ok"
        except Exception: pass
    return "fail:"+cls+"/"+name
with cf.ThreadPoolExecutor(16) as ex:
    res=list(ex.map(get,jobs))
fails=[r for r in res if r.startswith("fail")]
print("ok",res.count("ok"),"skip",res.count("skip"),"fail",len(fails)); print(fails[:20])
json.dump(manifest,open(OUT/"_mendeley_manifest.json","w"),indent=1)
