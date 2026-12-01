"""Local LabelAudit application and JSON endpoints."""
import argparse
from collections import OrderedDict
import csv
from hashlib import sha256
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from io import StringIO
import json
import os
from threading import Lock
from urllib.parse import urlsplit
from urllib.request import Request,urlopen

# Small matrix operations are faster with one BLAS thread on typical demo laptops.
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
import numpy as np
from engine import ROOT,make_case,sample_data,benchmark
from prepare import embed
from lab import budget_lab, preview

HEADER = ["label",*(f"p{i}" for i in range(64))]
MODEL = os.getenv("LABELAUDIT_OLLAMA_MODEL","").strip()


def load_csv(data):
    reader=csv.reader(StringIO(data.decode("utf-8-sig")))
    if next(reader,None)!=HEADER:
        raise ValueError("CSV header must be label,p0,p1,…,p63. Download the sample CSV.")
    rows=[]
    for row in reader:
        if not row:
            continue
        if len(row)!=65 or len(rows)==2500:
            raise ValueError("Expected 65 columns and at most 2,500 samples.")
        vals=list(map(int,row))
        if not 0<=vals[0]<=9 or any(not 0<=v<=16 for v in vals[1:]):
            raise ValueError("Labels must be 0–9 and each pixel must be 0–16.")
        rows.append(vals)
    if len(rows)<50 or len({r[0] for r in rows})<2:
        raise ValueError("Provide at least 50 samples and two observed classes.")
    a=np.array(rows,dtype="uint8")
    return a[:,1:],a[:,0]


def decisions(body,size):
    if not isinstance(body,dict):
        raise ValueError("Expected review decisions keyed by sample ID.")
    parsed={}
    for key,value in body.items():
        if not key.isdecimal() or not 0<=int(key)<size:
            raise ValueError("Unknown sample ID.")
        if value not in ("keep","exclude") and (type(value) is not int or not 0<=value<=9):
            raise ValueError("Choose keep, exclude, or a digit from 0 to 9.")
        parsed[int(key)]=value
    return parsed


def csv_bytes(case, edits, changes=False):
    out=StringIO()
    writer=csv.writer(out)
    writer.writerow(["sample_id","original_label","decision"] if changes else HEADER)
    for i,(label,pixels) in enumerate(zip(case.y,case.x)):
        value=edits.get(i)
        if changes:
            if value is not None:
                writer.writerow([i,int(label),value])
        elif value!="exclude":
            writer.writerow([value if isinstance(value,int) else int(label),*pixels.tolist()])
    return out.getvalue().encode("utf-8")


def summary(case, edits):
    metrics=benchmark(case,edits)
    text={"samples":len(case.y),"flags":case.info["flagged"],
          "exact_duplicate_groups":case.info["exact_groups"],"near_duplicate_pairs":case.info["near_pairs"],
          "review_decisions":len(edits),"excluded":sum(v=="exclude" for v in edits.values()),
          "corrected":sum(type(v) is int and v!=int(case.y[i]) for i,v in edits.items()),
          "test":{k:v for k,v in metrics.items() if k!="results"}}
    if metrics.get("results"):
        text["test"]["results"]=[{k:v for k,v in row.items() if k!="confusion"} for row in metrics["results"]]
    return text


def draft(facts):
    if not MODEL:
        return {"text":"Set LABELAUDIT_OLLAMA_MODEL to enable optional local drafting.","generated":False}
    prompt=("Summarize this label audit for a data-quality reviewer. Use only the supplied "
            "counts and measured results. Do not infer individual label correctness or claim "
            "that an accuracy change is guaranteed. Use at most four sentences.\n"+json.dumps(facts))
    call=Request("http://127.0.0.1:11434/api/generate",data=json.dumps(
        {"model":MODEL,"stream":False,"prompt":prompt,"options":{"temperature":.2,"num_predict":200}}).encode(),
        headers={"Content-Type":"application/json"})
    try:
        with urlopen(call,timeout=40) as response:
            result=json.load(response)["response"].strip()
        if result:
            return {"text":result[:2500],"generated":True}
    except (OSError,ValueError,AttributeError,TypeError,KeyError):
        pass
    return {"text":"Local model unavailable. Measured results and exports are still available.","generated":False}


class Handler(BaseHTTPRequestHandler):
    def reply(self,code,mime,body,filename=None):
        self.send_response(code)
        self.send_header("Content-Type",mime)
        self.send_header("Content-Length",str(len(body)))
        self.send_header("Cache-Control","no-store")
        self.send_header("X-Content-Type-Options","nosniff")
        if filename:
            self.send_header("Content-Disposition",f'attachment; filename="{filename}"')
        self.end_headers()
        self.wfile.write(body)

    def json(self,code,value):
        self.reply(code,"application/json; charset=utf-8",json.dumps(value).encode())

    def case(self,key):
        with self.server.lock:
            return self.server.cases.get(key)

    def do_GET(self):
        path=urlsplit(self.path).path
        static={"/":("index.html","text/html"),"/style.css":("style.css","text/css"),
                "/app.js":("app.js","text/javascript")}
        if path in static:
            name,mime=static[path]
            self.reply(200,mime+"; charset=utf-8",(ROOT/"web"/name).read_bytes())
            return
        if path=="/healthz":
            self.json(200,{"status":"ok"})
            return
        if path=="/api/lab":
            with self.server.lab_lock:
                if self.server.lab is None:
                    self.server.lab = budget_lab(self.server.parameters)
                result = self.server.lab
            self.json(200,result)
            return
        if path=="/api/demo":
            case=self.case("demo")
            self.json(200,{"id":"demo","rows":case.rows,"info":case.info,
                           "demo_only":self.server.demo_only,
                           "features":case.features.tolist()})
            return
        if path=="/api/template":
            self.reply(200,"text/csv; charset=utf-8",csv_bytes(self.case("demo"),{}),"LabelAudit-sample.csv")
            return
        parts=path.strip("/").split("/")
        if len(parts)==4 and parts[:2]==["api","evidence"]:
            case=self.case(parts[2])
            ids=parts[3].split(",")
            if case and 1<=len(ids)<=8 and all(i.isdecimal() and 0<=int(i)<len(case.y) for i in ids):
                self.json(200,{i:{"pixels":case.x[int(i)].tolist(),"label":int(case.y[int(i)])} for i in ids})
                return
        self.json(404,{"error":"This dataset or result is unavailable."})

    def do_POST(self):
        path=urlsplit(self.path).path
        parts=path.strip("/").split("/")
        if self.server.demo_only and (path=="/api/import" or parts[:2]==["api","draft"]):
            self.json(403,{"error":"This hosted demo uses the bundled dataset. Run locally for imports and Ollama."})
            return
        try:
            length=int(self.headers.get("Content-Length","0"))
            limit=1_000_000 if path=="/api/import" else 160_000
            if not 0<length<=limit:
                raise ValueError("Request exceeds the supported size or is empty.")
            if path=="/api/import":
                content=self.rfile.read(length)
                key=sha256(content).hexdigest()[:32]
                case=self.case(key)
                if case is None:
                    x,y=load_csv(content)
                    case=make_case(x,y,self.server.parameters)
                    with self.server.lock:
                        self.server.cases[key]=case
                        if len(self.server.cases)>4:
                            oldest=next(k for k in self.server.cases if k!="demo")
                            self.server.cases.pop(oldest)
                self.json(200,{"id":key,"rows":case.rows,"info":case.info,
                               "features":case.features.tolist()})
                return
            if len(parts)!=3 or parts[0]!="api" or parts[1] not in ("benchmark","dataset","log","draft","preview"):
                self.json(404,{"error":"Endpoint unavailable."})
                return
            case=self.case(parts[2])
            if case is None:
                self.json(404,{"error":"Dataset expired. Import it again."})
                return
            body=json.loads(self.rfile.read(length))
            if parts[1]=="preview":
                if not isinstance(body,dict) or type(body.get("id")) is not int:
                    raise ValueError("Select a sample to preview.")
                index, label = body["id"], body.get("label")
                if not 0 <= index < len(case.y) or type(label) is not int or not 0 <= label <= 9:
                    raise ValueError("Invalid sample or label.")
                self.json(200,preview(case,decisions(body.get("edits"),len(case.y)),index,label))
                return
            edits=decisions(body,len(case.y))
            if parts[1]=="benchmark":
                self.json(200,benchmark(case,edits))
            elif parts[1]=="draft":
                self.json(200,draft(summary(case,edits)))
            else:
                is_log=parts[1]=="log"
                name="LabelAudit-review-log.csv" if is_log else "LabelAudit-reviewed.csv"
                self.reply(200,"text/csv; charset=utf-8",csv_bytes(case,edits,is_log),name)
        except (ValueError,UnicodeError,TypeError) as error:
            self.json(400,{"error":str(error) or "Invalid input."})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host",default="127.0.0.1")
    parser.add_argument("--port",type=int,default=os.getenv("PORT","8790"))
    parser.add_argument("--demo-only",action="store_true",help="Serve the bundled dataset only.")
    args=parser.parse_args()
    with np.load(ROOT/"assets/cnn.npz") as data:
        parameters=dict(data)
    with np.load(ROOT/"assets/dataset.npz") as data:
        x,y,truth=sample_data(data["pool"])
        official=data["test"]
        test=embed(official[:,:-1].astype("float32")/16,parameters),official[:,-1]
    demo=make_case(x,y,parameters,truth,test)
    with ThreadingHTTPServer((args.host,args.port),Handler) as server:
        server.demo_only=args.demo_only
        server.lock=Lock()
        server.lab_lock=Lock()
        server.parameters=parameters
        server.lab=None
        server.cases=OrderedDict(demo=demo)
        print(f"LabelAudit at http://{args.host}:{server.server_port}/",flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__=="__main__":
    main()
