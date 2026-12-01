"""Acceptance checks for the audited dataset and the local HTTP workflow."""
from collections import defaultdict
import csv
from io import BytesIO, StringIO
import json
import subprocess
import sys
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request,urlopen

import app
import numpy as np


def main():
    with np.load(app.ROOT/"assets/dataset.npz") as data:
        test_keys={row[:-1].tobytes() for row in data["test"]}
        assert not any(row[:-1].tobytes() in test_keys for row in data["pool"])
    child=subprocess.Popen([sys.executable,str(app.ROOT/"app.py"),"--port","0"],
                           stdout=subprocess.PIPE,text=True)
    try:
        root=child.stdout.readline().strip().split()[-1].rstrip("/")
        def call(path,body=None):
            with urlopen(Request(root+path,data=body),timeout=15) as response:
                return response.read()
        def json_call(path,body=None):
            return json.loads(call(path,body))
        assert b"Dataset review" in call("/")
        demo=json_call("/api/demo")
        info=demo["info"]
        assert info["size"]==1860 and info["known_errors"]==235 and info["exact_groups"]==30
        assert info["precision50"]>.9 and info["average_precision"]>info["baseline_average_precision"]
        top=demo["rows"][0]
        assert "conflict" in top["flags"][0]
        pair=json_call(f"/api/evidence/demo/{top['id']},{top['peer']}")
        assert pair[str(top["id"])]["label"]!=pair[str(top["peer"])]["label"]
        folds={row["id"]:row["fold"] for row in demo["rows"]}
        for row in demo["rows"]:
            if row["peer"]>=0:
                assert folds[row["id"]]==folds[row["peer"]]
        edits={str(row["id"]):row["suggest"] for row in demo["rows"][:50]}
        result=json_call("/api/benchmark/demo",json.dumps(edits).encode())
        assert result["test_rows"]==1797 and result["applied"]>=45
        assert all(sum(map(sum,r["confusion"]))==1797 for r in result["results"])
        print("Audit",info)
        print("Top-50 suggestion experiment",[r["accuracy"] for r in result["results"]],result["applied"])
        keep_id=top["id"]
        exclude_id=top["peer"]
        body=json.dumps({str(keep_id):top["suggest"],str(exclude_id):"exclude"}).encode()
        records=list(csv.reader(StringIO(call("/api/dataset/demo",body).decode())))
        assert len(records)==1860 and records[0]==app.HEADER
        adjusted_index=keep_id+1-int(exclude_id<keep_id)
        assert int(records[adjusted_index][0])==top["suggest"]
        log=list(csv.DictReader(StringIO(call("/api/log/demo",body).decode())))
        assert {v["decision"] for v in log}=={str(top["suggest"]),"exclude"}
        template=call("/api/template")
        case=json_call("/api/import",template)
        assert case["info"]["size"]==1860 and "precision50" not in case["info"]
        assert json_call("/api/import",template)["id"]==case["id"]
        assert not json_call("/api/benchmark/"+case["id"],b"{}")["test_available"]
        for path,invalid in [("/api/import",b"bad"),("/api/benchmark/demo",b'{"99999":"keep"}')]:
            try:
                call(path,invalid)
                raise AssertionError("Invalid request accepted")
            except HTTPError as error:
                assert error.code==400
        with patch.object(app,"MODEL","test"),patch.object(app,"urlopen",
                return_value=BytesIO(b'{"response":"Review both versions of the results."}')) as mock:
            assert app.draft({"samples":1860})["generated"]
            assert "1860" in json.loads(mock.call_args.args[0].data)["prompt"]
        print("PASS: dataset separation, group folds, evidence, correction, CSV import/export and benchmark.")
    finally:
        child.terminate()
        child.wait(timeout=10)


if __name__=="__main__":
    main()
