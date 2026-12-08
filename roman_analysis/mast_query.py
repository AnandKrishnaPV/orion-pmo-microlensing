"""Query MAST for Roman WFI observations around the Trapezium and list their products."""
import json, sys, urllib.parse, urllib.request
API = "https://mast.stsci.edu/api/v0/invoke"

def mast(req):
    data = urllib.parse.urlencode({"request": json.dumps(req)}).encode()
    r = urllib.request.Request(API, data=data, headers={"User-Agent": "mast-query-script"})
    return json.load(urllib.request.urlopen(r, timeout=300))

obs = mast({"service": "Mast.Caom.Filtered.Position", "format": "json", "pagesize": 5000,
            "params": {"columns": "*", "filters": [{"paramName": "obs_collection", "values": ["ROMAN"]}],
                       "position": "83.8186, -5.3897, 0.6"}})
rows = obs["data"]
print("observations:", len(rows))
from collections import Counter
print(Counter((r["proposal_id"], r["filters"], r["calib_level"], r.get("dataRights")) for r in rows).most_common(30))
json.dump(rows, open(sys.argv[1], "w"))
