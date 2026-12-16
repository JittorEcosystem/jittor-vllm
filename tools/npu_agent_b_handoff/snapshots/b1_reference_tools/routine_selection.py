"""Exact frozen selected routine nodes; no collection or device calls."""
import json
from pathlib import Path
P=Path(__file__).resolve().parents[2]
def selected():
 v=json.loads((P/'SELECTED_NODES.json').read_text());n=v['nodes'];assert type(n)is list and 1<=len(n)<=20 and len(set(n))==len(n)
 import basic_batch
 assert all(type(x)is str and x in basic_batch.NODES and x in basic_batch.PARAMS for x in n),'unreviewed observer/selector'
 return tuple(n)
NODES=selected()
