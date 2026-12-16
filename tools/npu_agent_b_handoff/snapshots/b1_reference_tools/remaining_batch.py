"""Exactly the three unrun original nodes; first completed PASS is excluded."""
from basic_batch import ROUTINE_NEOXFALSE_PARTIAL32_LAYOUT_NODES, node_status
NODES=tuple(ROUTINE_NEOXFALSE_PARTIAL32_LAYOUT_NODES[1:])
assert len(NODES)==3 and len(set(NODES))==3

def continuation_decision(test,receipt,outer,node,config,session_clean,stderr):
    import basic_batch as base
    return base.continuation_decision(test,receipt,outer,node,config,session_clean,stderr)
