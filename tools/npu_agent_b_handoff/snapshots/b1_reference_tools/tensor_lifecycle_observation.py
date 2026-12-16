"""Prepared passive metadata only; not enabled in the three-node batch."""
def snapshot(tensor,boundary):
    row=dict(boundary=boundary,python_id=id(tensor),fields={},adds_sync=False,adds_Tensor_work=False)
    for name in ('id','is_finished','device','location','placement_backend','device_id'):
        try:
            value=getattr(tensor,name)
            if name=='location':value=value()
            if name=='device':value=str(value)
            if type(value) not in (str,int,bool,type(None)):raise TypeError('nonprimitive metadata')
            row['fields'][name]=dict(value=value,error=None)
        except Exception as error:row['fields'][name]=dict(value=None,error=dict(type=type(error).__name__,message=str(error)))
    return row
