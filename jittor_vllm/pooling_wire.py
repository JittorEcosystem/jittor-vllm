"""Plain shape metadata at the pinned vLLM pooling bytes wire boundary."""
from functools import wraps

from jittor.compat.transaction import set_attr

from ._guards import require_source_contract

_ENCODE_SHA256 = 'a78768a65034a7b1b9a200a1d118dfb5052e740a57c39c56c05fced84a76f4b7'
_MARKER = '_jittor_plain_pooling_wire_shape'


def patch_pooling_wire_shape(module):
    if getattr(module, _MARKER, False):
        return False
    original = module.encode_pooling_bytes
    require_source_contract(
        original,
        ('pooling_outputs', 'embed_dtype', 'endianness'),
        _ENCODE_SHA256,
        'vLLM pooling bytes encoder',
    )

    @wraps(original)
    def encode_pooling_bytes(pooling_outputs, embed_dtype, endianness):
        body, items = original(pooling_outputs, embed_dtype, endianness)
        # The pinned helper creates fresh metadata dictionaries. Normalize only
        # their wire shapes; do not cast tensors or change the encoded payload.
        for item in items:
            item['shape'] = tuple(int(extent) for extent in item['shape'])
        return body, items

    set_attr(module, 'encode_pooling_bytes', encode_pooling_bytes)
    set_attr(module, _MARKER, True)
    return True


PATCHES = {'vllm.entrypoints.pooling.utils': patch_pooling_wire_shape}
