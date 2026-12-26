"""Check shared ABI, selected callable and transaction-independent repeat calls."""
from types import SimpleNamespace

import pytest

from jittor_vllm import acl_attention_merge, attention_merge, custom_ops, version_contract


@pytest.mark.parametrize('acl', [False, True])
def test_both_backends_have_one_attention_merge_owner(monkeypatch, acl):
    monkeypatch.setattr(version_contract, 'acl_variant_selected', lambda: acl)
    monkeypatch.setattr(attention_merge, '_cuda_kernel_available', lambda: not acl)
    namespace = SimpleNamespace(_ops={})
    dispatcher = SimpleNamespace(_namespaces={'_C': namespace})

    class Library:
        def __init__(self, name, kind):
            assert (name, kind) == ('_C', 'FRAGMENT')

        def define(self, schema):
            name = schema.split('(')[0]
            assert name not in namespace._ops
            namespace._ops[name] = SimpleNamespace(schema=schema)

        def impl(self, name, fn):
            namespace._ops[name].implementation = fn

    target = SimpleNamespace(ops=dispatcher, library=SimpleNamespace(Library=Library))
    names = custom_ops.register(target)
    assert names.count('merge_attn_states') == 1
    op = namespace._ops['merge_attn_states']
    prefill_type = 'int!?' if acl else 'int?'
    assert op.schema == ('merge_attn_states(Tensor! output, Tensor!? output_lse, '
                         'Tensor prefix_output, Tensor prefix_lse, Tensor suffix_output, '
                         f'Tensor suffix_lse, {prefill_type} prefill_tokens_with_context, '
                         'Tensor? output_scale=None) -> ()')
    expected = acl_attention_merge if acl else attention_merge
    assert op.implementation is expected.merge_attn_states
    assert custom_ops.register(target) == names
    assert namespace._ops['merge_attn_states'] is op
    assert 'merge_attn_states' not in custom_ops._IMPLEMENTATIONS
