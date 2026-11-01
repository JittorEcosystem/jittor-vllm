"""Offline generation through the unchanged vLLM 0.29 Python API.

Configure the Jittor Torch shim as documented in docs/quickstart.md first.
This example deliberately contains no adapter-specific generation wrapper.
"""
import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--prompt', default='The capital of France is')
    parser.add_argument('--max-tokens', type=int, default=12)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--max-model-len', type=int, default=128)
    parser.add_argument('--kv-cache-memory-bytes', type=int, default=134217728)
    args = parser.parse_args()
    from vllm import LLM, SamplingParams
    llm = LLM(model=args.model, dtype='float32', tensor_parallel_size=1,
              enforce_eager=True, compilation_config={'mode': 0},
              max_model_len=args.max_model_len, max_num_seqs=1,
              max_num_batched_tokens=args.max_model_len,
              kv_cache_memory_bytes=args.kv_cache_memory_bytes,
              enable_chunked_prefill=False, enable_prefix_caching=False,
              async_scheduling=False, disable_custom_all_reduce=True,
              attention_config={'backend': 'TRITON_ATTN'}, seed=args.seed)
    outputs = llm.generate([args.prompt], SamplingParams(
        temperature=0, max_tokens=args.max_tokens, seed=args.seed))
    for output in outputs:
        print(output.outputs[0].text)


if __name__ == '__main__':
    main()
