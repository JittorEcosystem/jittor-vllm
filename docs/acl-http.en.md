# Explicit ACL HTTP/AsyncMP candidate

This experimental launcher uses the original vLLM 0.29 AsyncLLM, AsyncMP EngineCore, uni Worker and HTTP server. Model loading, both formal sampler warmups and request sampling remain intact. It replaces no Engine methods. Admission is limited to the existing BF16 OPT-125m/basic single-device eager model contract. Synchronous model scheduling and asynchronous frontend/EngineCore communication are distinct.

Explicitly select JITTOR_VLLM_ACL_HTTP=1, JITTOR_VLLM_ACL_GREEDY_ENGINE=1, JITTOR_VLLM_ACL_BASIC_ENGINE=1, JITTOR_VLLM_EXPERIMENTAL_ENGINE=1, JT_BACKEND=acl, JITTOR_VLLM_PLATFORM=acl, VLLM_USE_V2_MODEL_RUNNER=0, VLLM_ENABLE_V1_MULTIPROCESSING=1, and VLLM_WORKER_MULTIPROC_METHOD=spawn. The scheduler must allocate one actual physical device and its visibility. The separate private RNG profile is not admitted.

Launch with jittor-vllm serve --experimental --attention-backend FLASH_ATTN --model <original-model-asset>. This uses the original public parser and server, with no substitute outputs. The actual child must report kernel PID/start_ticks/UID, parent/session identity, current binary/stamp provenance, SDK mapping, real parameter residency and zero fallback. Parent checks cannot attest for a child. Exceptions propagate and the original vLLM context owns shutdown.

Host evidence is distinct from NPU acceptance. CPU loopback/IPC and original CLI parsing do not establish generation, streaming or any complete Support PASS. Assets, tokenizer, outputs, concurrent/cancelled requests and natural exit require independent original-workflow acceptance. Non-ACL execution retains the existing implementation.

The launcher scopes offline mode and the child shim before the first HF import, retaining AsyncMP=1, and restores the environment on exit. A preloaded online HF policy requires a fresh process or HF_HUB_OFFLINE=1 before its first import. The existing pinned OPT HF snapshot identity check remains in force; arbitrary directories are not accepted as that model.
