CuMem CPU backup reuse (Pika-H3-Flex TP1 CPU memory fix)

The host allocator's power-of-two rounding wastes CPU memory. Disabling large
block caching fixes the footprint but makes each sleep/wake reallocate and pin
hundreds of GiB. This patch keeps one buffer per live CuMem allocation, refreshes
it on every sleep, and releases it on discard or allocation deletion.
is_asleep still gates restore; awake buffers must not be treated as current weights.

Apply to an idle/copy of the validated runtime, before launching any workers:
  bash apply_patch.sh /path/to/runtime/bin/python
The installer checks source SHA256, is idempotent and refuses unknown versions.
Retain the existing vllm_omni asleep-free callback patch.

Before importing Torch / starting Ray, retain BOTH settings:
  export PYTORCH_ALLOC_CONF=pinned_max_round_threshold_mb:16,pinned_max_cached_size_mb:16
The patch owns buffers while their allocations live, so uncached host allocation
happens once, not every step. Do not use exact-sized Torch cache alone: its
size-bin reuse failed CUDA memcpy in the prior test.

8-GPU checks on the patched runtime:
  EXPECT_REUSE=1 AUDIT_OUT=/tmp/cumem-small python -m torch.distributed.run --standalone --nproc_per_node=8 benchmark_cumem_sleep_wake.py
  EXPECT_REUSE=1 SIZES_MB=119419 CYCLES=12 AUDIT_OUT=/tmp/cumem-full python -m torch.distributed.run --standalone --nproc_per_node=8 benchmark_cumem_sleep_wake.py
  AUDIT_OUT=/tmp/cumem-lifecycle python -m torch.distributed.run --standalone --nproc_per_node=8 test_cumem_lifecycle.py
SIZES_MB is MiB; 119419 MiB approximates the measured 116.62 GiB H3 backup.
The full-sized test is an allocation/copy workload, not a full H3 RL iteration.
Use the identical benchmark without the patch and allocator flags for the default
cached reference. Exclude cycle0 for steady-state comparisons; record cold cost.

No training objective, timesteps, rewards, optimizer, or tensor precision changes.
The already stopped 32-GPU training is not automatically restarted by this fix.
Full multi-node RL throughput and memory headroom still require validation.
