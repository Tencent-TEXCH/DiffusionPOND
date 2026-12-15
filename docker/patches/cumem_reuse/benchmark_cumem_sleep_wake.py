import gc, json, os, time
from pathlib import Path
import torch
import vllm_omni.patch
from vllm.device_allocator.cumem import CuMemAllocator
rank = int(os.environ.get('LOCAL_RANK', '0'))
torch.cuda.set_device(rank)
torch.distributed.init_process_group('gloo')
a = CuMemAllocator.get_instance()
sizes = [int(s) for s in os.environ.get('SIZES_MB','257,513,769').split(',')]
cycles = int(os.environ.get('CYCLES','12'))
with a.use_memory_pool('weights'):
    weights = [torch.full((mb*1024**2,), i+1, device='cuda', dtype=torch.uint8) for i,mb in enumerate(sizes)]
torch.cuda.synchronize()
rows=[]
def snapshot(phase, cycle, seconds):
    h = torch.cuda.memory.host_memory_stats()
    rows.append(dict(phase=phase, cycle=cycle, seconds=seconds,
        allocated=h.get('allocated_bytes.current',0),active=h.get('active_bytes.current',0),
        retained=sum(d.cpu_backup_tensor.numel() for d in a.pointer_to_data.values() if d.cpu_backup_tensor is not None),
        rss=__import__('psutil').Process().memory_info().rss))
def verify(t, value):
    # Bounded temporary memory even for a full H3-sized allocation.
    for chunk in t.split(16*1024**2):
        assert torch.all(chunk == value).item()
for cycle in range(cycles):
    for i,w in enumerate(weights):
        w.fill_((cycle+i+1)%251)
    torch.cuda.synchronize()
    torch.distributed.barrier()
    start=time.monotonic(); a.sleep(('weights',)); snapshot('sleep',cycle,time.monotonic()-start)
    torch.distributed.barrier()
    start=time.monotonic(); a.wake_up(['weights']); torch.cuda.synchronize(); snapshot('wake',cycle,time.monotonic()-start)
    torch.distributed.barrier()
    for i,w in enumerate(weights): verify(w,(cycle+i+1)%251)
    if os.environ.get('EXPECT_REUSE') == '1':
        assert all(d.cpu_backup_tensor is not None for d in a.pointer_to_data.values())
        assert rows[-1]['active'] == rows[-2]['active']
    print(json.dumps(dict(rank=rank,cycle=cycle,sleep=rows[-2]['seconds'],wake=rows[-1]['seconds'],rss=rows[-1]['rss'])),flush=True)
# Do not let early ranks free a large CUDA host allocation during others' timings.
torch.distributed.barrier()
# Free mapped tensors and check ownership release.
del w,weights; gc.collect(); torch.cuda.empty_cache(); a.release_pools(); gc.collect()
assert not a.pointer_to_data
snapshot('released',cycles,0)
out=dict(rank=rank,reuse=os.environ.get('EXPECT_REUSE'),config=os.environ.get('PYTORCH_ALLOC_CONF'),sizes_mb=sizes,cycles=cycles,parity=True,rows=rows)
p=Path(os.environ['AUDIT_OUT']);p.mkdir(exist_ok=True,parents=True)
(p/f'rank{rank}.json').write_text(json.dumps(out,indent=2))

torch.distributed.destroy_process_group()
