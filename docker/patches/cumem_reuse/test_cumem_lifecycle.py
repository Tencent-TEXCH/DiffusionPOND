import gc, importlib.util, json, os, sys, time
from pathlib import Path
import torch
import vllm_omni.patch
from vllm.device_allocator.cumem import CuMemAllocator
rank = int(os.environ.get('LOCAL_RANK', '0'))
torch.cuda.set_device(rank)
a = CuMemAllocator.get_instance()

with a.use_memory_pool('weights'):
    w = torch.full((257*1024**2,), 7, device='cuda', dtype=torch.uint8)
with a.use_memory_pool('other'):
    aux = torch.full((19*1024**2,), 9, device='cuda', dtype=torch.uint8)
torch.cuda.synchronize()
a.sleep(('weights','other'))
a.wake_up(['weights'])
assert torch.all(w == 7).item()
assert any(d.is_asleep for d in a.pointer_to_data.values() if d.tag == 'other')
a.wake_up(['other'])
assert torch.all(aux == 9).item()
w.fill_(11); torch.cuda.synchronize()
a.sleep(('weights',))
assert all(d.cpu_backup_tensor is None for d in a.pointer_to_data.values() if d.tag == 'other')
a.wake_up()
assert torch.all(w == 11).item()
# An explicit discard must never restore an old snapshot.
a.discard('weights')
assert all(d.cpu_backup_tensor is None for d in a.pointer_to_data.values() if d.tag == 'weights')
a.wake_up(['weights'])
w.fill_(13);torch.cuda.synchronize();a.sleep(('weights',));a.wake_up()
assert torch.all(w == 13).item()
# Free while asleep exercises the existing CUDA free-callback safety patch.
a.sleep(('weights',));del w,aux;gc.collect();torch.cuda.empty_cache();a.release_pools();gc.collect()
assert not a.pointer_to_data
print(json.dumps(dict(rank=rank,lifecycle_parity=True)),flush=True)
p=Path(os.environ['AUDIT_OUT']);p.mkdir(exist_ok=True,parents=True)
(p/f'rank{rank}.json').write_text(json.dumps(dict(rank=rank,lifecycle_parity=True)))
