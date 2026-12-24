import os, time, types, torch, torch_npu, torch.distributed as dist

# Minimal mock for sglang parallel_state get_attn_tp_group()
import sglang.srt.distributed.parallel_state as ps
from sglang.srt.mem_cache.pool_host.mla import MLATokenToKVPoolHost
from sglang.srt.mem_cache.l2_transfer import L2Transfer, L2TransferEngine

class _FakeDevicePool:
    def __init__(self, layers, pages, page_size, k_dim, v_dim, idx_dim, device):
        self.layer_num = layers
        self.size = (pages - 1) * page_size
        self.page_size = page_size
        self.store_dtype = torch.bfloat16
        self.kv_lora_rank = k_dim
        self.qk_rope_head_dim = v_dim
        self.index_head_dim = idx_dim
        self.device = "npu"
        self.start_layer = 0
        self.end_layer = layers
        self.layer_shard_enabled = False
        self.k_buffer = torch.zeros((layers, pages, page_size, 1, k_dim), dtype=torch.bfloat16, device=device)
        self.v_buffer = torch.zeros((layers, pages, page_size, 1, v_dim), dtype=torch.bfloat16, device=device)
        self.index_k_buffer = torch.zeros((layers, pages, page_size, 1, idx_dim), dtype=torch.bfloat16, device=device)

def main():
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.npu.set_device(local_rank)
    dist.init_process_group(backend="hccl")
    device = f"npu:{local_rank}"

    # Create a dedicated main TP group (simulating SGLang compute stream tp_group)
    main_tp_pg = dist.new_group(ranks=list(range(world_size)), backend="hccl")
    fake_attn_tp = types.SimpleNamespace(
        world_size=world_size,
        rank_in_group=rank,
        rank=rank,
        ranks=list(range(world_size)),
        device_group=main_tp_pg,
    )
    ps.get_attn_tp_group = lambda: fake_attn_tp

    layers, pool_pages, page_size = 78, 300, 128
    k_dim, v_dim, idx_dim = 512, 64, 128
    n_pages = 256  # 32K tokens

    dev_pool = _FakeDevicePool(layers, pool_pages, page_size, k_dim, v_dim, idx_dim, device)
    mem_before_host = torch.npu.memory_allocated(local_rank)

    host_pool = MLATokenToKVPoolHost(
        device_pool=dev_pool,
        host_to_device_ratio=1.0,
        host_size=0,
        page_size=page_size,
        layout="page_first_kv_split",
        pin_memory=True,
        device="cpu",
    )

    assert host_pool._mla_tp_dedup is True, f"rank {rank}: dedup not enabled!"
    host_nbytes = host_pool.k_buffer.nbytes + host_pool.v_buffer.nbytes + host_pool.index_k_buffer.nbytes
    if rank == 0:
        assert host_nbytes > 3_000_000_000, f"rank 0 expected >3GB, got {host_nbytes}"
    else:
        assert host_nbytes == 0, f"rank {rank} expected 0B host buffer, got {host_nbytes}"

    # Deterministic page pattern written into dev_pool on ALL ranks, then backed up to host via D2H
    g = torch.Generator().manual_seed(123)
    host_page_ids = torch.randperm(pool_pages, generator=g)[:n_pages]
    dev_page_ids = torch.randperm(pool_pages, generator=g)[:n_pages]
    offsets = torch.arange(page_size, dtype=torch.int64)
    host_indices = (host_page_ids[:, None] * page_size + offsets[None, :]).reshape(-1).contiguous()
    dev_indices = (dev_page_ids[:, None] * page_size + offsets[None, :]).reshape(-1).contiguous()
    dev_page_ids_npu = dev_page_ids.to(device)

    # Populate dev_pool identically on all ranks
    p_vals = torch.arange(pool_pages, dtype=torch.bfloat16, device=device).view(1, pool_pages, 1, 1, 1)
    l_vals = (torch.arange(layers, dtype=torch.bfloat16, device=device) * 0.01).view(layers, 1, 1, 1, 1)
    dev_pool.k_buffer.copy_((p_vals + l_vals).expand_as(dev_pool.k_buffer))
    dev_pool.v_buffer.copy_((p_vals * 2.0 + l_vals).expand_as(dev_pool.v_buffer))
    dev_pool.index_k_buffer.copy_((p_vals * 3.0 + l_vals).expand_as(dev_pool.index_k_buffer))
    ref_k = dev_pool.k_buffer[:, dev_page_ids_npu].clone()
    ref_v = dev_pool.v_buffer[:, dev_page_ids_npu].clone()
    ref_idx = dev_pool.index_k_buffer[:, dev_page_ids_npu].clone()

    engine = L2TransferEngine(io_backend="kernel_ascend")
    xfer = [L2Transfer(host_pool=host_pool, device_pool=dev_pool, host_indices=host_indices, device_indices=dev_indices)]

    # 1. D2H backup via L2TransferEngine
    torch.npu.synchronize(); dist.barrier()
    t0 = time.monotonic()
    c_d2h = engine.submit_device_to_host(xfer)
    c_d2h.finish_event.synchronize()
    dist.barrier()
    d2h_ms = (time.monotonic() - t0) * 1000.0

    # 2. Wipe device buffers, then run CONCURRENT default-stream main_tp AllReduce + host_to_device_stream H2D broadcast!
    ar_buf = torch.ones((1024, 1024), dtype=torch.bfloat16, device=device)
    h2d_times = []
    for it in range(5):
        dev_pool.k_buffer.zero_(); dev_pool.v_buffer.zero_(); dev_pool.index_k_buffer.zero_()
        torch.npu.synchronize(); dist.barrier()
        t0 = time.monotonic()
        c_h2d = engine.submit_host_to_device(xfer, layer_num=layers)
        # Concurrently fire 10 AllReduces on default stream using main_tp_pg!
        for _ in range(10):
            dist.all_reduce(ar_buf, group=main_tp_pg)
        c_h2d.finish_event.synchronize()
        torch.npu.synchronize(); dist.barrier()
        h2d_times.append((time.monotonic() - t0) * 1000.0)

        ok = (torch.equal(dev_pool.k_buffer[:, dev_page_ids_npu], ref_k) and
              torch.equal(dev_pool.v_buffer[:, dev_page_ids_npu], ref_v) and
              torch.equal(dev_pool.index_k_buffer[:, dev_page_ids_npu], ref_idx))
        ok_t = torch.tensor([1 if ok else 0], dtype=torch.int32, device=device)
        dist.all_reduce(ok_t, op=dist.ReduceOp.MIN, group=main_tp_pg)
        assert ok_t.item() == 1, f"Byte-exact check FAILED at iter {it}!"

    mem_after_staging = torch.npu.memory_allocated(local_rank)
    staging_mb = (mem_after_staging - mem_before_host) / 1e6
    if rank == 0:
        print(f"PATCH_INTEGRATION_PASS world={world_size} rank0_host_GB={host_nbytes/1e9:.2f} "
              f"other_ranks_host_B=0 d2h_ms={d2h_ms:.1f} dualstream_h2d_ms={[round(x,1) for x in h2d_times]} "
              f"med_h2d_ms={sorted(h2d_times)[2]:.1f} extra_hbm_MB={staging_mb:.1f} all16_byte_exact=True", flush=True)

    dist.destroy_process_group()

if __name__ == "__main__":
    main()
