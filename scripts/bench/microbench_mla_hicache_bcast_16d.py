import os, time, torch, torch_npu, torch.distributed as dist
from sgl_kernel_npu.kvcacheio import TransferDirection, transfer_kv_dim_exchange

def main():
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.npu.set_device(local_rank)
    dist.init_process_group(backend="hccl")
    device = torch.device(f"npu:{local_rank}")

    layers = 78
    page_size = 128
    k_dim, v_dim, idx_dim = 512, 64, 128
    pool_pages = 300
    n_pages = 256  # 32,768 tokens = exact 32K AgentX request

    # Deterministic shuffled page indices (realistic Radix Cache non-contiguous pages)
    g = torch.Generator().manual_seed(42)
    host_page_ids = torch.randperm(pool_pages, generator=g)[:n_pages]
    dev_page_ids = torch.randperm(pool_pages, generator=g)[:n_pages]
    offsets = torch.arange(page_size, dtype=torch.int64)
    host_indices = (host_page_ids[:, None] * page_size + offsets[None, :]).reshape(-1).contiguous()
    dev_indices = (dev_page_ids[:, None] * page_size + offsets[None, :]).reshape(-1).contiguous()
    dev_page_ids_npu = dev_page_ids.to(device)

    # Device buffers: (layers, pool_pages, page_size, 1, D)
    dev_k = torch.zeros((layers, pool_pages, page_size, 1, k_dim), dtype=torch.bfloat16, device=device)
    dev_v = torch.zeros((layers, pool_pages, page_size, 1, v_dim), dtype=torch.bfloat16, device=device)
    dev_idx = torch.zeros((layers, pool_pages, page_size, 1, idx_dim), dtype=torch.bfloat16, device=device)

    # Host buffers: (pool_pages, layers, page_size, 1, D) pinned
    # Fill deterministic ground-truth pattern on all ranks for baseline A, and verify B1/B2 against rank0
    host_k = torch.empty((pool_pages, layers, page_size, 1, k_dim), dtype=torch.bfloat16, pin_memory=True)
    host_v = torch.empty((pool_pages, layers, page_size, 1, v_dim), dtype=torch.bfloat16, pin_memory=True)
    host_idx = torch.empty((pool_pages, layers, page_size, 1, idx_dim), dtype=torch.bfloat16, pin_memory=True)
    # Fast deterministic fill
    p_vals = torch.arange(pool_pages, dtype=torch.bfloat16).view(pool_pages, 1, 1, 1, 1)
    l_vals = (torch.arange(layers, dtype=torch.bfloat16) * 0.01).view(1, layers, 1, 1, 1)
    host_k.copy_((p_vals + l_vals).expand_as(host_k))
    host_v.copy_((p_vals * 2.0 + l_vals).expand_as(host_v))
    host_idx.copy_((p_vals * 3.0 + l_vals).expand_as(host_idx))

    bytes_per_die = n_pages * layers * page_size * (k_dim + v_dim + idx_dim) * 2
    if rank == 0:
        print(f"CONFIG world={world_size} layers={layers} pages={n_pages} ({n_pages*page_size} tok) "
              f"per_die={bytes_per_die/1e9:.3f} GB total_16d={bytes_per_die*world_size/1e9:.2f} GB", flush=True)

    # Warmup HCCL broadcast
    w = torch.ones(1024 * 1024, dtype=torch.bfloat16, device=device)
    dist.broadcast(w, src=0)
    torch.npu.synchronize()
    del w

    def sync_all():
        torch.npu.synchronize()
        dist.barrier()

    # ---------- TEST A: Upstream 16x concurrent transfer_kv_dim_exchange ----------
    def run_A_h2d():
        transfer_kv_dim_exchange(
            device_indices=dev_indices, host_indices=host_indices,
            device_k=dev_k, host_k=host_k, device_v=dev_v, host_v=host_v,
            device_index_k=dev_idx, host_index_k=host_idx,
            page_size=page_size, direction=TransferDirection.H2D,
        )

    def run_A_d2h():
        transfer_kv_dim_exchange(
            device_indices=dev_indices, host_indices=host_indices,
            device_k=dev_k, host_k=host_k, device_v=dev_v, host_v=host_v,
            device_index_k=dev_idx, host_index_k=host_idx,
            page_size=page_size, direction=TransferDirection.D2H,
        )

    # Warmup 1 iter
    sync_all()
    run_A_h2d()
    sync_all()
    ref_k = dev_k[:, dev_page_ids_npu].clone()
    ref_v = dev_v[:, dev_page_ids_npu].clone()
    ref_idx = dev_idx[:, dev_page_ids_npu].clone()

    times_A_h2d, times_A_d2h = [], []
    for it in range(3):
        sync_all()
        t0 = time.monotonic()
        run_A_h2d()
        sync_all()
        times_A_h2d.append((time.monotonic() - t0) * 1000.0)

        sync_all()
        t0 = time.monotonic()
        run_A_d2h()
        sync_all()
        times_A_d2h.append((time.monotonic() - t0) * 1000.0)

    if rank == 0:
        print(f"TEST_A_16x_H2D_ms={[round(x,1) for x in times_A_h2d]} med={sorted(times_A_h2d)[1]:.1f}ms", flush=True)
        print(f"TEST_A_16x_D2H_ms={[round(x,1) for x in times_A_d2h]} med={sorted(times_A_d2h)[1]:.1f}ms", flush=True)

    # ---------- TEST B1: Rank0 transfer_kv_dim_exchange + HCCS Broadcast ----------
    # Staging buffers in layer-first shape for selected pages: (layers, n_pages, page_size, 1, D)
    stg_k = torch.empty((layers, n_pages, page_size, 1, k_dim), dtype=torch.bfloat16, device=device)
    stg_v = torch.empty((layers, n_pages, page_size, 1, v_dim), dtype=torch.bfloat16, device=device)
    stg_idx = torch.empty((layers, n_pages, page_size, 1, idx_dim), dtype=torch.bfloat16, device=device)

    def run_B1_h2d():
        t_pcie0 = time.monotonic()
        if rank == 0:
            transfer_kv_dim_exchange(
                device_indices=dev_indices, host_indices=host_indices,
                device_k=dev_k, host_k=host_k, device_v=dev_v, host_v=host_v,
                device_index_k=dev_idx, host_index_k=host_idx,
                page_size=page_size, direction=TransferDirection.H2D,
            )
            torch.index_select(dev_k, 1, dev_page_ids_npu, out=stg_k)
            torch.index_select(dev_v, 1, dev_page_ids_npu, out=stg_v)
            torch.index_select(dev_idx, 1, dev_page_ids_npu, out=stg_idx)
        torch.npu.synchronize()
        t_pcie = (time.monotonic() - t_pcie0) * 1000.0

        t_bc0 = time.monotonic()
        dist.broadcast(stg_k, src=0)
        dist.broadcast(stg_v, src=0)
        dist.broadcast(stg_idx, src=0)
        if rank != 0:
            dev_k.index_copy_(1, dev_page_ids_npu, stg_k)
            dev_v.index_copy_(1, dev_page_ids_npu, stg_v)
            dev_idx.index_copy_(1, dev_page_ids_npu, stg_idx)
        torch.npu.synchronize()
        t_bc = (time.monotonic() - t_bc0) * 1000.0
        return t_pcie, t_bc

    def run_B1_d2h():
        if rank == 0:
            transfer_kv_dim_exchange(
                device_indices=dev_indices, host_indices=host_indices,
                device_k=dev_k, host_k=host_k, device_v=dev_v, host_v=host_v,
                device_index_k=dev_idx, host_index_k=host_idx,
                page_size=page_size, direction=TransferDirection.D2H,
            )

    dev_k.zero_(); dev_v.zero_(); dev_idx.zero_()
    sync_all()
    run_B1_h2d()
    sync_all()
    ok_b1 = (torch.equal(dev_k[:, dev_page_ids_npu], ref_k) and
             torch.equal(dev_v[:, dev_page_ids_npu], ref_v) and
             torch.equal(dev_idx[:, dev_page_ids_npu], ref_idx))
    ok_t = torch.tensor([1 if ok_b1 else 0], dtype=torch.int32, device=device)
    dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
    if rank == 0:
        print(f"TEST_B1_VERIFIED_ALL16={bool(ok_t.item())}", flush=True)

    times_B1_h2d, times_B1_d2h, b1_parts = [], [], []
    for it in range(3):
        sync_all()
        t0 = time.monotonic()
        tp, tb = run_B1_h2d()
        sync_all()
        times_B1_h2d.append((time.monotonic() - t0) * 1000.0)
        b1_parts.append((round(tp, 1), round(tb, 1)))

        sync_all()
        t0 = time.monotonic()
        run_B1_d2h()
        sync_all()
        times_B1_d2h.append((time.monotonic() - t0) * 1000.0)

    if rank == 0:
        print(f"TEST_B1_H2D_ms={[round(x,1) for x in times_B1_h2d]} med={sorted(times_B1_h2d)[1]:.1f}ms parts(pcie,bcast+scat)={b1_parts}", flush=True)
        print(f"TEST_B1_D2H_ms={[round(x,1) for x in times_B1_d2h]} med={sorted(times_B1_d2h)[1]:.1f}ms", flush=True)

    # ---------- TEST B2: Rank0 Bulk Pinned H2D (contiguous page-first) + HCCS Broadcast + NPU Transpose/Scatter ----------
    del stg_k, stg_v, stg_idx
    torch.npu.empty_cache()
    pf_k = torch.empty((n_pages, layers, page_size, 1, k_dim), dtype=torch.bfloat16, device=device)
    pf_v = torch.empty((n_pages, layers, page_size, 1, v_dim), dtype=torch.bfloat16, device=device)
    pf_idx = torch.empty((n_pages, layers, page_size, 1, idx_dim), dtype=torch.bfloat16, device=device)
    # Contiguous pinned staging on rank0 host (simulate sequential or fast gathered host pages)
    if rank == 0:
        cpu_stg_k = torch.empty((n_pages, layers, page_size, 1, k_dim), dtype=torch.bfloat16, pin_memory=True)
        cpu_stg_v = torch.empty((n_pages, layers, page_size, 1, v_dim), dtype=torch.bfloat16, pin_memory=True)
        cpu_stg_idx = torch.empty((n_pages, layers, page_size, 1, idx_dim), dtype=torch.bfloat16, pin_memory=True)

    def run_B2_h2d(contiguous_host=False):
        t0 = time.monotonic()
        if rank == 0:
            if contiguous_host:
                pf_k.copy_(host_k[:n_pages], non_blocking=True)
                pf_v.copy_(host_v[:n_pages], non_blocking=True)
                pf_idx.copy_(host_idx[:n_pages], non_blocking=True)
            else:
                torch.index_select(host_k, 0, host_page_ids, out=cpu_stg_k)
                torch.index_select(host_v, 0, host_page_ids, out=cpu_stg_v)
                torch.index_select(host_idx, 0, host_page_ids, out=cpu_stg_idx)
                pf_k.copy_(cpu_stg_k, non_blocking=True)
                pf_v.copy_(cpu_stg_v, non_blocking=True)
                pf_idx.copy_(cpu_stg_idx, non_blocking=True)
        torch.npu.synchronize()
        t_h2d = (time.monotonic() - t0) * 1000.0

        t1 = time.monotonic()
        dist.broadcast(pf_k, src=0)
        dist.broadcast(pf_v, src=0)
        dist.broadcast(pf_idx, src=0)
        torch.npu.synchronize()
        t_bc = (time.monotonic() - t1) * 1000.0

        t2 = time.monotonic()
        dev_k.index_copy_(1, dev_page_ids_npu, pf_k.transpose(0, 1).contiguous())
        dev_v.index_copy_(1, dev_page_ids_npu, pf_v.transpose(0, 1).contiguous())
        dev_idx.index_copy_(1, dev_page_ids_npu, pf_idx.transpose(0, 1).contiguous())
        torch.npu.synchronize()
        t_sc = (time.monotonic() - t2) * 1000.0
        return t_h2d, t_bc, t_sc

    dev_k.zero_(); dev_v.zero_(); dev_idx.zero_()
    sync_all()
    run_B2_h2d(contiguous_host=False)
    sync_all()
    ok_b2 = (torch.equal(dev_k[:, dev_page_ids_npu], ref_k) and
             torch.equal(dev_v[:, dev_page_ids_npu], ref_v) and
             torch.equal(dev_idx[:, dev_page_ids_npu], ref_idx))
    ok_t = torch.tensor([1 if ok_b2 else 0], dtype=torch.int32, device=device)
    dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
    if rank == 0:
        print(f"TEST_B2_VERIFIED_ALL16={bool(ok_t.item())}", flush=True)

    for label, contig in [("B2_scattered", False), ("B2_contig_host", True)]:
        ts, parts = [], []
        for it in range(3):
            sync_all()
            t0 = time.monotonic()
            th, tb, tsc = run_B2_h2d(contiguous_host=contig)
            sync_all()
            ts.append((time.monotonic() - t0) * 1000.0)
            parts.append((round(th, 1), round(tb, 1), round(tsc, 1)))
        if rank == 0:
            print(f"TEST_{label}_H2D_ms={[round(x,1) for x in ts]} med={sorted(ts)[1]:.1f}ms parts(h2d,bcast,trans+scat)={parts}", flush=True)

    dist.destroy_process_group()

if __name__ == "__main__":
    main()
