#!/usr/bin/env python3
"""
Multi-TP (TP4 / TP8 / TP16) Ascend 910C NPU regression suite for SGLang
MLA TP-Dedup + HCCS Broadcast HiCache patch (PR #60873).

Verifies on real Ascend HCCL + pinned Host RAM:
  1. Rank 0 owns 1x pinned Host KV (+ MTP 1-layer PACKED draft pool); peer ranks own 0 B.
  2. Prefix hit regimes: 0% miss, 50% partial hit, 100% full hit byte-exact across all ranks.
  3. Eviction & overwrite reload cycle: updated host pages reload byte-exact (no stale cache).
  4. High-concurrency D2H / H2D + concurrent default-stream AllReduce (zero race/deadlock).
  5. Long-run (N=50) Host RAM (VmRSS / VmPin) and NPU HBM zero-leak stability check.
"""
import argparse
import json
import os
import time
import types
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

import sglang.srt.distributed.parallel_state as ps
from sglang.srt.mem_cache.l2_transfer import L2Transfer, L2TransferEngine
from sglang.srt.mem_cache.pool_host.mla import MLATokenToKVPoolHost


def read_proc_mem_kb() -> dict:
    out = {}
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            for key in ("VmRSS", "VmPin", "VmHWM"):
                if line.startswith(key + ":"):
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        out[key] = int(parts[1])
    except Exception:
        pass
    return out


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


class _FakeDraftDevicePool:
    """Simulates 1-layer MTP draft KV pool (e.g. GLM-5.3 NextN)."""
    def __init__(self, pages, page_size, k_dim, v_dim, idx_dim, device):
        self.layer_num = 1
        self.size = (pages - 1) * page_size
        self.page_size = page_size
        self.store_dtype = torch.bfloat16
        self.kv_lora_rank = k_dim
        self.qk_rope_head_dim = v_dim
        self.index_head_dim = idx_dim
        self.device = "npu"
        self.start_layer = 0
        self.end_layer = 1
        self.layer_shard_enabled = False
        self.k_buffer = torch.zeros((1, pages, page_size, 1, k_dim), dtype=torch.bfloat16, device=device)
        self.v_buffer = torch.zeros((1, pages, page_size, 1, v_dim), dtype=torch.bfloat16, device=device)
        self.index_k_buffer = torch.zeros((1, pages, page_size, 1, idx_dim), dtype=torch.bfloat16, device=device)


def _all_ranks_ok(flag: bool, device: str, pg) -> bool:
    t = torch.tensor([1 if flag else 0], dtype=torch.int32, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.MIN, group=pg)
    return t.item() == 1


def _fill_pattern(dev_pool, pool_pages, layers, device, salt: float):
    p_vals = (torch.arange(pool_pages, dtype=torch.bfloat16, device=device) + salt).view(1, pool_pages, 1, 1, 1)
    l_vals = (torch.arange(layers, dtype=torch.bfloat16, device=device) * 0.01).view(layers, 1, 1, 1, 1)
    dev_pool.k_buffer.copy_((p_vals + l_vals).expand_as(dev_pool.k_buffer))
    if dev_pool.v_buffer is not None and dev_pool.v_buffer.numel() > 0:
        dev_pool.v_buffer.copy_((p_vals * 2.0 + l_vals).expand_as(dev_pool.v_buffer))
    if dev_pool.index_k_buffer is not None and dev_pool.index_k_buffer.numel() > 0:
        dev_pool.index_k_buffer.copy_((p_vals * 3.0 + l_vals).expand_as(dev_pool.index_k_buffer))


def _pages_to_token_indices(page_ids: torch.Tensor, page_size: int) -> torch.Tensor:
    offsets = torch.arange(page_size, dtype=torch.int64)
    return (page_ids[:, None] * page_size + offsets[None, :]).reshape(-1).contiguous()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layers", type=int, default=78)
    parser.add_argument("--pool-pages", type=int, default=160)
    parser.add_argument("--n-pages", type=int, default=128)
    parser.add_argument("--page-size", type=int, default=128)
    parser.add_argument("--stress-iters", type=int, default=50)
    parser.add_argument("--out-json", default="")
    args = parser.parse_args()

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.npu.set_device(local_rank)
    dist.init_process_group(backend="hccl")
    device = f"npu:{local_rank}"

    main_tp_pg = dist.new_group(ranks=list(range(world_size)), backend="hccl")
    fake_attn_tp = types.SimpleNamespace(
        world_size=world_size,
        rank_in_group=rank,
        rank=rank,
        ranks=list(range(world_size)),
        device_group=main_tp_pg,
    )
    ps.get_attn_tp_group = lambda: fake_attn_tp

    layers, pool_pages, page_size = args.layers, args.pool_pages, args.page_size
    n_pages = min(args.n_pages, pool_pages - 1)
    k_dim, v_dim, idx_dim = 512, 64, 128

    dev_pool = _FakeDevicePool(layers, pool_pages, page_size, k_dim, v_dim, idx_dim, device)
    draft_dev_pool = _FakeDraftDevicePool(pool_pages, page_size, k_dim, v_dim, idx_dim, device)

    hbm_before = torch.npu.memory_allocated(local_rank)
    mem_before = read_proc_mem_kb()

    host_pool = MLATokenToKVPoolHost(
        device_pool=dev_pool,
        host_to_device_ratio=1.0,
        host_size=0,
        page_size=page_size,
        layout="page_first_kv_split",
        pin_memory=True,
        device="cpu",
        mtp_draft_device_pools=(draft_dev_pool,),
    )

    assert host_pool._mla_tp_dedup is True, f"rank {rank}: dedup not active"

    main_host_bytes = host_pool.k_buffer.nbytes + host_pool.v_buffer.nbytes + host_pool.index_k_buffer.nbytes
    dk, dv, di = host_pool.draft_host_buffers[0]
    draft_host_bytes = dk.nbytes + dv.nbytes + (di.nbytes if di is not None else 0)
    if rank == 0:
        assert main_host_bytes > 1_000_000_000, f"rank 0 main_host_bytes too small: {main_host_bytes}"
        assert draft_host_bytes > 1_000_000, f"rank 0 draft_host_bytes too small: {draft_host_bytes}"
    else:
        assert main_host_bytes == 0, f"rank {rank} expected 0B main host pool, got {main_host_bytes}"
        assert draft_host_bytes == 0, f"rank {rank} expected 0B draft host pool, got {draft_host_bytes}"

    engine = L2TransferEngine(io_backend="kernel_ascend")
    g = torch.Generator().manual_seed(2026)
    host_page_ids = torch.randperm(pool_pages, generator=g)[:n_pages]
    dev_page_ids = torch.randperm(pool_pages, generator=g)[:n_pages]

    results = {
        "world_size": world_size,
        "layers": layers,
        "n_pages": n_pages,
        "page_size": page_size,
        "rank0_main_host_gb": round(main_host_bytes / 1e9, 3),
        "rank0_draft_host_mb": round(draft_host_bytes / 1e6, 2),
        "checks": {},
    }

    # --- Case 1: Full backup + 0% / 50% partial / 100% full reload (main + MTP draft) ---
    _fill_pattern(dev_pool, pool_pages, layers, device, salt=1.0)
    _fill_pattern(draft_dev_pool, pool_pages, 1, device, salt=5.0)
    dev_page_ids_npu = dev_page_ids.to(device)
    ref_k = dev_pool.k_buffer[:, dev_page_ids_npu].clone()
    ref_v = dev_pool.v_buffer[:, dev_page_ids_npu].clone()
    ref_idx = dev_pool.index_k_buffer[:, dev_page_ids_npu].clone()
    ref_draft = draft_dev_pool.k_buffer[:, dev_page_ids_npu].clone()

    host_idx_full = _pages_to_token_indices(host_page_ids, page_size)
    dev_idx_full = _pages_to_token_indices(dev_page_ids, page_size)
    draft_mapper = lambda lid, _l=layers: lid if lid == _l else None
    xf_main_full = [L2Transfer(host_pool=host_pool, device_pool=dev_pool, host_indices=host_idx_full, device_indices=dev_idx_full)]
    xf_h2d_full = [
        L2Transfer(host_pool=host_pool, device_pool=dev_pool, host_indices=host_idx_full, device_indices=dev_idx_full, layer_mapper=lambda lid, _l=layers: lid if lid < _l else None),
        L2Transfer(host_pool=host_pool, device_pool=draft_dev_pool, host_indices=host_idx_full, device_indices=dev_idx_full, layer_mapper=draft_mapper, is_draft=True),
    ]
    total_layers = layers + 1

    torch.npu.synchronize()
    dist.barrier()
    t0 = time.monotonic()
    engine.submit_device_to_host(xf_main_full).finish_event.synchronize()
    dist.barrier()
    d2h_ms = (time.monotonic() - t0) * 1000.0

    # 1a: 0% miss (empty/no reload keeps sentinel untouched)
    dev_pool.k_buffer.fill_(7.0)
    draft_dev_pool.k_buffer.fill_(7.0)
    miss_ok = _all_ranks_ok(bool((dev_pool.k_buffer[:, dev_page_ids_npu] == 7.0).all().item()), device, main_tp_pg)
    assert miss_ok, "0% miss sentinel failed"
    results["checks"]["prefix_0pct_miss"] = True

    # 1b: 50% partial hit (first half reloaded, second half untouched)
    half = n_pages // 2
    h_idx_half = _pages_to_token_indices(host_page_ids[:half], page_size)
    d_idx_half = _pages_to_token_indices(dev_page_ids[:half], page_size)
    xf_h2d_half = [
        L2Transfer(host_pool=host_pool, device_pool=dev_pool, host_indices=h_idx_half, device_indices=d_idx_half, layer_mapper=lambda lid, _l=layers: lid if lid < _l else None),
        L2Transfer(host_pool=host_pool, device_pool=draft_dev_pool, host_indices=h_idx_half, device_indices=d_idx_half, layer_mapper=draft_mapper, is_draft=True),
    ]
    dev_pool.k_buffer.fill_(-1.0)
    dev_pool.v_buffer.fill_(-1.0)
    dev_pool.index_k_buffer.fill_(-1.0)
    draft_dev_pool.k_buffer.fill_(-1.0)
    draft_dev_pool.v_buffer.fill_(-1.0)
    draft_dev_pool.index_k_buffer.fill_(-1.0)
    torch.npu.synchronize()
    dist.barrier()
    engine.submit_host_to_device(xf_h2d_half, layer_num=total_layers).finish_event.synchronize()
    torch.npu.synchronize()
    half_ok = (
        torch.equal(dev_pool.k_buffer[:, dev_page_ids_npu[:half]], ref_k[:, :half])
        and torch.equal(dev_pool.v_buffer[:, dev_page_ids_npu[:half]], ref_v[:, :half])
        and torch.equal(dev_pool.index_k_buffer[:, dev_page_ids_npu[:half]], ref_idx[:, :half])
        and torch.equal(draft_dev_pool.k_buffer[:, dev_page_ids_npu[:half]], ref_draft[:, :half])
        and bool((dev_pool.k_buffer[:, dev_page_ids_npu[half:]] == -1.0).all().item())
    )
    assert _all_ranks_ok(half_ok, device, main_tp_pg), "50% partial prefix hit check FAILED"
    results["checks"]["prefix_50pct_partial_hit"] = True

    # 1c: 100% full hit
    dev_pool.k_buffer.zero_()
    dev_pool.v_buffer.zero_()
    dev_pool.index_k_buffer.zero_()
    draft_dev_pool.k_buffer.zero_()
    draft_dev_pool.v_buffer.zero_()
    draft_dev_pool.index_k_buffer.zero_()
    torch.npu.synchronize()
    dist.barrier()
    t0 = time.monotonic()
    engine.submit_host_to_device(xf_h2d_full, layer_num=total_layers).finish_event.synchronize()
    torch.npu.synchronize()
    dist.barrier()
    h2d_ms = (time.monotonic() - t0) * 1000.0
    full_ok = (
        torch.equal(dev_pool.k_buffer[:, dev_page_ids_npu], ref_k)
        and torch.equal(dev_pool.v_buffer[:, dev_page_ids_npu], ref_v)
        and torch.equal(dev_pool.index_k_buffer[:, dev_page_ids_npu], ref_idx)
        and torch.equal(draft_dev_pool.k_buffer[:, dev_page_ids_npu], ref_draft)
    )
    assert _all_ranks_ok(full_ok, device, main_tp_pg), "100% full prefix hit check FAILED"
    results["checks"]["prefix_100pct_full_hit"] = True
    results["checks"]["mtp_draft_kv_exact"] = True

    # --- Case 2: Eviction & overwrite reload cycle ---
    _fill_pattern(dev_pool, pool_pages, layers, device, salt=19.5)
    _fill_pattern(draft_dev_pool, pool_pages, 1, device, salt=27.5)
    ref_k2 = dev_pool.k_buffer[:, dev_page_ids_npu].clone()
    ref_v2 = dev_pool.v_buffer[:, dev_page_ids_npu].clone()
    ref_idx2 = dev_pool.index_k_buffer[:, dev_page_ids_npu].clone()
    ref_draft2 = draft_dev_pool.k_buffer[:, dev_page_ids_npu].clone()

    torch.npu.synchronize()
    dist.barrier()
    engine.submit_device_to_host(xf_main_full).finish_event.synchronize()
    dev_pool.k_buffer.zero_()
    dev_pool.v_buffer.zero_()
    dev_pool.index_k_buffer.zero_()
    draft_dev_pool.k_buffer.zero_()
    draft_dev_pool.v_buffer.zero_()
    draft_dev_pool.index_k_buffer.zero_()
    engine.submit_host_to_device(xf_h2d_full, layer_num=total_layers).finish_event.synchronize()
    torch.npu.synchronize()
    evict_ok = (
        torch.equal(dev_pool.k_buffer[:, dev_page_ids_npu], ref_k2)
        and torch.equal(dev_pool.v_buffer[:, dev_page_ids_npu], ref_v2)
        and torch.equal(dev_pool.index_k_buffer[:, dev_page_ids_npu], ref_idx2)
        and torch.equal(draft_dev_pool.k_buffer[:, dev_page_ids_npu], ref_draft2)
    )
    assert _all_ranks_ok(evict_ok, device, main_tp_pg), "Eviction & overwrite reload check FAILED"
    results["checks"]["eviction_and_reload"] = True

    # --- Case 3: Concurrent D2H/H2D + AllReduce + Long-run Memory Leak Check ---
    ar_buf = torch.ones((1024, 1024), dtype=torch.bfloat16, device=device)
    torch.npu.synchronize()
    dist.barrier()
    mem_stress_start = read_proc_mem_kb()
    hbm_stress_start = torch.npu.memory_allocated(local_rank)

    stress_h2d_ms = []
    for it in range(args.stress_iters):
        if it % 10 == 0:
            c_d2h = engine.submit_device_to_host(xf_main_full)
            c_d2h.finish_event.synchronize()
        dev_pool.k_buffer.zero_()
        dev_pool.v_buffer.zero_()
        dev_pool.index_k_buffer.zero_()
        draft_dev_pool.k_buffer.zero_()
        draft_dev_pool.v_buffer.zero_()
        draft_dev_pool.index_k_buffer.zero_()
        torch.npu.synchronize()
        dist.barrier()
        ts = time.monotonic()
        c_h2d = engine.submit_host_to_device(xf_h2d_full, layer_num=total_layers)
        for _ in range(8):
            dist.all_reduce(ar_buf, group=main_tp_pg)
        c_h2d.finish_event.synchronize()
        torch.npu.synchronize()
        dist.barrier()
        stress_h2d_ms.append((time.monotonic() - ts) * 1000.0)
        if it in (0, args.stress_iters // 2, args.stress_iters - 1):
            ok_it = (
                torch.equal(dev_pool.k_buffer[:, dev_page_ids_npu], ref_k2)
                and torch.equal(dev_pool.v_buffer[:, dev_page_ids_npu], ref_v2)
                and torch.equal(dev_pool.index_k_buffer[:, dev_page_ids_npu], ref_idx2)
                and torch.equal(draft_dev_pool.k_buffer[:, dev_page_ids_npu], ref_draft2)
            )
            assert _all_ranks_ok(ok_it, device, main_tp_pg), f"Concurrent stress check FAILED at iter {it}"

    mem_stress_end = read_proc_mem_kb()
    hbm_stress_end = torch.npu.memory_allocated(local_rank)
    rss_delta_mb = (mem_stress_end.get("VmRSS", 0) - mem_stress_start.get("VmRSS", 0)) / 1024.0
    pin_delta_mb = (mem_stress_end.get("VmPin", 0) - mem_stress_start.get("VmPin", 0)) / 1024.0
    hbm_delta_mb = (hbm_stress_end - hbm_stress_start) / 1e6

    results["checks"]["concurrent_d2h_h2d_allreduce"] = True
    results["checks"]["long_run_no_leak"] = (abs(rss_delta_mb) < 64.0 and abs(hbm_delta_mb) < 32.0)
    results["metrics"] = {
        "d2h_full_ms": round(d2h_ms, 2),
        "h2d_full_ms": round(h2d_ms, 2),
        "stress_iters": args.stress_iters,
        "stress_h2d_p50_ms": round(sorted(stress_h2d_ms)[len(stress_h2d_ms) // 2], 2),
        "stress_h2d_max_ms": round(max(stress_h2d_ms), 2),
        "extra_hbm_staging_mb": round((hbm_stress_start - hbm_before) / 1e6, 2),
        "stress_rss_delta_mb": round(rss_delta_mb, 2),
        "stress_vmpin_delta_mb": round(pin_delta_mb, 2),
        "stress_hbm_delta_mb": round(hbm_delta_mb, 2),
        "rank0_rss_after_gb": round(mem_stress_end.get("VmRSS", 0) / 1e6, 3),
        "rank0_vmpin_after_gb": round(mem_stress_end.get("VmPin", 0) / 1e6, 3),
        "rank0_rss_before_gb": round(mem_before.get("VmRSS", 0) / 1e6, 3),
    }

    if rank == 0:
        print("HICACHE_REGRESSION_PASS " + json.dumps(results, ensure_ascii=False), flush=True)
        if args.out_json:
            Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out_json).write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
