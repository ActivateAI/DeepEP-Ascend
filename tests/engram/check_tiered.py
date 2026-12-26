"""torchrun --standalone --nproc-per-node=8 check_tiered.py [--large]

--large crosses both a data and a scale registration boundary. It needs
about 33 GiB of tmpfs plus 33 GiB of staging across eight workers.
--invalid is a separate, destructive-to-this-worker negative test. Expect
a device metadata error after the marker, never a successful return.
"""

import argparse
import os
import tempfile

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401
from deep_ep import EngramBuffer

WIDTH, PACKS, ENTRIES = 256, 4, 4
CHUNK = 1 << 34
SHAPE = (WIDTH, 16, ENTRIES, torch.float8_e4m3fn, PACKS)


def pattern(ids: torch.Tensor, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
    """An independent CPU reference, including high bits of large global IDs."""
    ids = ids.long().unsqueeze(-1)
    value = ids * 23 + ids // 251 + layer * 17
    w = ((value + torch.arange(WIDTH)) % 251).byte()
    sf = ((value * 3 + torch.arange(PACKS)) % 32767).short()
    return torch.where(ids < 0, 0, w), torch.where(ids < 0, 0x7F7F, sf)


def requests(rows: list[int], size: int, rank: int, large: bool) -> list[torch.Tensor]:
    probes = []
    for n in (16, 1, 7, 16):
        layers = []
        for count in rows:
            ids = torch.arange(n * ENTRIES) * 257 % (count * size - 1)
            # Replace a remote slot with g, then fetch g, its displaced ID and a miss.
            slot = ((rank + 1) % size) * 256
            ids[:4] = torch.tensor([slot + size * 256, slot, count * size - 2, -1])
            if n >= 7:
                ids[10] = rank * 256 + size * 256
                if count > 512:
                    ids[11] = slot + 2 * size * 256
                ids[12:14] = torch.tensor([count - 1, count])
            if large and n >= 7:
                data_edge = (CHUNK - 4096) // WIDTH
                sf_edge = (2 * CHUNK - 4096 - count * size * WIDTH) // (2 * PACKS)
                ids[4:10] = torch.tensor([data_edge - 1, data_edge, sf_edge - 1, sf_edge, 0, 1])
            layers.append(ids.view(n, ENTRIES))
        probes.append(torch.stack(layers).int())
    return probes


def check(group: dist.ProcessGroup, cache_rows: int, large: bool, invalid: str | None = None) -> None:
    rank, size = group.rank(), group.size()
    assert size == 8
    rows = [(2 * CHUNK - (1 << 29)) // (WIDTH * size)] if large else [512, 768]
    hot = [cache_rows] * len(rows)
    shape = SHAPE
    probes = requests(rows, size, rank, large)
    data, scale, tags = [], [], []
    for layer, count in enumerate(rows):
        local_ids = (
            torch.arange(count)
            if not large
            else torch.unique(
                torch.cat([ids[layer].flatten().long() for r in range(size) for ids in requests(rows, size, r, large)])
            )
            - rank * count
        )
        local_ids = local_ids[(local_ids >= 0) & (local_ids < count)]
        w, sf = pattern(local_ids + rank * count, layer)
        local_data = torch.zeros(count, WIDTH, dtype=torch.uint8)
        local_scale = torch.zeros(count, PACKS, dtype=torch.int16)
        local_data[local_ids], local_scale[local_ids] = w, sf
        data.append(local_data.view(torch.float8_e4m3fn))
        scale.append(local_scale)
        tag = torch.arange(cache_rows * size, dtype=torch.int32)
        tag[::256] += cache_rows * size
        tags.append(tag)

    def allocate(hint: tuple[int, int]) -> EngramBuffer:
        return EngramBuffer(group, *hint, False, 0, 0, explicitly_destroy=True)

    buf = allocate(EngramBuffer.get_tiered_storage_size_hint(group, hot, *shape))
    hbm = None
    trap_issued = False
    try:
        buf.set_tiered_config(rows, hot, *shape, valid_rows=[r * size - 1 for r in rows])
        with tempfile.TemporaryDirectory(dir='/dev/shm') as directory:
            path = [os.path.join(directory, 'table')]
            dist.broadcast_object_list(path, src=0)
            if rank == 0:
                with open(path[0], 'xb') as f:
                    os.posix_fallocate(f.fileno(), 0, buf.get_engram_image_size(rows, size, WIDTH, PACKS))
            dist.barrier()
            with open(path[0], 'r+b') as f:
                buf.write_tiered(f.fileno(), data, scale)
            dist.barrier()
            buf.register_tiered(tags)
            dist.barrier()

        if invalid:
            ids = probes[0].clone()
            ids[0, 0, 0] = rows[0] * size - int(invalid == 'padding')
            ids = ids.npu()
            torch.npu.synchronize()
            dist.barrier()
            print(f'Injecting invalid {invalid} index on rank {rank}', flush=True)
            trap_issued = True
            buf.fetch_tiered_layer(ids, 0)
            torch.npu.synchronize()
            raise AssertionError('Expected a device metadata fault')

        hbm = allocate(EngramBuffer.get_storage_size_hint(group, rows, *shape))
        hbm.set_config(rows, *shape)
        all_sf = []
        for n, local_sf in zip(rows, scale, strict=True):
            full = torch.empty(n * size, PACKS, dtype=torch.int16, device='npu')
            dist.all_gather_into_tensor(full, local_sf.npu(), group=group)
            all_sf.append(full)
        hbm.write([x.npu() for x in data], all_sf)
        views = hbm.get_storage_tensors()
        for src, dst in zip(data, views, strict=True):
            # Avoid another multi-GiB host allocation for the large case.
            for a, b in zip(src.split(65536), dst.split(65536), strict=True):
                assert torch.equal(a.view(torch.uint8), b.view(torch.uint8).cpu())
                b.view(torch.uint8).copy_(a.view(torch.uint8))
        hbm.write(views, all_sf)
        del views, dst, b, all_sf, full

        # Snapshot all results on device before the first D2H synchronization.
        device_inputs = [x.npu() for x in probes]
        snapshots = []
        for ids in device_inputs:
            hooks = hbm.fetch(ids)
            for layer in range(len(rows)):
                weight, sf = buf.fetch_tiered_layer(ids, layer)
                assert sf.stride() == (1, ids.size(1))
                ref = tuple(t.view(torch.uint8).clone() if i == 0 else t.clone() for i, t in enumerate(hooks[layer]()))
                snapshots.append((layer, weight.view(torch.uint8).clone(), sf.clone(), ref))
        for i, (layer, weight, sf, ref) in enumerate(snapshots):
            ids = probes[i // len(rows)][layer]
            w, scales = pattern(ids, layer)
            assert torch.equal(weight.cpu(), w.flatten(1))
            assert torch.equal(sf.cpu(), scales.flatten(1))
            valid = ids >= 0
            assert torch.equal(ref[0].cpu().reshape_as(w)[valid], w[valid])
            assert torch.equal(ref[1].cpu().reshape_as(scales)[valid], scales[valid])
        try:
            buf.abort_tiered_init()
        except RuntimeError:
            pass
        else:
            raise AssertionError('abort after fetch must fail')
    finally:
        if hbm is not None:
            hbm.destroy()
        # A deliberately faulted device must not enter a teardown collective.
        if not trap_issued:
            buf.destroy()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--large', action='store_true')
    mode.add_argument('--invalid', choices=('padding', 'capacity'))
    args = parser.parse_args()
    torch.npu.set_device(int(os.environ['LOCAL_RANK']))
    dist.init_process_group('gloo')
    group = dist.new_group(backend='hccl')
    dist.all_reduce(torch.zeros(1, device='npu'), group=group)
    for cache in (0, 256):
        check(group, cache, args.large, args.invalid)
    dist.destroy_process_group()
