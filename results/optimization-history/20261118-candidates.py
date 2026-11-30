"""Two independent, opt-in changes to the pinned Megatron data/attention paths."""
import inspect
from pathlib import Path
from textwrap import dedent
import hashlib

ATTENTION_SHA = "a019cd00a708a22237383456a7ba85bf522201c14a5b7cb0c1e4f0f12eac9837"
DATA_SHA = "e696cd817e127632c146fbcef0dd41ea3d56ad8f4a8619ee6394d5316208c921"
MAPPINGS_SHA = "a91d34138309d7873d7d58914f8082c89546b4222183b165c2d001ed41968641"
INPUT_KEYS = (("tokens", "labels", "position_ids"), ("loss_mask",))


def check_file(module, expected):
    if hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() != expected:
        raise RuntimeError(f"Unexpected pinned module: {module.__file__}")


def shape_helper(original, counters):
    def sizes(keys, data, tp_group=None):
        if tp_group is not None or tuple(keys) not in INPUT_KEYS:
            return original(keys, data, tp_group)
        if data is not None and any(tuple(data[k].shape) != (1, 512) for k in keys):
            raise ValueError("Input violates the measured MBS1/S512 contract")
        counters["shape_calls"] += 1
        return {k: (1, 512) for k in keys}, dict.fromkeys(keys, 512), 512 * len(keys)
    return sizes


def create_pair_group(tp, dist):
    # Only the single-node TP8/PP1/DP1 case. All world ranks create the same
    # four groups in identical order. Never substitute a pair for the model TP group.
    members = dist.get_process_group_ranks(tp)
    if dist.get_world_size() != 8 or members != list(range(8)) or tp.rank() != dist.get_rank():
        raise RuntimeError(f"Unexpected TP8 mapping: {members}")
    backend = dist.get_backend(tp)
    if backend == "undefined":
        devices = dict(item.split(":",1) for item in dist.get_backend_config(tp).split(","))
        backend = devices["cuda"]
    pair = None
    for start in range(0, 8, 2):
        ranks = members[start:start + 2]
        group = dist.new_group(ranks=ranks, backend=backend)
        if dist.get_rank() in ranks:
            pair = group
    if pair is None or pair.size() != 2 or pair.rank() != tp.rank() % 2:
        raise RuntimeError("Incorrect rank order in KV pair")
    return pair


OLD_BLOCK = """        mixed_qkv = all_gather_last_dim_from_tensor_parallel_region(
            mixed_qkv, group=self.pg_collection.tp
        )
        idx = get_pg_rank(self.pg_collection.tp) // (
            self.world_size // self.config.num_query_groups
        )
        size = mixed_qkv.size()[-1] // self.config.num_query_groups
        mixed_qkv = mixed_qkv[:, :, idx * size : (idx + 1) * size]"""


def method_with_pair(source, namespace, gather):
    """Replace only gather + group slice. Keep the entire pinned Q/K/V split and downstream logic."""
    source = dedent(source)
    if source.count(OLD_BLOCK) != 1:
        raise RuntimeError("Pinned QKV block differs")
    code = source.replace(OLD_BLOCK, "        mixed_qkv = gather_kv_pair(mixed_qkv, self.pg_collection.tp)")
    scope = dict(namespace, gather_kv_pair=gather)
    # Ignore annotations on the isolated function (the real module uses forward references).
    exec(compile("from __future__ import annotations\n" + code, "<jiuge-kv-pair>", "exec"), scope)
    return scope["get_query_key_value_tensors"]


def install(kind, cfg, counters):
    if kind == "fixed-shape":
        from megatron.core.tensor_parallel import data
        check_file(data, DATA_SHA)
        data._build_key_size_numel_dictionaries = shape_helper(data._build_key_size_numel_dictionaries, counters)
        return
    if kind != "kv-pair" or (cfg["parallel"]["tp"], cfg["parallel"]["pp"]) != (8, 1):
        raise ValueError("KV pair requires TP8/PP1")
    import torch
    import torch.distributed as dist
    from megatron.core.tensor_parallel import mappings
    from megatron.core.transformer import attention
    check_file(attention, ATTENTION_SHA)
    check_file(mappings, MAPPINGS_SHA)
    pair = parent = None

    def gather(shard, tp):
        nonlocal pair, parent
        if pair is None:
            pair, parent = create_pair_group(tp, dist), tp
        if tp is not parent or shard.shape != (512, 1, 384) or shard.dtype != torch.bfloat16:
            raise ValueError("Unexpected mixed QKV tensor or group")
        counters["kv_calls"] += 1
        return mappings.all_gather_last_dim_from_tensor_parallel_region(shard, group=pair)

    method = attention.SelfAttention.get_query_key_value_tensors
    attention.SelfAttention.get_query_key_value_tensors = method_with_pair(
        inspect.getsource(method), method.__globals__, gather)
