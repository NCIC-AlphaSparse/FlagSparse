"""Bit-preserving Ascend gathers and scatters without the shared shmem path."""

from collections import OrderedDict
from weakref import ref

import torch
import triton
import triton.language as tl
from triton.runtime import driver

try:
    import triton.experimental.tle as tle
except ImportError:
    tle = None

from ._rocm_sparse_cache import TensorPlanCache


_RANGE_CACHE = TensorPlanCache(maxsize=8)
_GATHER_RANGE_CACHE = TensorPlanCache(maxsize=8)
_INVERSE_CACHE = TensorPlanCache(maxsize=4)
_MAX_CACHED_INDEX_BYTES = 8 << 20
_MAX_INVERSE_SIZE = 1 << 20
_SCATTER_WINDOW = 1 << 20
_SCATTER_GRID_LIMIT = 65535
_LAUNCHERS = OrderedDict()
_GATHER_LAUNCH_CACHE = OrderedDict()
_GATHER_RANGE_REUSED = object()
_GATHER_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.int8)
_COMPLEX64_IMAG_SIGN = tl.constexpr(-(1 << 63))
_COMPLEX64_NEGATE = tl.constexpr(-9223372034707292160)
_TLE_DSA = getattr(tle, "dsa", None)
_TLE_PIPELINE_AVAILABLE = (
    getattr(_TLE_DSA, "pipeline", None) is not None
    and getattr(getattr(_TLE_DSA, "ascend", None), "UB", None) is not None
)


def can_run(source, indices, target=None):
    return (
        source.device.type == "npu" and indices.device == source.device
        and (target is None or (target.device == source.device and target.dtype == source.dtype
                                and (not target.is_conj() or target.dtype == torch.complex64)
                                and not target.is_neg()
                                and (target.numel() <= 1 or target.stride(0) > 0)))
        and (not source.is_conj() or source.dtype == torch.complex64) and not source.is_neg()
        and not indices.is_neg()
        and (not torch.is_grad_enabled() or not (source.requires_grad
                                                or (target is not None and target.requires_grad)))
        and all(t.numel() * max(1, t.stride(0)) * t.element_size() < 2**31 - 256
                for t in (source, indices, target) if t is not None)
    )


def _without_negative_view(tensor):
    if tensor is None or not tensor.is_neg():
        return tensor
    alias = tensor.as_strided(tensor.shape, tensor.stride(), tensor.storage_offset())
    torch._C._set_neg(alias, False)
    return alias


def _negative_view_gather(source, indices, out):
    source_negative = source.is_neg()
    indices_negative = indices.is_neg()
    output_negative = out is not None and out.is_neg()
    source_conjugate = source.is_conj()
    output_conjugate = out is not None and out.is_conj()
    source = source.conj() if source_conjugate else source
    output = out.conj() if output_conjugate else out
    source = _without_negative_view(source)
    indices = _without_negative_view(indices)
    physical_out = _without_negative_view(output)
    output = physical_out
    if not can_run(source, indices, output):
        return None
    if torch.is_grad_enabled() and (source.requires_grad or (out is not None and out.requires_grad)):
        return None
    if out is not None and out.numel() > 1 and out.stride(0) <= 0:
        return None
    count, limit = indices.numel(), source.numel()
    if out is None:
        output = torch.empty((count,), dtype=source.dtype, device=source.device)
    elif (_shares_storage(source, output) or _shares_storage(indices, output)):
        output = torch.empty((count,), dtype=source.dtype, device=source.device)
    _checked_maximum(indices, limit, cacheable=False, negate=indices_negative)
    source_storage, source_stride, components = _storage(source)
    output_storage, output_stride, _ = _storage(output)
    if source.dtype == torch.complex64:
        source_storage = source.view(torch.int64)
        output_storage = output.view(torch.int64)
    block = 256
    for start in range(0, count, block * 65535):
        chunk = min(block * 65535, count - start)
        _run_kernel(
            _gather_signed,
            triton.cdiv(chunk, block),
            (source_storage, indices, output_storage),
            (count, limit, start, source_stride, indices.stride(0), output_stride),
            (components, indices_negative, source_negative != output_negative,
             source_conjugate != output_conjugate, source.dtype == torch.complex64, block),
        )
    if out is not None:
        if output is not physical_out:
            _copy_vector(output, physical_out)
        torch.autograd.graph.increment_version(out)
        return out
    return output


def try_gather_negative(source, indices, out):
    if not (source.is_neg() or indices.is_neg() or (out is not None and out.is_neg())):
        return None
    return _negative_view_gather(source, indices, out)


def try_scatter_negative(source, indices, out, reset):
    if not (source.is_neg() or indices.is_neg() or out.is_neg()):
        return False
    source_negative, indices_negative, output_negative = source.is_neg(), indices.is_neg(), out.is_neg()
    source = _without_negative_view(source)
    indices = _without_negative_view(indices)
    target = _without_negative_view(out)
    if (source.dtype in (torch.float64, torch.complex128) or not can_run(source, indices, target)
            or (torch.is_grad_enabled() and (source.requires_grad or out.requires_grad))):
        return False
    scatter(source, indices, target, reset, source_negative=source_negative,
            indices_negative=indices_negative, output_negative=output_negative)
    return True


@triton.jit
def _index_maximum(indices, maxima, count, limit, stride, NEGATE: tl.constexpr,
                   BLOCK: tl.constexpr, PROGRAMS: tl.constexpr):
    program = tl.program_id(0)
    offsets = tl.arange(0, BLOCK)
    maximum = tl.full((BLOCK,), 0, tl.int32)
    for block in range(program, tl.cdiv(count, BLOCK), PROGRAMS):
        lane = block * BLOCK + offsets
        index = tl.load(indices + lane * stride, lane < count, 0)
        if NEGATE:
            index = -index
        bad = (lane < count) & ((index < 0) | (index >= limit))
        maximum = tl.maximum(maximum, tl.where(bad, limit, index.to(tl.int32)))
    tl.store(maxima + program, tl.max(maximum, 0))


def validate_range(indices, size, negate=False):
    count = indices.numel()
    if not count:
        return 0
    block = 1024 if indices.stride(0) == 1 else 256
    programs = min(48, triton.cdiv(count, block))
    maxima = torch.empty(programs, dtype=torch.int32, device=indices.device)
    _run_kernel(_index_maximum, programs, (indices, maxima), (count, size, indices.stride(0)),
                (negate, block, programs))
    maximum = max(maxima.tolist())
    if maximum >= size:
        raise IndexError("indices out of range")
    return maximum


def _cacheable(indices):
    return (0 < indices.numel() and not indices.is_inference()
            and indices.untyped_storage().nbytes() <= _MAX_CACHED_INDEX_BYTES)


def _checked_maximum(indices, size, cacheable=None, negate=False):
    """Reuse validation only while the Torch tensor's mutation signature matches."""
    sources, key = (indices,), (size, negate)
    maximum = _RANGE_CACHE.get(sources, key) if cacheable is not False else None
    if maximum is None:
        maximum = validate_range(indices, size, negate=negate)
        if cacheable is True or (cacheable is None and _cacheable(indices)):
            _RANGE_CACHE.put(sources, key, maximum)
    return maximum


@triton.jit
def _gather_signed(source, indices, target, count, limit, start, source_stride, index_stride,
                   target_stride, COMPONENTS: tl.constexpr, INDEX_NEGATE: tl.constexpr,
                   VALUE_NEGATE: tl.constexpr, CONJUGATE: tl.constexpr,
                   PACKED_COMPLEX64: tl.constexpr, BLOCK: tl.constexpr):
    lane = start + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    index = tl.load(indices + lane * index_stride, lane < count, 0)
    if INDEX_NEGATE:
        index = -index
    valid = (lane < count) & (index >= 0) & (index < limit)
    for component in tl.static_range(COMPONENTS):
        value = tl.load(source + index * source_stride + component, valid, 0)
        if PACKED_COMPLEX64:
            if VALUE_NEGATE:
                value ^= tl.full((), _COMPLEX64_NEGATE, tl.int64)
            if CONJUGATE:
                value ^= tl.full((), _COMPLEX64_IMAG_SIGN, tl.int64)
        else:
            if VALUE_NEGATE:
                value = -value
            if CONJUGATE and COMPONENTS == 2:
                if component == 1:
                    value = -value
        tl.store(target + lane * target_stride + component, value, valid)


def _jit_instrumented(kernel):
    knobs = getattr(triton, "knobs", None)
    return (knobs is None or kernel.pre_run_hooks or kernel.debug or knobs.runtime.debug
            or getattr(knobs.compilation, "instrumentation_mode", "")
            or getattr(knobs.runtime, "add_stages_inspection_hook", None) is not None)


def _launch_hooks_active(runtime):
    enter, exit_ = runtime.launch_enter_hook, runtime.launch_exit_hook
    return getattr(enter, "calls", enter) or getattr(exit_, "calls", exit_)


def _run_kernel(kernel, blocks, tensors, scalars, constants):
    """Reuse compiled launchers and pass live addresses only to the uninstrumented NPU ABI."""
    grid = (blocks, 1, 1)
    args = (*tensors, *scalars, *constants)
    if _jit_instrumented(kernel):
        kernel[grid](*args)
        return
    device = tensors[0].device.index
    active = driver.active
    if active.get_current_device() != device:
        with torch.npu.device(device):
            _run_kernel(kernel, blocks, tensors, scalars, constants)
        return
    addresses = tuple(tensor.data_ptr() for tensor in tensors)
    signature = tuple((tensor.dtype, address % 16) for tensor, address in zip(tensors, addresses))
    key = kernel, device, blocks, signature, scalars, constants
    entry = _LAUNCHERS.get(key)
    if entry is None:
        compiled = kernel[grid](*args)
        if compiled is not None:
            runner = compiled[grid]
            launcher = compiled.run
            supports_addresses = (
                kernel in (_gather_contiguous, _gather_tiled, _gather_tle_pipeline, _gather_tle_fp32,
                           _copy_from_ub, _scatter_complex64)
                or (kernel.__module__ == "flagsparse.sparse_operations.vector_ops"
                    and kernel.__name__ in ("_spvv_real_kernel", "_spvv_tle_real_kernel", "_spvv_complex_kernel",
                                           "_spvv_tle_stream_kernel", "_spvv_tle_window_kernel",
                                           "_spvv_reduce_real", "_spvv_reduce_complex"))
            ) and (
                type(launcher).__module__ == "triton.backends.ascend.driver"
                and type(launcher).__name__ == "NPULauncher"
                and not getattr(launcher, "enable_msprof_register_tensor", True)
                and not getattr(compiled.metadata, "debug_enabled", False)
                and not getattr(compiled.metadata, "debug_launch_hidden_arg", False)
                and not getattr(kernel, "launch_metadata", None)
            )
            packed = None
            if supports_addresses and kernel is not _copy_from_ub:
                packed = launcher, compiled.function, compiled.packed_metadata
            _LAUNCHERS[key] = runner, supports_addresses, packed
            if len(_LAUNCHERS) > 64:
                _LAUNCHERS.popitem(last=False)
            return packed
    else:
        runner, supports_addresses, packed = entry
        stream = active.get_current_stream(device)
        if (supports_addresses
                and all(type(tensor) is torch.Tensor for tensor in tensors)
                and not _launch_hooks_active(triton.knobs.runtime)):
            if packed is None:
                runner(*addresses, *scalars, *constants, stream=stream)
            else:
                launcher, function, metadata = packed
                launcher(*grid, stream, function, metadata, None, None, None, *addresses, *scalars, *constants)
                return packed
        else:
            runner(*args, stream=stream)


def _storage(tensor):
    """Use 32-bit lanes for FP64 storage so no FP64 arithmetic is lowered."""
    stride = tensor.stride(0)
    if tensor.dtype == torch.complex64:
        return tensor.view(torch.int64), stride, 1
    components = 2 if tensor.is_complex() else 1
    if tensor.dtype in (torch.float64, torch.complex128):
        components = tensor.element_size() // 4
        if tensor.numel():
            storage = tensor.as_strided(((tensor.numel() - 1) * stride + 1,), (1,))
        else:
            storage = tensor
        return storage.view(torch.int32), stride * components, components
    if tensor.is_complex():
        return torch.view_as_real(tensor), stride * components, components
    return tensor, stride, components


@triton.jit
def _move(source, indices, order, target, size, limit, start, source_stride, index_stride, target_stride,
          winner_base,
          COMPONENTS: tl.constexpr, SCATTER: tl.constexpr, BLOCK: tl.constexpr,
          WINNERS: tl.constexpr, CONJUGATE: tl.constexpr, VALUE_NEGATE: tl.constexpr,
          INDEX_NEGATE: tl.constexpr):
    lane = start + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = lane < size
    if WINNERS:
        source_pos = lane
        index = tl.load(indices + lane * index_stride, valid, 0)
        if INDEX_NEGATE:
            index = -index
        target_pos = index.to(tl.int32)
        valid = valid & (index >= winner_base) & (index < winner_base + limit)
        winner = tl.load(order + (target_pos - winner_base), valid, 0)
        valid = valid & (winner == lane + 1)
    elif SCATTER:
        source_pos = tl.load(order + lane, valid, 0).to(tl.int32)
        index = tl.load(indices + source_pos * index_stride, valid, 0)
        if INDEX_NEGATE:
            index = -index
        target_pos = index.to(tl.int32)
        next_pos = tl.load(order + lane + 1, lane + 1 < size, 0).to(tl.int32)
        next_index = tl.load(indices + next_pos * index_stride, lane + 1 < size, -1)
        if INDEX_NEGATE:
            next_index = -next_index
        valid = valid & (index >= 0) & (index < limit) & (index != next_index)
    else:
        index = tl.load(indices + lane * index_stride, valid, 0)
        if INDEX_NEGATE:
            index = -index
        source_pos = index.to(tl.int32)
        valid = valid & (index >= 0) & (index < limit)
        target_pos = lane
    for component in tl.static_range(COMPONENTS):
        value = tl.load(source + source_pos * source_stride + component, valid, 0)
        if COMPONENTS == 1 and source.dtype.element_ty == tl.int64:
            if VALUE_NEGATE:
                value ^= tl.full((), _COMPLEX64_NEGATE, tl.int64)
            if CONJUGATE:
                value ^= tl.full((), _COMPLEX64_IMAG_SIGN, tl.int64)
        else:
            if VALUE_NEGATE:
                value = -value
            if CONJUGATE and COMPONENTS == 2 and component == 1:
                value = -value
        tl.store(target + target_pos * target_stride + component, value, valid)


@triton.jit
def _gather_contiguous(source, indices, target, limit, count, BLOCK: tl.constexpr,
                       FULL_BLOCKS: tl.constexpr = False):
    """Load a contiguous output after checking the original index width."""
    lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if FULL_BLOCKS:
        position = tl.load(indices + lane).to(tl.int32) & (limit - 1)
        tl.store(target + lane, tl.load(source + position))
    else:
        position = tl.load(indices + lane, lane < count, 0)
        valid = (lane < count) & (position >= 0) & (position < limit)
        value = tl.load(source + position.to(tl.int32), valid, 0)
        tl.store(target + lane, value, valid)


@triton.jit
def _gather_grid_stride(source, indices, target, count, BLOCK: tl.constexpr):
    """Cover a large gather with a bounded number of Ascend programs."""
    offsets = tl.arange(0, BLOCK)
    for tile in range(tl.program_id(0), tl.cdiv(count, BLOCK), tl.num_programs(0)):
        lane = tile * BLOCK + offsets
        active = lane < count
        index = tl.load(indices + lane, active, 0).to(tl.int32)
        tl.store(target + lane, tl.load(source + index, active, 0), active)


@triton.jit
def _gather_grid_stride_fp32(source, indices, target, count, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    for tile in range(tl.program_id(0), tl.cdiv(count, BLOCK), tl.num_programs(0)):
        lane = tile * BLOCK + offsets
        active = lane < count
        index = tl.load(indices + lane, active, 0).to(tl.int32)
        identity = tl.min(((index == lane) | ~active).to(tl.int32), 0) != 0
        if identity:
            value = tl.load(source + lane, active, 0)
        else:
            value = tl.load(source + index, active, 0)
        tl.store(target + lane, value, active)


@triton.jit
def _gather_checked_small(source, indices, target, flags, count, limit,
                          BLOCK: tl.constexpr, CHECK_ALL: tl.constexpr):
    """Fuse bounds checking and copying; a caller-owned output is all-or-nothing."""
    program = tl.program_id(0)
    lane = program * BLOCK + tl.arange(0, BLOCK)
    if CHECK_ALL:
        check_lane = tl.arange(0, CHECK_ALL)
        index = tl.load(indices + check_lane, check_lane < count, 0)
        bad = (check_lane < count) & ((index < 0) | (index >= limit))
        failed = tl.max(bad.to(tl.int32), 0)
        if program == 0:
            tl.store(flags, failed)
        if failed == 0:
            position = tl.load(indices + lane, lane < count, 0).to(tl.int32)
            value = tl.load(source + position, lane < count, 0)
            tl.store(target + lane, value, lane < count)
    else:
        position = tl.load(indices + lane, lane < count, 0)
        in_range = (position >= 0) & (position < limit)
        valid = (lane < count) & in_range
        failed = tl.max(((lane < count) & ~in_range).to(tl.int32), 0)
        value = tl.load(source + position.to(tl.int32), valid, 0)
        tl.store(target + lane, value, valid)
        tl.store(flags + program, failed)


@triton.jit
def _gather_bounds(indices, flags, count, limit, stride, BLOCK: tl.constexpr, PROGRAMS: tl.constexpr):
    program = tl.program_id(0)
    offsets = tl.arange(0, BLOCK)
    bad = tl.full((BLOCK,), False, tl.int1)
    for block in range(program, tl.cdiv(count, BLOCK), PROGRAMS):
        lane = block * BLOCK + offsets
        position = tl.load(indices + lane * stride, lane < count, 0)
        bad = bad | ((lane < count) & ((position < 0) | (position >= limit)))
    tl.store(flags + program, tl.max(bad.to(tl.int32), 0))


def _validate_gather_range(indices, limit, count, *, fused=None):
    """Return True if the check wrote the result, or a sentinel on a cache hit."""
    if not count:
        return False
    sources, key = (indices,), (limit,)
    if _GATHER_RANGE_CACHE.get(sources, key):
        return _GATHER_RANGE_REUSED
    if fused is None:
        block = 1024
        programs = min(48, triton.cdiv(count, block))
        flags = torch.empty(programs, dtype=torch.int32, device=indices.device)
        _run_kernel(_gather_bounds, programs, (indices, flags), (count, limit, indices.stride(0)),
                    (block, programs))
    else:
        source, output, preserve_output = fused
        tiled_check = (not preserve_output and count >= 8192 and limit >= 262144
                       and _uses_gather_fp32_tiles(source, limit, count))
        block = (512 if count < 32768 else 2048) if tiled_check else 128
        programs = triton.cdiv(count, block)
        flags = torch.empty(1 if preserve_output else programs, dtype=torch.int32, device=indices.device)
        if tiled_check:
            _run_kernel(_gather_tle_fp32_checked, programs, (source, indices, output, flags), (limit, count),
                        (32768, block))
        else:
            check_all = triton.next_power_of_2(count) if preserve_output else 0
            _run_kernel(_gather_checked_small, programs, (source, indices, output, flags), (count, limit),
                        (block, check_all))
    if any(flags.tolist()):
        raise IndexError("indices out of range")
    if _cacheable(indices):
        _GATHER_RANGE_CACHE.put(sources, key, True)
    return fused is not None


@triton.jit
def _gather_tiled(source, indices, target, limit, count, INPUT: tl.constexpr, BLOCK: tl.constexpr):
    """Keep each output tile in UB while streaming contiguous tiles of the input."""
    PAYLOAD: tl.constexpr = tl.float16 if source.dtype.element_ty == tl.bfloat16 else source.dtype.element_ty
    lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    index = tl.load(indices + lane, lane < count, 0)
    valid = (lane < count) & (index >= 0) & (index < limit)
    position = tl.where(valid, index, -1).to(tl.int32)
    accumulator = tl.full((BLOCK,), 0, PAYLOAD)
    for tile in range(tl.cdiv(limit, INPUT)):
        tile_start = tile * INPUT
        local_position = position - tile_start
        use_tile = (local_position >= 0) & (local_position < INPUT)
        if tl.sum(use_tile.to(tl.int32), 0) != 0:
            source_lane = tile_start + tl.arange(0, INPUT)
            data = tl.load(source + source_lane, source_lane < limit, 0).to(PAYLOAD, bitcast=True)
            values = tl.gather(data, tl.where(use_tile, local_position, 0), 0)
            accumulator = tl.where(use_tile, values, accumulator)
    tl.store(target + lane, accumulator.to(target.dtype.element_ty, bitcast=True), valid)


@triton.jit
def _gather_tle_pipeline(source, indices, target, limit, count, INPUT: tl.constexpr, BLOCK: tl.constexpr):
    """Stream source tiles through UB after verifying the original index width."""
    PAYLOAD: tl.constexpr = tl.float16 if source.dtype.element_ty == tl.bfloat16 else source.dtype.element_ty
    lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    index = tl.load(indices + lane, lane < count, 0).to(tl.int32)
    valid = (lane < count) & (index >= 0) & (index < limit)
    position = tl.where(valid, index, -1).to(tl.int32)
    first = tl.min(tl.where(valid, position, limit), 0) // INPUT
    last = tl.max(position, 0) // INPUT + 1
    accumulator = tl.full((BLOCK,), 0, PAYLOAD)
    offsets = tl.arange(0, INPUT)
    buffer = tle.dsa.alloc([INPUT], dtype=source.dtype.element_ty, mem_addr_space=tle.dsa.ascend.UB)
    for tile in tle.dsa.pipeline(first, last, num_stages=2):
        start = tile * INPUT
        local = position - start
        use_tile = (local >= 0) & (local < INPUT)
        tle.dsa.copy(source + start + offsets, buffer, [tl.minimum(limit - start, INPUT)])
        data = tle.dsa.to_tensor(buffer).to(PAYLOAD, bitcast=True)
        value = tl.gather(data, tl.where(use_tile, local, 0), 0)
        accumulator = tl.where(use_tile, value, accumulator)
    tl.store(target + lane, accumulator.to(target.dtype.element_ty, bitcast=True), valid)


@triton.jit
def _gather_tle_fp32(source, indices, target, limit, count, INPUT: tl.constexpr, BLOCK: tl.constexpr,
                     SHORT_INPUT: tl.constexpr, FULL_BLOCKS: tl.constexpr = False):
    """Gather prevalidated indices from full UB tiles, staggering long input scans."""
    program = tl.program_id(0)
    lane = program * BLOCK + tl.arange(0, BLOCK)
    if FULL_BLOCKS:
        index = tl.load(indices + lane).to(tl.int32) & (limit - 1)
        valid = tl.full((BLOCK,), True, tl.int1)
    else:
        index = tl.load(indices + lane, lane < count, 0).to(tl.int32)
        valid = (lane < count) & (index >= 0) & (index < limit)
    _gather_tle_fp32_copy(source, target, limit, lane, index, valid, program, INPUT, BLOCK, SHORT_INPUT)


@triton.jit
def _gather_tle_fp32_copy(source, target, limit, lane, index, valid, program, INPUT: tl.constexpr,
                          BLOCK: tl.constexpr, SHORT_INPUT: tl.constexpr):
    tile_id = tl.where(valid, index // INPUT, -1)
    local = index & (INPUT - 1)
    if SHORT_INPUT:
        first = 0
        last = limit // INPUT
    else:
        first = tl.min(tl.where(valid, tile_id, limit // INPUT), 0)
        last = tl.max(tile_id, 0) + 1
        shift = program & (last - first - 1)
    accumulator = tl.full((BLOCK,), 0, tl.float32)
    offsets = tl.arange(0, INPUT)
    buffer = tle.dsa.alloc([INPUT], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB)
    for step in tle.dsa.pipeline(first, last, num_stages=2):
        if SHORT_INPUT:
            tile = step
        else:
            shifted = step + shift
            tile = tl.where(shifted < last, shifted, shifted - (last - first))
        tle.dsa.copy(source + tile * INPUT + offsets, buffer, [INPUT])
        values = tl.gather(tle.dsa.to_tensor(buffer), local, 0)
        accumulator = tl.where(tile_id == tile, values, accumulator)
    tl.store(target + lane, accumulator, valid)


@triton.jit
def _gather_tle_fp32_checked(source, indices, target, flags, limit, count, INPUT: tl.constexpr,
                             BLOCK: tl.constexpr):
    """Validate before narrowing indices; gather only into a disposable output."""
    program = tl.program_id(0)
    lane = program * BLOCK + tl.arange(0, BLOCK)
    original = tl.load(indices + lane, lane < count, 0)
    in_range = (original >= 0) & (original < limit)
    bad = (lane < count) & ~in_range
    tl.store(flags + program, tl.max(bad.to(tl.int32), 0))
    _gather_tle_fp32_copy(source, target, limit, lane, original.to(tl.int32),
                          (lane < count) & in_range, program, INPUT, BLOCK, False)


def _uses_gather_fp32_tiles(source, limit, count):
    return (_TLE_PIPELINE_AVAILABLE and source.dtype == torch.float32
            and 2048 <= count <= 65536 and 65536 <= limit <= min(32 * count, 1 << 20)
            and (limit <= 131072 or (limit >= 262144 and count >= 8192))
            and limit % 32768 == 0 and source.data_ptr() % 16 == 0)


@triton.jit
def _copy_from_ub(source, indices, target, limit, count, INPUT: tl.constexpr, BLOCK: tl.constexpr,
                  PROGRAMS: tl.constexpr, INVERSE: tl.constexpr):
    PAYLOAD: tl.constexpr = tl.float16 if source.dtype.element_ty == tl.bfloat16 else source.dtype.element_ty
    source_lane = tl.arange(0, INPUT)
    data = tl.load(source + source_lane, source_lane < limit, 0).to(PAYLOAD, bitcast=True)
    for block_id in range(tl.program_id(0), tl.cdiv(count, BLOCK), PROGRAMS):
        lane = block_id * BLOCK + tl.arange(0, BLOCK)
        position = tl.load(indices + lane, lane < count, 0)
        if INVERSE:
            position = position - 1
        valid = (position >= 0) & (position < limit)
        value = tl.gather(data, tl.where(valid, position, 0).to(tl.int32), 0)
        tl.store(target + lane, tl.where(valid, value, 0).to(target.dtype.element_ty, bitcast=True), lane < count)


def _launch_ub_copy(source, indices, target, block, inverse):
    programs = min(48, triton.cdiv(target.numel(), block))
    _run_kernel(_copy_from_ub, programs, (source, indices, target), (source.numel(), target.numel()),
                (triton.next_power_of_2(source.numel()), block, programs, inverse))


@triton.jit
def _zero(target, size, start, stride, COMPONENTS: tl.constexpr, BLOCK: tl.constexpr,
          CONJUGATE: tl.constexpr, NEGATE: tl.constexpr):
    lane = start + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    for component in tl.static_range(COMPONENTS):
        if target.dtype.element_ty == tl.int64:
            zero = tl.full((), 0, tl.int64)
            if NEGATE:
                zero ^= tl.full((), _COMPLEX64_NEGATE, tl.int64)
            if CONJUGATE:
                zero ^= tl.full((), _COMPLEX64_IMAG_SIGN, tl.int64)
        elif NEGATE and target.dtype.element_ty.is_floating():
            zero = -0.0
        else:
            zero = 0
        tl.store(target + lane * stride + component, zero, lane < size)


@triton.jit
def _scatter_last_position(indices, inverse, count, limit, start, index_stride, base,
                           INDEX_NEGATE: tl.constexpr, BLOCK: tl.constexpr):
    lane = start + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    index = tl.load(indices + lane * index_stride, lane < count, 0)
    if INDEX_NEGATE:
        index = -index
    mask = (lane < count) & (index >= base) & (index < base + limit)
    tl.atomic_max(inverse + (index.to(tl.int32) - base), lane + 1, mask, sem="relaxed")


def _make_scatter_winners(indices, limit, negate=False, *, base=0, inverse=None):
    """Build a last-writer table without sorting or narrowing public indices."""
    if inverse is None:
        inverse = torch.empty(limit, dtype=torch.int32, device=indices.device)
    _run_kernel(_zero, triton.cdiv(limit, 1024), (inverse,), (limit, 0, 1), (1, 1024, False, False))
    block = 256
    chunk = block * 65535
    for start in range(0, indices.numel(), chunk):
        blocks = triton.cdiv(min(chunk, indices.numel() - start), block)
        _run_kernel(_scatter_last_position, blocks, (indices, inverse),
                    (indices.numel(), limit, start, indices.stride(0), base), (negate, block))
    return inverse


def _fits_scatter_inverse(limit, count, dtype):
    """Use at most 8 MiB for the dense FP16 table, with less scratch than hashing."""
    return limit <= _MAX_INVERSE_SIZE or (
        dtype == torch.float16 and limit <= min(2 * _MAX_INVERSE_SIZE, 4 * count)
    )


@triton.jit
def _hash_init(keys, positions, capacity, start, BLOCK: tl.constexpr):
    lane = start + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(keys + lane, -1, lane < capacity)
    tl.store(positions + lane, 0, lane < capacity)


@triton.jit
def _hash_slot(key, mask):
    mixed = (key.to(tl.uint32) * tl.full((), 2654435761, tl.uint32)) ^ (key.to(tl.uint32) >> 16)
    return mixed.to(tl.int32) & mask


@triton.jit
def _scatter_hash_insert(indices, keys, positions, slots, nnz, capacity, index_stride,
                         INDEX_NEGATE: tl.constexpr, BLOCK: tl.constexpr, MULTI_BATCH: tl.constexpr):
    tile = tl.program_id(0)
    stop = tl.cdiv(nnz, BLOCK) if MULTI_BATCH else tile + 1
    for batch in range(tile, stop, tl.num_programs(0)):
        lane = batch * BLOCK + tl.arange(0, BLOCK)
        active = lane < nnz
        index = tl.load(indices + lane * index_stride, active, 0)
        if INDEX_NEGATE:
            index = -index
        key = tl.where(active, index, -2).to(tl.int32)
        slot = _hash_slot(key, capacity - 1)
        pending = active
        while tl.sum(pending.to(tl.int32), 0) > 0:
            previous = tl.atomic_cas(
                keys + slot, tl.full((BLOCK,), -1, tl.int32), key, sem="relaxed"
            )
            claimed = (previous == -1) | (previous == key)
            pending = pending & ~claimed
            slot = tl.where(pending, (slot + 1) & (capacity - 1), slot)
        tl.atomic_max(positions + slot, lane + 1, active, sem="relaxed")
        tl.store(slots + lane, slot, active)


@triton.jit
def _scatter_hash_move(source, indices, slots, positions, target, nnz, start,
                       source_stride, index_stride, target_stride, COMPONENTS: tl.constexpr,
                       INDEX_NEGATE: tl.constexpr, VALUE_NEGATE: tl.constexpr,
                       CONJUGATE: tl.constexpr, PACKED_COMPLEX64: tl.constexpr,
                       BLOCK: tl.constexpr):
    lane = start + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    active = lane < nnz
    index = tl.load(indices + lane * index_stride, active, 0)
    if INDEX_NEGATE:
        index = -index
    slot = tl.load(slots + lane, active, 0)
    last = tl.load(positions + slot, active, 0)
    winner = active & (last == lane + 1)
    for component in tl.static_range(COMPONENTS):
        value = tl.load(source + lane * source_stride + component, winner, 0)
        if PACKED_COMPLEX64:
            if VALUE_NEGATE:
                value ^= tl.full((), _COMPLEX64_NEGATE, tl.int64)
            if CONJUGATE:
                value ^= tl.full((), _COMPLEX64_IMAG_SIGN, tl.int64)
        else:
            if VALUE_NEGATE:
                value = -value
            if CONJUGATE and COMPONENTS == 2 and component == 1:
                value = -value
        tl.store(target + index * target_stride + component, value, winner)


def _scatter_hash(source, indices, output, *, reset, index_negate,
                  value_negate, conjugate, conjugate_zero, negate_zero):
    nnz = indices.numel()
    capacity = triton.next_power_of_2(max(2, 2 * nnz))
    keys = torch.empty((capacity,), dtype=torch.int32, device=indices.device)
    positions = torch.empty_like(keys)
    slots = torch.empty((nnz,), dtype=torch.int32, device=indices.device)
    init_block = 1024
    init_chunk = init_block * _SCATTER_GRID_LIMIT
    for start in range(0, capacity, init_chunk):
        _hash_init[(triton.cdiv(min(init_chunk, capacity - start), init_block),)](
            keys, positions, capacity, start, BLOCK=init_block,
        )
    block = 256
    chunk = block * _SCATTER_GRID_LIMIT
    _scatter_hash_insert[(min(triton.cdiv(nnz, block), _SCATTER_GRID_LIMIT),)](
        indices, keys, positions, slots, nnz, capacity, indices.stride(0),
        INDEX_NEGATE=index_negate, BLOCK=block, MULTI_BATCH=nnz > chunk,
    )
    source_storage, source_stride, components = _storage(source)
    target_storage, target_stride, _ = _storage(output)
    packed_complex = source.dtype == torch.complex64
    if packed_complex:
        source_storage, target_storage = source.view(torch.int64), output.view(torch.int64)
    if reset:
        reset_block = 1024 if target_stride == components else 128
        reset_chunk = reset_block * _SCATTER_GRID_LIMIT
        for start in range(0, output.numel(), reset_chunk):
            count = min(reset_chunk, output.numel() - start)
            _run_kernel(
                _zero, triton.cdiv(count, reset_block), (target_storage,),
                (output.numel(), start, target_stride),
                (components, reset_block, conjugate_zero, negate_zero),
            )
    for start in range(0, nnz, chunk):
        count = min(chunk, nnz - start)
        _scatter_hash_move[(triton.cdiv(count, block),)](
            source_storage, indices, slots, positions, target_storage, nnz, start,
            source_stride, indices.stride(0), target_stride, components,
            INDEX_NEGATE=index_negate, VALUE_NEGATE=value_negate, CONJUGATE=conjugate,
            PACKED_COMPLEX64=packed_complex, BLOCK=block,
        )


@triton.jit
def _scatter_dense(source, inverse, target, size, source_stride, target_stride,
                   COMPONENTS: tl.constexpr, VALUE_NEGATE: tl.constexpr,
                   CONJUGATE: tl.constexpr, PACKED_COMPLEX64: tl.constexpr,
                   BLOCK: tl.constexpr, RESET: tl.constexpr = True):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    lane = offset // COMPONENTS
    component = offset % COMPONENTS
    position = tl.load(inverse + lane, lane < size, 0) - 1
    value = tl.load(source + position * source_stride + component, (lane < size) & (position >= 0), 0)
    if PACKED_COMPLEX64:
        if VALUE_NEGATE:
            value ^= tl.full((), _COMPLEX64_NEGATE, tl.int64)
        if CONJUGATE:
            value ^= tl.full((), _COMPLEX64_IMAG_SIGN, tl.int64)
    else:
        if VALUE_NEGATE:
            value = -value
        if CONJUGATE and COMPONENTS == 2:
            value = tl.where(component == 1, -value, value)
    write = lane < size
    if not RESET:
        write = write & (position >= 0)
    tl.store(target + lane * target_stride + component, value, write)


@triton.jit
def _scatter_complex64(source, inverse, target, size, VALUE_NEGATE: tl.constexpr,
                       CONJUGATE: tl.constexpr, BLOCK: tl.constexpr, FULL_BLOCKS: tl.constexpr):
    """Resolve the inverse map in one pass over packed 64-bit payloads."""
    lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if FULL_BLOCKS:
        position = tl.load(inverse + lane) - 1
        value = tl.load(source + position, position >= 0, 0)
        if VALUE_NEGATE:
            value ^= tl.full((), _COMPLEX64_NEGATE, tl.int64)
        if CONJUGATE:
            value ^= tl.full((), _COMPLEX64_IMAG_SIGN, tl.int64)
        tl.store(target + lane, value)
    else:
        position = tl.load(inverse + lane, lane < size, 0) - 1
        value = tl.load(source + position, position >= 0, 0)
        if VALUE_NEGATE:
            value ^= tl.full((), _COMPLEX64_NEGATE, tl.int64)
        if CONJUGATE:
            value ^= tl.full((), _COMPLEX64_IMAG_SIGN, tl.int64)
        tl.store(target + lane, value, lane < size)


def _launch(source, indices, output, order=None, reset=False, winners=None,
            conjugate=False, conjugate_zero=False, value_negate=False, index_negate=False,
            negate_zero=False, winner_base=0):
    limit = (winners.numel() if winners is not None else
             (source.numel() if order is None else output.numel()))
    topology = winners if winners is not None else (indices if order is None else order)
    source, source_stride, width = _storage(source)
    target, target_stride, _ = _storage(output)
    if reset:
        block = 1024 if target_stride == width else 128
        chunk = block * 65535
        for start in range(0, output.numel(), chunk):
            blocks = triton.cdiv(min(chunk, output.numel() - start), block)
            _run_kernel(_zero, blocks, (target,), (output.numel(), start, target_stride),
                        (width, block, conjugate_zero, negate_zero))
    block = 256 if indices.numel() >= 4096 else 128
    chunk = block * 65535
    for start in range(0, indices.numel(), chunk):
        blocks = triton.cdiv(min(chunk, indices.numel() - start), block)
        _run_kernel(_move, blocks, (source, indices, topology, target),
                    (indices.numel(), limit, start, source_stride, indices.stride(0), target_stride, winner_base),
                    (width, order is not None, block, winners is not None, conjugate,
                     value_negate, index_negate))


def _scatter_windowed(source, indices, output, limit, *, reset, index_negate,
                      value_negate, conjugate, conjugate_zero, negate_zero):
    """Resolve last writers using bounded scratch, without CAS probing."""
    scratch = torch.empty(min(limit, _SCATTER_WINDOW), dtype=torch.int32, device=indices.device)
    for base in range(0, limit, _SCATTER_WINDOW):
        size = min(_SCATTER_WINDOW, limit - base)
        winners = _make_scatter_winners(indices, size, negate=index_negate,
                                        base=base, inverse=scratch[:size])
        _launch(source, indices, output, reset=reset and base == 0, winners=winners,
                conjugate=conjugate, conjugate_zero=conjugate_zero, value_negate=value_negate,
                index_negate=index_negate, negate_zero=negate_zero, winner_base=base)


def _shares_storage(first, second):
    return first.untyped_storage().data_ptr() == second.untyped_storage().data_ptr()


def _remember_gather_launch(source, indices, out, kernel, blocks, scalars, constants, packed):
    """Bind the launch geometry, but never retain input/output buffers or stream handles."""
    if not (type(source) is type(indices) is type(out) is torch.Tensor):
        return
    limit, count = scalars
    index_ptr = indices.data_ptr()
    if ((source.data_ptr() | index_ptr | out.data_ptr()) & 15
            or not _GATHER_RANGE_CACHE.get((indices,), (limit,))):
        return
    active = driver.active
    device = source.device
    try:
        import torch_npu
        from triton.backends.ascend import utils as ascend_utils
    except ImportError:
        return
    raw_stream = getattr(torch_npu._C, "_npu_getCurrentRawStreamNoWait", None)
    if raw_stream is None or getattr(ascend_utils, "backend_policy", None) != "torch_npu":
        return
    current_device = getattr(torch_npu._C, "_npu_getDevice", torch.npu.current_device)
    launcher, function, metadata = packed
    output_bytes = count * out.element_size()
    index_bytes = count * indices.element_size()
    source_bytes = limit * source.element_size()
    _GATHER_LAUNCH_CACHE[id(indices)] = (
        ref(indices), indices._version, index_ptr, indices.dtype, source.dtype, device, device.index,
        (limit,), (count,), active, ascend_utils, raw_stream, current_device, kernel, launcher,
        (blocks, 1, 1), (function, metadata, None, None, None), (*scalars, *constants),
        source_bytes, index_bytes, -output_bytes,
    )
    if len(_GATHER_LAUNCH_CACHE) > 8:
        _GATHER_LAUNCH_CACHE.popitem(last=False)


def try_gather_cached(source, indices, out):
    """Reuse a checked index and compiled launch on the current Torch-NPU stream."""
    plan = _GATHER_LAUNCH_CACHE.get(id(indices))
    if plan is None or type(source) is not torch.Tensor or type(out) is not torch.Tensor:
        return False
    (index_ref, version, index_ptr, index_dtype, dtype, device, device_id, source_shape, out_shape,
     active, ascend_utils, raw_stream, current_device, kernel, launcher, grid, launch_metadata, tail,
     source_bytes, index_bytes, neg_output_bytes) = plan
    if (index_ref() is not indices or indices._version != version
            or source.dtype != dtype or out.dtype != dtype or indices.dtype != index_dtype
            or source.device != device or out.device != device or indices.device != device
            or source.shape != source_shape or out.shape != out_shape or indices.shape != out_shape
            or not source.is_contiguous() or not out.is_contiguous() or not indices.is_contiguous()
            or source.is_neg() or indices.is_neg() or out.is_neg()
            or ((source.requires_grad or out.requires_grad) and torch.is_grad_enabled())):
        return False
    source_ptr, out_ptr = source.data_ptr(), out.data_ptr()
    if (indices.data_ptr() != index_ptr or (source_ptr | out_ptr) & 15
            or neg_output_bytes < out_ptr - source_ptr < source_bytes
            or neg_output_bytes < out_ptr - index_ptr < index_bytes
            or driver.active is not active or ascend_utils.backend_policy != "torch_npu"
            or current_device() != device_id or _jit_instrumented(kernel)
            or getattr(kernel, "launch_metadata", None) or _launch_hooks_active(triton.knobs.runtime)):
        return False
    launcher(*grid, raw_stream(device_id), *launch_metadata, source_ptr, index_ptr, out_ptr, *tail)
    torch.autograd.graph.increment_version(out)
    return True


@triton.jit
def _copy_index_vector(source, target, count, start, source_stride, target_stride,
                       COMPONENTS: tl.constexpr, BLOCK: tl.constexpr,
                       NEGATE: tl.constexpr = False, CONJUGATE: tl.constexpr = False,
                       PACKED: tl.constexpr = False):
    lane = start + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    for component in tl.static_range(COMPONENTS):
        value = tl.load(source + lane * source_stride + component, lane < count, 0)
        if PACKED:
            if NEGATE:
                value ^= tl.full((), _COMPLEX64_NEGATE, tl.int64)
            if CONJUGATE:
                value ^= tl.full((), _COMPLEX64_IMAG_SIGN, tl.int64)
        elif NEGATE:
            value = -value
        tl.store(target + lane * target_stride + component, value, lane < count)


def _copy_vector(source, target, *, negate=False, conjugate=False):
    count = source.numel()
    packed = source.dtype == torch.complex64
    source, source_stride, components = _storage(source)
    target, target_stride, _ = _storage(target)
    block = 256
    chunk = block * 65535
    for start in range(0, count, chunk):
        _run_kernel(_copy_index_vector, triton.cdiv(min(chunk, count - start), block),
                    (source, target), (count, start, source_stride, target_stride),
                    (components, block, negate, conjugate, packed))


def _write_output_vector(source, out):
    if torch.is_grad_enabled() and out.requires_grad:
        return out.copy_(source)
    if out.numel() > 1 and out.stride(0) == 0:
        raise RuntimeError("output has overlapping elements")
    negate = out.is_neg()
    target = _without_negative_view(out)
    conjugate = target.is_conj()
    _copy_vector(source, target.conj() if conjugate else target, negate=negate, conjugate=conjugate)
    torch.autograd.graph.increment_version(out)
    return out


def _snapshot(source):
    target = torch.empty(source.shape, dtype=source.dtype, device=source.device)
    _copy_vector(source, target)
    return target


def gather(source, indices, out=None):
    source_conj = source.is_conj()
    out_conj = out is not None and out.is_conj()
    source = source.conj() if source_conj else source
    physical_out = out.conj() if out_conj else out
    limit = source.numel()
    use_real_gather = source.dtype in _GATHER_DTYPES
    count = indices.numel()
    temporary = out is None or _shares_storage(source, out) or _shares_storage(indices, out)
    contiguous = (use_real_gather and 0 < count <= 65535 * 128 and source.is_contiguous()
                  and indices.is_contiguous() and (temporary or out.is_contiguous()))
    grid_stride = (count >= 32768 and (use_real_gather or source.dtype == torch.complex64)
                   and source.is_contiguous() and indices.is_contiguous()
                   and (temporary or out.is_contiguous()) and source_conj == out_conj)
    fused_limit = 16384 if temporary else (4096 if indices.dtype == torch.int32 else 1024)
    fuse = contiguous and 16384 < limit and count <= fused_limit
    if (not grid_stride and contiguous and out is None and indices.dtype == torch.int64 and count > fused_limit
            and limit >= 262144 and _uses_gather_fp32_tiles(source, limit, count)):
        fuse = True
    validation = False
    if use_real_gather:
        if not fuse:
            validation = _validate_gather_range(indices, limit, count)
    else:
        _checked_maximum(indices, limit)
    output = torch.empty(count, device=source.device, dtype=source.dtype) if temporary else physical_out
    if fuse:
        validation = _validate_gather_range(indices, limit, count, fused=(source, output, not temporary))
    gathered = validation is True
    if grid_stride:
        payload, _, _ = _storage(source)
        target, _, _ = _storage(output)
        if source.dtype == torch.float32:
            _gather_grid_stride_fp32[(40,)](payload, indices, target, count, BLOCK=256,
                                            enable_auto_blockify=False)
        else:
            _gather_grid_stride[(40,)](payload, indices, target, count, BLOCK=256,
                                      enable_auto_blockify=False)
    elif not gathered and contiguous:
        if 1024 <= limit <= 16384 and count <= 4096:
            _launch_ub_copy(source, indices, output, 256, False)
        else:
            power_of_two_input = (limit > 0 and (limit & (limit - 1)) == 0)
            if _uses_gather_fp32_tiles(source, limit, count):
                short_input = limit <= 131072
                block = (64 if count <= 2048 else 256) if short_input else (512 if count < 32768 else 2048)
                kernel = _gather_tle_fp32
                constants = (32768, block, short_input, power_of_two_input and count % block == 0)
            elif 8192 <= count <= 65536 and 65536 <= limit <= min(32 * count, 1 << 20):
                kernel = _gather_tle_pipeline if _TLE_PIPELINE_AVAILABLE else _gather_tiled
                block = 512 if count < 32768 else 2048
                if not _TLE_PIPELINE_AVAILABLE and source.dtype == torch.float32:
                    block = min(block, 1024)
                input_tile = 16384
                if (_TLE_PIPELINE_AVAILABLE and block == 2048 and source.element_size() <= 2
                        and limit >= 524288 and limit % 32768 == 0 and source.data_ptr() % 16 == 0):
                    input_tile = 32768
                constants = (input_tile, block)
            else:
                kernel = _gather_contiguous
                specialize = source.dtype in (torch.float32, torch.bfloat16)
                block = 128 if count >= (2048 if specialize else 32768) else 64
                constants = (block, specialize and power_of_two_input and count % block == 0)
            blocks, scalars = triton.cdiv(count, block), (limit, count)
            packed = _run_kernel(kernel, blocks, (source, indices, output), scalars, constants)
            if packed is not None and not temporary and validation is _GATHER_RANGE_REUSED:
                _remember_gather_launch(source, indices, output, kernel, blocks, scalars, constants, packed)
    elif not gathered:
        _launch(source, indices, output, conjugate=source_conj != out_conj)
    if out is None:
        return output
    if output is not physical_out:
        _copy_vector(output, physical_out)
    if count or output is not physical_out:
        torch.autograd.graph.increment_version(out)
    return out


def scatter(source, indices, output, reset, *, source_negative=False, indices_negative=False,
            output_negative=False):
    cacheable = _cacheable(indices) and not indices_negative
    size = output.numel()
    count = indices.numel()
    maximum = _checked_maximum(indices, size, cacheable, negate=indices_negative)
    stream = driver.active.get_current_stream(indices.device.index) if cacheable else None
    source_conj, output_conj = source.is_conj(), output.is_conj()
    source = source.conj() if source_conj else source
    output = output.conj() if output_conj else output
    conjugate = source_conj != output_conj
    value_negate = source_negative != output_negative
    if _shares_storage(source, output):
        source = _snapshot(source)
    aliases_indices = _shares_storage(indices, output)
    fast_dtype = source.dtype not in (torch.float64, torch.complex128)
    dense_layout = (output.is_contiguous() and indices.is_contiguous() and source.is_contiguous()
                    and not aliases_indices and fast_dtype and not conjugate
                    and not output_conj and not output_negative)
    dense_reset = cacheable and reset and 0 < size <= _MAX_INVERSE_SIZE and count <= size and dense_layout
    dense_fp16 = (source.dtype == torch.float16 and size > _MAX_INVERSE_SIZE and dense_layout
                  and _fits_scatter_inverse(size, count, source.dtype))
    limit = size if dense_reset or dense_fp16 else maximum + 1
    winner_key = (limit, stream)
    use_winners = fast_dtype and bool(count) and _fits_scatter_inverse(limit, count, source.dtype)
    reuse_winners = use_winners and cacheable and not aliases_indices
    winners = _INVERSE_CACHE.get((indices,), winner_key) if reuse_winners and not indices_negative else None
    if dense_fp16 and winners is None:
        winners = _make_scatter_winners(indices, limit, negate=indices_negative)
        if reuse_winners:
            _INVERSE_CACHE.put((indices,), winner_key, winners)
    inverse = winners if dense_reset or dense_fp16 else None
    if inverse is not None and source.dtype == torch.int8 and source.numel() <= 65536 and not value_negate:
        _launch_ub_copy(source, inverse, output, 1024, True)
    elif inverse is not None and source.dtype == torch.complex64 and size <= 131072:
        block = 128 if size <= 32768 else 256
        _run_kernel(_scatter_complex64, triton.cdiv(size, block),
                    (source.view(torch.int64), inverse, output.view(torch.int64)),
                    (size,), (value_negate, conjugate, block, size % block == 0))
    elif inverse is not None:
        values, source_stride, width = _storage(source)
        target, target_stride, _ = _storage(output)
        block = 1024
        _run_kernel(_scatter_dense, triton.cdiv(size * width, block), (values, inverse, target),
                    (size, source_stride, target_stride),
                    (width, value_negate, conjugate, source.dtype == torch.complex64, block, reset))
    elif use_winners or not indices.numel():
        if use_winners and winners is None:
            winners = _make_scatter_winners(indices, limit, negate=indices_negative)
            if reuse_winners and not indices_negative:
                _INVERSE_CACHE.put((indices,), winner_key, winners)
        if aliases_indices:
            indices = _snapshot(indices)
        _launch(source, indices, output, reset=reset, winners=winners,
                conjugate=conjugate, conjugate_zero=output_conj,
                value_negate=value_negate, index_negate=indices_negative, negate_zero=output_negative)
    elif fast_dtype:
        if aliases_indices:
            indices = _snapshot(indices)
        _scatter_windowed(source, indices, output, limit, reset=reset,
                          index_negate=indices_negative, value_negate=value_negate,
                          conjugate=conjugate, conjugate_zero=output_conj, negate_zero=output_negative)
    else:
        if aliases_indices:
            indices = _snapshot(indices)
        _scatter_hash(source, indices, output, reset=reset,
                      index_negate=indices_negative, value_negate=value_negate,
                      conjugate=conjugate, conjugate_zero=output_conj, negate_zero=output_negative)
    if indices.numel() or (reset and size):
        torch.autograd.graph.increment_version(output)
