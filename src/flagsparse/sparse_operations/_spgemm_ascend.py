"""Bounded row-local symbolic plans and live numerical Ascend SpGEMM."""

import torch
import triton
import triton.language as tl


MAX_ROW_PRODUCTS = 4096
MAX_PRODUCTS = 128 * 1024 * 1024
MAX_PROGRAMS = 65535
NATIVE_NUMERIC_THRESHOLD = 4096
MIN_PADDED_PRODUCTS = 65536
MAX_FLAT_PRODUCTS = 65536


@triton.jit
def _expand_rows(
    a_columns, a_pointer, b_columns, b_pointer,
    prefix, row_pointer, rows, sorted_columns, product_a, product_b,
    N_ROWS, SEARCH_STEPS: tl.constexpr,
    TILE_ROWS: tl.constexpr, BLOCK: tl.constexpr, LANES: tl.constexpr,
    SEARCH_BLOCK: tl.constexpr,
):
    row_offsets = tl.program_id(0) * TILE_ROWS + tl.arange(0, TILE_ROWS)
    selected_rows = tl.minimum(row_offsets, N_ROWS - 1)
    row = tl.load(rows + selected_rows)
    start = tl.load(a_pointer + row).to(tl.int32)
    stop = tl.load(a_pointer + row + 1).to(tl.int32)
    base = tl.load(row_pointer + row).to(tl.int32)
    end = tl.load(row_pointer + row + 1).to(tl.int32)
    if SEARCH_BLOCK <= 256:
        source_lane = tl.arange(0, SEARCH_BLOCK)
        source_position = start[:, None] + source_lane[None, :]
        source_valid = source_position < stop[:, None]
        local_prefix = tl.load(prefix + source_position, source_valid, 0).to(tl.int32)
        local_boundary = tl.load(prefix + source_position + 1, source_valid, 0).to(tl.int32)
        local_columns = tl.load(a_columns + source_position, source_valid, 0)
        local_starts = tl.load(b_pointer + local_columns).to(tl.int32)
    lane = tl.program_id(1) * LANES + tl.arange(0, LANES)
    valid = (row_offsets[:, None] < N_ROWS) & (lane[None, :] < (end - base)[:, None])
    product = base[:, None] + tl.minimum(lane[None, :], (end - base - 1)[:, None])
    lower = tl.full((TILE_ROWS, LANES), 0, tl.int32)
    upper = tl.broadcast_to((stop - start)[:, None], (TILE_ROWS, LANES))
    for step in tl.static_range(SEARCH_STEPS):
        middle = (lower + upper) // 2
        probe = tl.minimum(middle, (stop - start - 1)[:, None])
        if SEARCH_BLOCK <= 256:
            boundary = tl.gather(local_boundary.to(tl.float32, bitcast=True), probe, 1).to(tl.int32, bitcast=True)
        else:
            boundary = tl.load(prefix + start[:, None] + probe + 1).to(tl.int32)
        advance = (middle < (stop - start)[:, None]) & (boundary <= product)
        lower = tl.where(advance, middle + 1, lower)
        upper = tl.where(advance, upper, middle)
    if SEARCH_BLOCK <= 256:
        second = tl.gather(local_starts.to(tl.float32, bitcast=True), lower, 1).to(tl.int32, bitcast=True)
        preceding = tl.gather(local_prefix.to(tl.float32, bitcast=True), lower, 1).to(tl.int32, bitcast=True)
    else:
        inner = tl.load(a_columns + start[:, None] + lower)
        second = tl.load(b_pointer + inner).to(tl.int32)
        preceding = tl.load(prefix + start[:, None] + lower).to(tl.int32)
    lower = lower + start[:, None]
    second = second + product - preceding
    column = tl.load(b_columns + second)
    column = tl.where(valid, column, 2147483647)
    tl.store(sorted_columns + selected_rows[:, None] * BLOCK + lane[None, :], column.to(tl.float32),
             (row_offsets[:, None] < N_ROWS) & (lane[None, :] < BLOCK))
    tl.store(product_a + base[:, None] + lane[None, :], lower, valid)
    tl.store(product_b + base[:, None] + lane[None, :], second, valid)


@triton.jit
def _unique_rows(
    row_pointer, rows, sorted_columns, sorted_positions, unique_columns, counts, unique_starts,
    source_a, source_b, product_a, product_b, product_destination,
    N_ROWS, TILE_ROWS: tl.constexpr, BLOCK: tl.constexpr,
):
    row_offsets = tl.program_id(0) * TILE_ROWS + tl.arange(0, TILE_ROWS)
    selected_rows = tl.minimum(row_offsets, N_ROWS - 1)
    row = tl.load(rows + selected_rows)
    base = tl.load(row_pointer + row).to(tl.int32)
    end = tl.load(row_pointer + row + 1).to(tl.int32)
    lane = tl.arange(0, BLOCK)
    valid = (row_offsets[:, None] < N_ROWS) & (lane[None, :] < (end - base)[:, None])
    ordered = tl.load(sorted_columns + selected_rows[:, None] * BLOCK + lane[None, :]).to(tl.int32)
    previous = tl.gather(ordered.to(tl.float32, bitcast=True),
                         tl.broadcast_to(tl.maximum(lane - 1, 0)[None, :], (TILE_ROWS, BLOCK)), 1).to(tl.int32, bitcast=True)
    heads = valid & ((lane[None, :] == 0) | (ordered != previous))
    ranks = tl.cumsum(heads.to(tl.int32), 1) - 1
    tl.store(unique_columns + base[:, None] + tl.maximum(ranks, 0), ordered, heads)
    tl.store(counts + row, tl.sum(heads.to(tl.int32), 1), row_offsets < N_ROWS)
    position = tl.load(sorted_positions + selected_rows[:, None] * BLOCK + lane[None, :]).to(tl.int32)
    local_first = tl.load(source_a + base[:, None] + lane[None, :], valid, 0)
    local_second = tl.load(source_b + base[:, None] + lane[None, :], valid, 0)
    first = tl.gather(local_first.to(tl.float32, bitcast=True), position, 1).to(tl.int32, bitcast=True)
    second = tl.gather(local_second.to(tl.float32, bitcast=True), position, 1).to(tl.int32, bitcast=True)
    tl.store(product_a + base[:, None] + lane[None, :], first, valid)
    tl.store(product_b + base[:, None] + lane[None, :], second, valid)
    tl.store(product_destination + base[:, None] + lane[None, :], ranks, valid)
    tl.store(unique_starts + base[:, None] + tl.maximum(ranks, 0), base[:, None] + lane[None, :], heads)


@triton.jit
def _unique_wide_row(
    row_pointer, rows, sorted_columns, sorted_positions, unique_columns, counts, unique_starts,
    source_a, source_b, product_a, product_b, product_destination,
    BLOCK: tl.constexpr,
):
    row_offset = tl.program_id(0)
    row = tl.load(rows + row_offset)
    base = tl.load(row_pointer + row).to(tl.int32)
    end = tl.load(row_pointer + row + 1).to(tl.int32)
    lane = tl.arange(0, BLOCK)
    valid = lane < end - base
    ordered = tl.load(sorted_columns + row_offset * BLOCK + lane, valid, 2147483647).to(tl.int32)
    previous = tl.gather(ordered.to(tl.float32, bitcast=True), tl.maximum(lane - 1, 0), 0).to(tl.int32, bitcast=True)
    heads = valid & ((lane == 0) | (ordered != previous))
    ranks = tl.cumsum(heads.to(tl.int32), 0) - 1
    tl.store(unique_columns + base + ranks, ordered, heads)
    tl.store(counts + row, tl.sum(heads.to(tl.int32), 0))
    position = tl.load(sorted_positions + row_offset * BLOCK + lane, valid, 0).to(tl.int32)
    local_first = tl.load(source_a + base + lane, valid, 0)
    local_second = tl.load(source_b + base + lane, valid, 0)
    first = tl.gather(local_first.to(tl.float32, bitcast=True), position, 0).to(tl.int32, bitcast=True)
    second = tl.gather(local_second.to(tl.float32, bitcast=True), position, 0).to(tl.int32, bitcast=True)
    tl.store(product_a + base + lane, first, valid)
    tl.store(product_b + base + lane, second, valid)
    tl.store(product_destination + base + lane, ranks, valid)
    tl.store(unique_starts + base + ranks, base + lane, heads)


@triton.jit
def _finalize_rows(
    row_pointer, rows, unique_columns, unique_starts, product_pointer, output_pointer, output_columns,
    product_rank, product_destination, N_ROWS,
    TILE_ROWS: tl.constexpr, LANES: tl.constexpr, NATIVE: tl.constexpr,
):
    row_offsets = tl.program_id(0) * TILE_ROWS + tl.arange(0, TILE_ROWS)
    selected_rows = tl.minimum(row_offsets, N_ROWS - 1)
    row = tl.load(rows + selected_rows)
    base = tl.load(row_pointer + row).to(tl.int32)
    end = tl.load(row_pointer + row + 1).to(tl.int32)
    output_start = tl.load(output_pointer + row).to(tl.int32)
    output_end = tl.load(output_pointer + row + 1).to(tl.int32)
    lane = tl.program_id(1) * LANES + tl.arange(0, LANES)
    output_valid = (row_offsets[:, None] < N_ROWS) & (lane[None, :] < (output_end - output_start)[:, None])
    unique = tl.load(unique_columns + base[:, None] + lane[None, :], output_valid, 0)
    tl.store(output_columns + output_start[:, None] + lane[None, :], unique, output_valid)
    position = base[:, None] + lane[None, :]
    if NATIVE:
        product_valid = (row_offsets[:, None] < N_ROWS) & (lane[None, :] < (end - base)[:, None])
        rank = tl.load(product_rank + position, product_valid, 0)
        tl.store(product_destination + position, output_start[:, None] + rank, product_valid)
    else:
        product_start = tl.load(unique_starts + position, output_valid, 0)
        tl.store(product_pointer + output_start[:, None] + lane[None, :], product_start, output_valid)


@triton.jit
def _numeric_segments(
    a_values, b_values, product_a, product_b, product_pointer, output_rows, output_values,
    N_OUTPUTS, COMPLEX: tl.constexpr, ROWS: tl.constexpr,
    LANES: tl.constexpr, STEPS: tl.constexpr,
):
    offsets = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    selected = tl.minimum(offsets, N_OUTPUTS - 1)
    destination = tl.load(output_rows + selected)
    start = tl.load(product_pointer + destination)
    end = tl.load(product_pointer + destination + 1)
    lane = tl.program_id(1) * LANES + tl.arange(0, LANES)
    position = start[:, None] + tl.minimum(lane[None, :], (end - start - 1)[:, None])
    valid = lane[None, :] < (end - start)[:, None]
    first = tl.load(product_a + position)
    second = tl.load(product_b + position)
    if COMPLEX:
        first_real = tl.load(a_values + first * 2)
        first_imag = tl.load(a_values + first * 2 + 1)
        second_real = tl.load(b_values + second * 2)
        second_imag = tl.load(b_values + second * 2 + 1)
        real = first_real * second_real - first_imag * second_imag
        imag = first_real * second_imag + first_imag * second_real
        result = tl.sum(tl.where(valid, real, 0.), 1)
        imaginary = tl.sum(tl.where(valid, imag, 0.), 1)
    else:
        first_value = tl.load(a_values + first)
        second_value = tl.load(b_values + second)
        result = tl.sum(tl.where(valid, first_value * second_value, 0.), 1)
    if STEPS > 1:
        destination = offsets * STEPS + tl.program_id(1)
    if COMPLEX:
        tl.store(output_values + destination * 2, result, offsets < N_OUTPUTS)
        tl.store(output_values + destination * 2 + 1, imaginary, offsets < N_OUTPUTS)
    else:
        tl.store(output_values + destination, result, offsets < N_OUTPUTS)


@triton.jit
def _finish_segments(partials, output_rows, output_values,
                     COMPLEX: tl.constexpr, STEPS: tl.constexpr):
    offset = tl.program_id(0)
    destination = tl.load(output_rows + offset)
    position = offset * STEPS + tl.arange(0, STEPS)
    if COMPLEX:
        real = tl.load(partials + position * 2)
        imag = tl.load(partials + position * 2 + 1)
        tl.store(output_values + destination * 2, tl.sum(real, 0))
        tl.store(output_values + destination * 2 + 1, tl.sum(imag, 0))
    else:
        values = tl.load(partials + position)
        tl.store(output_values + destination, tl.sum(values, 0))


def prepare_structure(a_columns, a_pointer, b_pointer):
    from ._spgemm_ascend_padded import prefix_sum

    if max(int(a_pointer[-1].item()), int(b_pointer[-1].item())) >= 2**30:
        return None
    right_degrees = (b_pointer[1:] - b_pointer[:-1]).to(torch.int32)
    lengths = right_degrees.index_select(0, a_columns)
    total = int(torch.sum(lengths, dtype=torch.int64).item())
    if total > MAX_PRODUCTS:
        return None
    scratch = []
    prefix = prefix_sum(lengths, scratch)
    row_pointer = prefix.index_select(0, a_pointer)
    work = row_pointer[1:] - row_pointer[:-1]
    maximum = int(work.max().item()) if work.numel() else 0
    if maximum > MAX_ROW_PRODUCTS:
        return None
    groups = []
    lower = 0
    block = 16
    while lower < maximum:
        rows = torch.nonzero((work > lower) & (work <= block), as_tuple=False).flatten()
        if rows.numel():
            tile_rows = max(2, min(16, 512 // block))
            column_tiles = triton.cdiv(block, min(block, 256))
            chunk_rows = (MAX_PROGRAMS // column_tiles) * tile_rows
            if block >= 2048:
                chunk_rows = min(MAX_PROGRAMS, chunk_rows)
            for subset in rows.split(chunk_rows):
                groups.append((subset, block, tile_rows))
        lower, block = block, block * 2
    degrees = a_pointer[1:] - a_pointer[:-1]
    max_degree = int(degrees.max().item()) if degrees.numel() else 0
    return dict(prefix=prefix, row_pointer=row_pointer, work=work, groups=groups,
                total=total, search_steps=max_degree.bit_length(), search_block=triton.next_power_of_2(max(1, max_degree)))


def _prepare_flat_native(prepared):
    """Build the destination map from sorted CSR keys without scatter writes."""
    from ._spgemm_symbolic import build_symbolic

    plan = prepared.ascend_plan
    left, right, product_pointer, columns, pointer, _ = build_symbolic(
        prepared, MAX_FLAT_PRODUCTS,
    )
    destination = torch.repeat_interleave(
        torch.arange(columns.numel(), dtype=torch.int32, device=columns.device),
        product_pointer.diff(), output_size=plan['total'],
    )
    plan.update(product_a=left, product_b=right, product_destination=destination,
                output_columns=columns, output_pointer=pointer)


def prepare_symbolic(prepared, *, reusable=True):
    plan = prepared.ascend_plan
    if plan['total'] >= MIN_PADDED_PRODUCTS:
        from ._spgemm_ascend_padded import prepare

        padded = prepare(prepared, reusable=reusable)
        if padded is not None:
            plan.update(padded=padded, output_columns=padded['columns'], output_pointer=padded['pointer'])
            return
    if NATIVE_NUMERIC_THRESHOLD <= plan['total'] <= MAX_FLAT_PRODUCTS:
        _prepare_flat_native(prepared)
        return
    device = prepared.a_data.device
    unique_columns = torch.empty(plan["total"], dtype=torch.int32, device=device)
    counts = torch.zeros(prepared.n_rows, dtype=torch.int64, device=device)
    product_a = torch.empty(plan["total"], dtype=torch.int32, device=device)
    product_b = torch.empty_like(product_a)
    product_rank = torch.empty_like(product_a)
    unique_starts = torch.empty_like(product_a)
    source_a = torch.empty_like(product_a)
    source_b = torch.empty_like(product_a)
    scratch_buffers = []
    for rows, block, tile_rows in plan["groups"]:
        lanes = min(block, 256)
        expanded_columns = torch.empty((rows.numel(), block), dtype=torch.float32, device=device)
        _expand_rows[(triton.cdiv(rows.numel(), tile_rows), triton.cdiv(block, lanes))](
            prepared.a_indices, prepared.a_indptr, prepared.b_indices, prepared.b_indptr,
            plan["prefix"], plan["row_pointer"], rows, expanded_columns, source_a, source_b,
            rows.numel(), plan["search_steps"], tile_rows, block, lanes, plan["search_block"],
        )
        sorted_columns, sorted_positions = torch.sort(expanded_columns, dim=-1, descending=False)
        if block >= 2048:
            _unique_wide_row[(rows.numel(),)](
                plan["row_pointer"], rows, sorted_columns, sorted_positions,
                unique_columns, counts, unique_starts, source_a, source_b, product_a, product_b, product_rank, block,
            )
        else:
            _unique_rows[(triton.cdiv(rows.numel(), tile_rows),)](
                plan["row_pointer"], rows, sorted_columns, sorted_positions,
                unique_columns, counts, unique_starts, source_a, source_b, product_a, product_b, product_rank,
                rows.numel(), tile_rows, block,
            )
        scratch_buffers.append((expanded_columns, sorted_columns, sorted_positions))
        del expanded_columns, sorted_columns, sorted_positions
    output_pointer = torch.zeros(prepared.n_rows + 1, dtype=torch.int64, device=device)
    output_pointer[1:] = torch.cumsum(counts, 0)
    output_nnz = int(output_pointer[-1].item())
    scratch_buffers.clear()
    output_columns = torch.empty(output_nnz, dtype=torch.int32, device=device)
    native = plan["total"] >= NATIVE_NUMERIC_THRESHOLD
    product_destination = torch.empty_like(product_rank) if native else None
    product_pointer = None if native else torch.empty(output_nnz + 1, dtype=torch.int32, device=device)
    if product_pointer is not None:
        product_pointer[-1] = plan["total"]
    for rows, block, tile_rows in plan["groups"]:
        lanes = min(block, 256)
        _finalize_rows[(triton.cdiv(rows.numel(), tile_rows), triton.cdiv(block, lanes))](
            plan["row_pointer"], rows, unique_columns, unique_starts, product_pointer, output_pointer, output_columns,
            product_rank, product_rank if product_destination is None else product_destination,
            rows.numel(), tile_rows, lanes, native, multibuffer=False,
        )
    numeric_groups = []
    lower, block = 0, 1
    multiplicity = product_pointer[1:] - product_pointer[:-1] if product_pointer is not None else None
    maximum = int(multiplicity.max().item()) if output_nnz and multiplicity is not None else 0
    while lower < maximum:
        outputs = torch.nonzero((multiplicity > lower) & (multiplicity <= block), as_tuple=False).flatten().to(torch.int32)
        tile_rows = max(2, min(512, 1024 // block))
        for subset in outputs.split(max(1, MAX_PROGRAMS // triton.cdiv(block, 256)) * tile_rows):
            if subset.numel():
                numeric_groups.append((subset, tile_rows, block))
        lower, block = block, block * 2
    torch.npu.current_stream(device).synchronize()
    plan.update(product_a=product_a, product_b=product_b, product_pointer=product_pointer,
                product_destination=product_destination,
                numeric_groups=numeric_groups,
                output_columns=output_columns, output_pointer=output_pointer)


def _segmented_values(prepared):
    plan = prepared.ascend_plan
    device, dtype = prepared.a_data.device, prepared.a_data.dtype
    output_values = torch.empty(plan["output_columns"].numel(), dtype=dtype, device=device)
    if plan["total"]:
        complex_values = dtype.is_complex
        first = torch.view_as_real(prepared.a_data) if complex_values else prepared.a_data
        second = torch.view_as_real(prepared.b_data) if complex_values else prepared.b_data
        output = torch.view_as_real(output_values) if complex_values else output_values
        for outputs, tile_rows, block in plan["numeric_groups"]:
            steps = triton.cdiv(block, 256)
            partials = torch.empty(outputs.numel() * steps, dtype=dtype, device=device) if steps > 1 else output_values
            target = torch.view_as_real(partials) if complex_values else partials
            _numeric_segments[(triton.cdiv(outputs.numel(), tile_rows), steps)](
                first, second, plan["product_a"], plan["product_b"], plan["product_pointer"], outputs, target,
                outputs.numel(), complex_values, tile_rows, min(block, 256), steps,
                enable_fp_fusion=False,
            )
            if steps > 1:
                _finish_segments[(outputs.numel(),)](
                    target, outputs, output, complex_values, steps,
                )
                torch.npu.current_stream(device).synchronize()
    return output_values


@triton.jit
def _atomic_products(first, second, product_a, product_b, destinations, output, total, offset,
                     BLOCK: tl.constexpr, COMPLEX: tl.constexpr):
    lanes = offset + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = lanes < total
    left = tl.load(product_a + lanes, valid, 0).to(tl.int32)
    right = tl.load(product_b + lanes, valid, 0).to(tl.int32)
    dest = tl.load(destinations + lanes, valid, 0).to(tl.int32)
    if COMPLEX:
        left_re = tl.load(first + left * 2, valid, 0)
        left_im = tl.load(first + left * 2 + 1, valid, 0)
        right_re = tl.load(second + right * 2, valid, 0)
        right_im = tl.load(second + right * 2 + 1, valid, 0)
        tl.atomic_add(output + dest * 2, left_re * right_re - left_im * right_im, valid, sem="relaxed")
        tl.atomic_add(output + dest * 2 + 1, left_re * right_im + left_im * right_re, valid, sem="relaxed")
    else:
        value = tl.load(first + left, valid, 0) * tl.load(second + right, valid, 0)
        tl.atomic_add(output + dest, value, valid, sem="relaxed")


def _flat_triton_values(prepared):
    from ._ascend_spmx import _zero

    plan = prepared.ascend_plan
    first, second = prepared.a_data, prepared.b_data
    values = torch.empty(plan["output_columns"].numel(), dtype=first.dtype, device=first.device)
    complex_values = first.is_complex()
    output = values
    if complex_values:
        first = torch.view_as_real(first.resolve_conj())
        second = torch.view_as_real(second.resolve_conj())
        output = torch.view_as_real(values)
    block = 128
    chunk = block * MAX_PROGRAMS
    size = output.numel()
    for offset in range(0, size, chunk):
        _zero[(triton.cdiv(min(chunk, size - offset), block),)](output, size, offset, BLOCK=block)
    total = plan["total"]
    for offset in range(0, total, chunk):
        _atomic_products[(triton.cdiv(min(chunk, total - offset), block),)](
            first, second, plan["product_a"], plan["product_b"], plan["product_destination"],
            output, total, offset, BLOCK=block, COMPLEX=complex_values,
        )
    return values


def compute(prepared, *, copy_structure=True):
    plan = prepared.ascend_plan
    if 'padded' in plan:
        from ._spgemm_ascend_padded import compute as compute_padded

        return compute_padded(prepared, plan['padded'], copy_structure=copy_structure)
    output_values = _flat_triton_values(prepared) if plan["product_destination"] is not None else _segmented_values(prepared)
    output_columns, output_pointer = plan["output_columns"], plan["output_pointer"]
    if copy_structure:
        output_columns, output_pointer = output_columns.clone(), output_pointer.clone()
    torch.npu.current_stream(prepared.a_data.device).synchronize()
    return output_values, output_columns, output_pointer
