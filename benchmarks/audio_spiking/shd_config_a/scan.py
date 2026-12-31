"""Parallel segmented affine scans for the CFE state recurrences.

The public recurrence is x[i] = A[i] @ x[i-1] + b[i], with zero initial
state and zero incoming state at segment starts. CFE passes 2x2 lower
triangular or 1x1 diagonal matrices. Transposed matrices in the adjoint
use the same affine-composition kernel.

The ambient CPU/FP64 path uses Hillis-Steele composition, including chunk
carries. The CUDA FP32 CFE specialization uses compact scalar Hillis-Steele
composition anchored at each segment start. ``chunk_size`` remains an accepted
compatibility hint but does not change that tree. There is no per-record Python
recurrence.
"""
from __future__ import annotations

import torch
from torch.autograd.function import once_differentiable


def _hillis_steele(matrix, bias):
    """Inclusive composition over axis 1; axis 0 holds independent chunks."""
    stride = 1
    length = matrix.shape[1]
    while stride < length:
        right_matrix = matrix[:, stride:]
        composed_matrix = right_matrix @ matrix[:, :-stride]
        composed_bias = (right_matrix @ bias[:, :-stride, ..., None]).squeeze(-1) + bias[:, stride:]
        matrix = torch.cat((matrix[:, :stride], composed_matrix), dim=1)
        bias = torch.cat((bias[:, :stride], composed_bias), dim=1)
        stride *= 2
    return matrix, bias


def _parallel_affine_states(matrix, bias, chunk_size):
    """Compose local prefixes, then block summaries, then apply block carries."""
    length, dimensions, width = bias.shape
    if length == 0:
        return bias.clone()
    chunk = length if chunk_size is None else min(chunk_size, length)
    blocks = (length + chunk - 1) // chunk
    padding = blocks * chunk - length
    if padding:
        identity = torch.eye(width, dtype=matrix.dtype, device=matrix.device)
        matrix = torch.cat((matrix, identity.expand(padding, dimensions, width, width)), dim=0)
        bias = torch.cat((bias, bias.new_zeros((padding, dimensions, width))), dim=0)
    local_matrix, local_bias = _hillis_steele(
        matrix.reshape(blocks, chunk, dimensions, width, width),
        bias.reshape(blocks, chunk, dimensions, width))
    if blocks == 1:
        return local_bias.reshape(-1, dimensions, width)[:length]

    # Local summaries already contain zero transitions for all segment resets.
    _, block_bias = _hillis_steele(local_matrix[:, -1].unsqueeze(0),
                                  local_bias[:, -1].unsqueeze(0))
    incoming = torch.cat((bias.new_zeros((1, dimensions, width)), block_bias[0, :-1]), dim=0)
    states = (local_matrix @ incoming[:, None, ..., None]).squeeze(-1) + local_bias
    return states.reshape(-1, dimensions, width)[:length]


class _SegmentedAffineScan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, matrix, bias, segment_start, chunk_size):
        effective_matrix = matrix.masked_fill(segment_start[:, None, None, None], 0)
        states = _parallel_affine_states(effective_matrix, bias, chunk_size)
        ctx.save_for_backward(matrix, states, segment_start)
        ctx.chunk_size = chunk_size
        return states

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        matrix, states, segment_start = ctx.saved_tensors
        if len(states) == 0:
            return torch.zeros_like(matrix), grad_output.clone(), None, None
        effective_matrix = matrix.masked_fill(segment_start[:, None, None, None], 0)
        # lambda[i] = grad[i] + A[i+1]^T lambda[i+1]; reverse time gives
        # another affine prefix scan, and shifted resets cut gradient flow.
        reverse_matrix = torch.cat((effective_matrix[1:].transpose(-1, -2),
                                    torch.zeros_like(effective_matrix[:1])), dim=0).flip(0)
        adjoint = _parallel_affine_states(reverse_matrix, grad_output.flip(0), ctx.chunk_size).flip(0)
        incoming = torch.cat((torch.zeros_like(states[:1]), states[:-1]), dim=0)
        incoming = incoming.masked_fill(segment_start[:, None, None], 0)
        matrix_gradient = adjoint[..., :, None] * incoming[..., None, :]
        return matrix_gradient, adjoint, None, None


def _lower_combine(left, right):
    """Compose compact lower-triangular affine maps, right after left."""
    left_a, left_c, left_d, left_b0, left_b1 = left
    right_a, right_c, right_d, right_b0, right_b1 = right
    return (
        right_a * left_a,
        right_c * left_a + right_d * left_c,
        right_d * left_d,
        right_a * left_b0 + right_b0,
        right_c * left_b0 + right_d * left_b1 + right_b1,
    )


def _upper_combine(left, right):
    """Compose compact upper-triangular affine maps, right after left."""
    left_a, left_b, left_d, left_b0, left_b1 = left
    right_a, right_b, right_d, right_b0, right_b1 = right
    return (
        right_a * left_a,
        right_a * left_b + right_b * left_d,
        right_d * left_d,
        right_a * left_b0 + right_b * left_b1 + right_b0,
        right_d * left_b1 + right_b1,
    )


def _diagonal_combine(left, right):
    """Compose scalar affine maps, right after left."""
    left_a, left_b = left
    right_a, right_b = right
    return right_a * left_a, right_a * left_b + right_b


def _compact_scan(combine, leaves, segment_start):
    """Parallel compact scan whose FP tree is anchored at each segment start."""
    length = leaves[0].shape[0]
    if length == 0:
        return tuple(value.clone() for value in leaves)

    starts = segment_start.clone()
    starts[0] = True
    index = torch.arange(length, device=segment_start.device)
    anchor = torch.cummax(torch.where(starts, index, 0), dim=0).values
    position = index - anchor
    maximum_position = int(position.max().item())

    stride = 1
    while stride <= maximum_position:
        composed = combine(
            tuple(value[:-stride] for value in leaves),
            tuple(value[stride:] for value in leaves))
        mask = (position[stride:] >= stride).reshape(
            length - stride, *([1] * (leaves[0].ndim - 1)))
        composed = tuple(torch.where(mask, update, value[stride:])
                         for value, update in zip(leaves, composed))
        leaves = tuple(torch.cat((value[:stride], update), dim=0)
                       for value, update in zip(leaves, composed))
        stride *= 2
    return leaves


def _lower_states(matrix, bias, segment_start):
    if len(bias) == 0:
        return bias.clone()
    reset = segment_start[:, None]
    leaves = (
        matrix[..., 0, 0].masked_fill(reset, 0),
        matrix[..., 1, 0].masked_fill(reset, 0),
        matrix[..., 1, 1].masked_fill(reset, 0),
        bias[..., 0],
        bias[..., 1],
    )
    result = _compact_scan(_lower_combine, leaves, segment_start)
    return torch.stack((result[3], result[4]), dim=-1)


def _upper_states(matrix, bias, segment_start):
    if len(bias) == 0:
        return bias.clone()
    reset = segment_start[:, None]
    leaves = (
        matrix[..., 0, 0].masked_fill(reset, 0),
        matrix[..., 0, 1].masked_fill(reset, 0),
        matrix[..., 1, 1].masked_fill(reset, 0),
        bias[..., 0], bias[..., 1],
    )
    result = _compact_scan(_upper_combine, leaves, segment_start)
    return torch.stack((result[3], result[4]), dim=-1)


def _diagonal_states(matrix, bias, segment_start):
    if len(bias) == 0:
        return bias.clone()
    decay = matrix[..., 0, 0].masked_fill(segment_start[:, None], 0)
    result = _compact_scan(
        _diagonal_combine, (decay, bias[..., 0]), segment_start)
    return result[1].unsqueeze(-1)


class _SegmentedLowerTriangularScan(torch.autograd.Function):
    """CFE 2x2 specialization without thousands of tiny batched GEMMs."""

    @staticmethod
    def forward(ctx, matrix, bias, segment_start):
        states = _lower_states(matrix, bias, segment_start)
        ctx.save_for_backward(matrix, states, segment_start)
        return states

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        matrix, states, segment_start = ctx.saved_tensors
        if len(states) == 0:
            return torch.zeros_like(matrix), grad_output.clone(), None
        effective = matrix.masked_fill(segment_start[:, None, None, None], 0)
        reverse = torch.cat((effective[1:].transpose(-1, -2),
                             torch.zeros_like(effective[:1])), dim=0).flip(0)
        reverse_start = torch.cat((segment_start[1:],
                                   torch.ones_like(segment_start[:1])), dim=0).flip(0)
        adjoint = _upper_states(
            reverse, grad_output.flip(0), reverse_start).flip(0)
        incoming = torch.cat((torch.zeros_like(states[:1]), states[:-1]), dim=0)
        incoming = incoming.masked_fill(segment_start[:, None, None], 0)
        gradient = torch.zeros_like(matrix)
        gradient[..., 0, 0] = adjoint[..., 0] * incoming[..., 0]
        gradient[..., 1, 0] = adjoint[..., 1] * incoming[..., 0]
        gradient[..., 1, 1] = adjoint[..., 1] * incoming[..., 1]
        return gradient, adjoint, None


class _SegmentedDiagonalScan(torch.autograd.Function):
    """CFE 1x1 specialization for the v recurrence."""

    @staticmethod
    def forward(ctx, matrix, bias, segment_start):
        states = _diagonal_states(matrix, bias, segment_start)
        ctx.save_for_backward(matrix, states, segment_start)
        return states

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        matrix, states, segment_start = ctx.saved_tensors
        if len(states) == 0:
            return torch.zeros_like(matrix), grad_output.clone(), None
        effective = matrix.masked_fill(segment_start[:, None, None, None], 0)
        reverse = torch.cat((effective[1:], torch.zeros_like(effective[:1])), dim=0).flip(0)
        reverse_start = torch.cat((segment_start[1:],
                                   torch.ones_like(segment_start[:1])), dim=0).flip(0)
        adjoint = _diagonal_states(
            reverse, grad_output.flip(0), reverse_start).flip(0)
        incoming = torch.cat((torch.zeros_like(states[:1]), states[:-1]), dim=0)
        incoming = incoming.masked_fill(segment_start[:, None, None], 0)
        gradient = adjoint[..., :, None] * incoming[..., None, :]
        return gradient, adjoint, None


def segmented_scan(matrix, bias, segment_start, chunk_size=None):
    """Return every state of a segmented small-matrix affine recurrence.

    matrix: floating tensor [N,D,K,K], K in {1,2}.
    bias: floating tensor [N,D,K], same dtype/device as matrix.
    segment_start: bool tensor [N], same device. A true entry discards the
        preceding state; index 0 always has zero incoming state regardless
        of its flag. Empty inputs are supported.
    chunk_size: positive integer or None. Chunks alter the composition tree
        and working layout, never segment semantics. Chunks are themselves
        processed together, not in a serial recurrence.

    CFE supplies lower triangular matrices; the ambient matrix derivative
    is retained so finite-difference gradcheck can perturb every entry.
    First-order reverse-mode derivatives are supported; higher-order
    derivatives are explicitly disabled by once_differentiable.
    """
    if not all(isinstance(value, torch.Tensor) for value in (matrix, bias, segment_start)):
        raise TypeError('matrix, bias and segment_start must be tensors')
    if matrix.ndim != 4 or bias.ndim != 3 or segment_start.ndim != 1:
        raise ValueError('expected [N,D,K,K], [N,D,K] and [N] tensors')
    length, dimensions, width = bias.shape
    if dimensions < 1 or width not in (1, 2):
        raise ValueError('D must be positive and K must be 1 or 2')
    if matrix.shape != (length, dimensions, width, width) or segment_start.shape != (length,):
        raise ValueError('matrix, bias and segment dimensions differ')
    if matrix.dtype != bias.dtype or matrix.dtype not in (torch.float32, torch.float64):
        raise TypeError('matrix and bias require the same float32 or float64 dtype')
    if segment_start.dtype != torch.bool:
        raise TypeError('segment_start must be bool')
    if matrix.device != bias.device or segment_start.device != bias.device:
        raise ValueError('all scan inputs must use the same device')
    if chunk_size is not None and (isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0):
        raise ValueError('chunk_size must be a positive integer or None')
    return _SegmentedAffineScan.apply(matrix, bias, segment_start, chunk_size)


def segmented_cfe_scan(matrix, bias, segment_start, structure, chunk_size=None):
    """Use the exact CFE matrix structure on CUDA and the ambient scan elsewhere.

    The optimized path changes only the associative evaluation tree. It retains
    the same zero-reset affine recurrence and its first-order adjoint. The
    ambient implementation remains authoritative for CPU, FP64 and general
    matrix gradchecks. On the optimized path ``chunk_size`` is a compatibility
    hint: a segment-relative compact tree makes every prefix independent of
    later records while preserving parallel scalar composition.
    """
    if structure not in ('lower', 'diagonal'):
        raise ValueError("structure must be 'lower' or 'diagonal'")
    # Reuse the public validation, including chunk_size validation, on paths for
    # which the structural optimization is deliberately not enabled.
    if matrix.device.type != 'cuda' or matrix.dtype != torch.float32:
        return segmented_scan(matrix, bias, segment_start, chunk_size)
    if not all(isinstance(value, torch.Tensor) for value in (matrix, bias, segment_start)):
        raise TypeError('matrix, bias and segment_start must be tensors')
    if matrix.ndim != 4 or bias.ndim != 3 or segment_start.ndim != 1:
        raise ValueError('expected [N,D,K,K], [N,D,K] and [N] tensors')
    length, dimensions, width = bias.shape
    expected_width = 2 if structure == 'lower' else 1
    if dimensions < 1 or width != expected_width:
        raise ValueError('CFE scan width differs from its registered structure')
    if matrix.shape != (length, dimensions, width, width) or segment_start.shape != (length,):
        raise ValueError('matrix, bias and segment dimensions differ')
    if matrix.dtype != bias.dtype or segment_start.dtype != torch.bool:
        raise TypeError('CFE scan requires matching FP32 tensors and a bool reset tensor')
    if matrix.device != bias.device or segment_start.device != bias.device:
        raise ValueError('all scan inputs must use the same device')
    if chunk_size is not None and (isinstance(chunk_size, bool)
                                   or not isinstance(chunk_size, int) or chunk_size <= 0):
        raise ValueError('chunk_size must be a positive integer or None')
    if structure == 'lower':
        return _SegmentedLowerTriangularScan.apply(matrix, bias, segment_start)
    return _SegmentedDiagonalScan.apply(matrix, bias, segment_start)
