"""
Simple Bucket Data Parallelism - CPU Runnable Test Script

Run with:
    python -m torch.distributed.run --nproc_per_node=2 test_bucket_dp.py

This script implements a simplified version of bucketed data parallelism
and verifies that gradients are correctly synchronized across processes.
"""

import torch
import torch.nn as nn
import torch.distributed as dist
import torch.nn.functional as F
import os


class SimpleBucket:
    """
    A bucket that groups multiple parameters and synchronizes their gradients together.
    """
    def __init__(self, params, process_group):
        """
        Args:
            params: List of parameters in this bucket
            process_group: Process group for all-reduce
        """
        # Store params as a list for iteration, and as a set for fast membership checks
        params_list = list(params)
        self.params = set(params_list)  # Use set for O(1) membership checks (like production code)
        self.params_ready = set()  # Track which params have gradients ready
        self.process_group = process_group
        self.world_size = dist.get_world_size(group=process_group)

        # Calculate total size for gradient buffer
        self.total_numel = sum(p.numel() for p in params_list)
        self.grad_buffer = None

        # Store offset information for each parameter in the buffer
        self.param_to_offset = {}
        offset = 0
        for p in params_list:
            self.param_to_offset[p] = (offset, offset + p.numel())
            offset += p.numel()

    def mark_ready(self, param):
        """
        Mark a parameter as having its gradient ready.
        When all parameters in the bucket are ready, trigger synchronization.
        """
        assert param in self.params, "Parameter not in this bucket"
        assert param not in self.params_ready, "Parameter already marked as ready"

        self.params_ready.add(param)

        # When all parameters have gradients ready, synchronize
        if len(self.params_ready) == len(self.params):
            self._sync_gradients()

    def _sync_gradients(self):
        """
        Synchronize gradients across all processes using all-reduce.
        """
        # Allocate buffer if not already done
        if self.grad_buffer is None:
            self.grad_buffer = torch.zeros(self.total_numel, dtype=torch.float32)

        # Copy all gradients into the buffer
        for p in self.params:
            start, end = self.param_to_offset[p]
            self.grad_buffer[start:end].copy_(p.grad.flatten())

        # All-reduce to sum gradients across all processes
        dist.all_reduce(self.grad_buffer, op=dist.ReduceOp.SUM, group=self.process_group)

        # Average by dividing by world size
        self.grad_buffer.div_(self.world_size)

        # Copy synchronized gradients back to parameters
        for p in self.params:
            start, end = self.param_to_offset[p]
            p.grad.copy_(self.grad_buffer[start:end].view_as(p.grad))

    def reset(self):
        """Reset the bucket state after optimizer step."""
        self.params_ready.clear()


class SimpleBucketDP(nn.Module):
    """
    Simple Bucketed Data Parallelism wrapper.
    Groups parameters into buckets and synchronizes gradients when bucket is full.

    Key insight: Gradients become ready in REVERSE order (last layer first),
    so we bucket parameters in reverse order to enable early communication.
    """
    def __init__(self, module, process_group, bucket_size_mb=25):
        """
        Args:
            module: The model to wrap
            process_group: Process group for gradient synchronization
            bucket_size_mb: Target size of each bucket in megabytes
        """
        super().__init__()
        self.module = module
        self.process_group = process_group

        # Get all parameters that require gradients IN REVERSE ORDER
        # (gradients become ready from last layer to first layer)
        params = [p for p in module.parameters() if p.requires_grad]
        params = list(reversed(params))

        # Calculate bucket size in number of elements (assuming float32 = 4 bytes)
        bucket_size_elements = bucket_size_mb * 1024 * 1024 // 4

        # Divide parameters into buckets by filling each bucket up to size limit
        self.buckets = []

        current_bucket_params = []
        current_bucket_size = 0

        for param in params:
            param_size = param.numel()

            # If adding this param would exceed bucket size, start a new bucket
            # (unless current bucket is empty - always add at least one param per bucket)
            if current_bucket_size > 0 and current_bucket_size + param_size > bucket_size_elements:
                # Finalize current bucket
                bucket = SimpleBucket(current_bucket_params, process_group)
                self.buckets.append(bucket)

                # Start new bucket
                current_bucket_params = [param]
                current_bucket_size = param_size
            else:
                # Add to current bucket
                current_bucket_params.append(param)
                current_bucket_size += param_size

        # Don't forget the last bucket
        if current_bucket_params:
            bucket = SimpleBucket(current_bucket_params, process_group)
            self.buckets.append(bucket)

        # Build param to bucket mapping AFTER all buckets are created
        self.param_to_bucket = {}
        for bucket_idx, bucket in enumerate(self.buckets):
            for param in bucket.params:
                self.param_to_bucket[param] = bucket_idx

        # Register backward hooks
        self._register_hooks()

    def _register_hooks(self):
        """Register hooks to detect when gradients are ready."""
        for param, bucket_idx in self.param_to_bucket.items():
            # Use a closure to capture bucket_idx and param
            def make_hook(b_idx, p):
                def hook(grad):
                    self.buckets[b_idx].mark_ready(p)
                return hook

            param.register_post_accumulate_grad_hook(make_hook(bucket_idx, param))

    def forward(self, *inputs, **kwargs):
        return self.module(*inputs, **kwargs)

    def reset(self):
        """Reset all buckets after optimizer step."""
        for bucket in self.buckets:
            bucket.reset()


class SimpleModel(nn.Module):
    """Simple model for testing."""
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(10, 20)
        self.fc2 = nn.Linear(20, 30)
        self.fc3 = nn.Linear(30, 5)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


def setup_distributed():
    """Initialize distributed process group."""
    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))

    # Initialize process group with gloo backend (CPU)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)

    return rank, world_size


def test_bucket_dp():
    """Test that bucket DP produces correct gradients."""
    rank, world_size = setup_distributed()

    print(f"[Rank {rank}] Starting test with world_size={world_size}")

    # Set different seeds per rank to ensure different data
    torch.manual_seed(42 + rank)

    # Create two models with identical weights
    model_bucketed = SimpleModel()
    model_reference = SimpleModel()

    # Ensure both models have identical weights
    model_reference.load_state_dict(model_bucketed.state_dict())

    # Wrap one model with SimpleBucketDP
    # Use small bucket size (0.001 MB) to create multiple buckets for testing
    pg = dist.group.WORLD
    model_bucketed = SimpleBucketDP(model_bucketed, process_group=pg, bucket_size_mb=0.001)

    # Create different data on each rank
    batch_size = 4
    input_data = torch.randn(batch_size, 10)
    target = torch.randint(0, 5, (batch_size,))

    print(f"[Rank {rank}] Input data sample: {input_data[0, :3].tolist()}")

    # ===== Test 1: Forward pass =====
    output_bucketed = model_bucketed(input_data)
    output_reference = model_reference(input_data)

    # Forward pass should be identical
    assert torch.allclose(output_bucketed, output_reference), \
        f"[Rank {rank}] Forward pass mismatch!"
    print(f"[Rank {rank}] ✓ Forward pass matches")

    # ===== Test 2: Backward pass with bucketing =====
    loss_bucketed = F.cross_entropy(output_bucketed, target)
    loss_bucketed.backward()

    # ===== Test 3: Manual gradient synchronization for reference =====
    loss_reference = F.cross_entropy(output_reference, target)
    loss_reference.backward()

    # Manually all-reduce gradients for reference model
    for p in model_reference.parameters():
        if p.grad is not None:
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM, group=pg)
            p.grad.div_(world_size)

    # ===== Test 4: Compare gradients =====
    print(f"\n[Rank {rank}] Comparing gradients:")

    all_match = True
    for (name, p_bucketed), (_, p_reference) in zip(
        model_bucketed.module.named_parameters(),
        model_reference.named_parameters()
    ):
        if p_bucketed.grad is not None and p_reference.grad is not None:
            match = torch.allclose(p_bucketed.grad, p_reference.grad, rtol=1e-5, atol=1e-6)

            if match:
                print(f"[Rank {rank}]   ✓ {name}: gradients match")
            else:
                print(f"[Rank {rank}]   ✗ {name}: gradients MISMATCH!")
                print(f"[Rank {rank}]     Bucketed grad sample: {p_bucketed.grad.flatten()[:3]}")
                print(f"[Rank {rank}]     Reference grad sample: {p_reference.grad.flatten()[:3]}")
                all_match = False

    if all_match:
        print(f"\n[Rank {rank}] ✅ ALL TESTS PASSED! Bucket DP gradients are correct.")
    else:
        print(f"\n[Rank {rank}] ❌ TESTS FAILED! Gradients do not match.")

    # ===== Test 5: Verify bucket info =====
    print(f"\n[Rank {rank}] Bucket information (in reverse order - last layer first):")
    for i, bucket in enumerate(model_bucketed.buckets):
        param_names = []
        for p in bucket.params:
            for name, param in model_bucketed.module.named_parameters():
                if param is p:
                    param_names.append(name)
                    break
        print(f"[Rank {rank}]   Bucket {i}: {len(bucket.params)} params, "
              f"{bucket.total_numel} elements")
        print(f"[Rank {rank}]              Parameters: {param_names}")

    dist.destroy_process_group()

    return all_match


if __name__ == "__main__":
    success = test_bucket_dp()
    exit(0 if success else 1)
