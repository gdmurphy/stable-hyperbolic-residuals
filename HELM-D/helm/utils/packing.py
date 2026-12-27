# Vendored from MosaicML LLM Foundry v0.20.0 (llmfoundry/data/packing.py), which is
# the only part of llm-foundry this repo uses. Copyright 2022 MosaicML LLM Foundry
# authors, SPDX-License-Identifier: Apache-2.0. The class and helpers below are
# verbatim; only the composer/llmfoundry imports and the unused profiling
# utilities (auto_packing_ratio, profile_packing) were dropped.

from typing import Callable, Literal, Optional

import torch

CROSS_ENTROPY_IGNORE_INDEX = -100

__all__ = ['BinPackCollator']


class BinPackCollator:
    """Utility collator for packing to reduce padding.

    Args:
        collator (Callable): The base collator to use.
        target_batch_size (int): The number of bins.
        max_seq_len(int): The maximum sequence length of a bin.
        pad_token_id (int): The padding token id.
        padding_side (Literal['left', 'right']): The side to pad on.
        max_leftover_bins_to_keep (Optional[int]): The number of leftover bins
            to keep.
        is_profiling (bool): Whether the collator is being used for profiling.
            In profiling mode, packing and padding the example tensors is
            avoided for efficiency, and the returned batch will be None.
    """

    def __init__(
        self,
        collator: Callable,
        target_batch_size: int,
        max_seq_len: int,
        pad_token_id: int,
        padding_side: Literal['left', 'right'],
        max_leftover_bins_to_keep: Optional[int] = None,
        is_profiling: bool = False,
    ):
        self.base_collator = collator
        self.out_size = int(target_batch_size)
        self.max_seq_len = int(max_seq_len)
        self.pad_token_id = int(pad_token_id)
        self.padding_side = padding_side

        if self.out_size <= 0:
            raise ValueError(f'{target_batch_size=} must be >0.')
        if self.max_seq_len <= 0:
            raise ValueError(f'{max_seq_len=} must be >0.')
        if self.pad_token_id < 0:
            raise ValueError(f'{pad_token_id=} must be >=0.')

        if max_leftover_bins_to_keep is not None and max_leftover_bins_to_keep < 0:
            raise ValueError(
                f'{max_leftover_bins_to_keep=} must be >=0 or None.',
            )
        self.max_leftover_bins_to_keep = max_leftover_bins_to_keep

        self.n_packed_tokens = 0
        self.n_total_tokens = 0
        self.n_packed_examples = 0

        self._leftover_bins: list[tuple[int, dict[str, torch.Tensor]]] = []

        self._is_profiling = is_profiling

    @property
    def waste(self) -> float:
        return 1 - (self.n_packed_tokens / self.n_total_tokens)

    @property
    def efficiency(self) -> float:
        return self.n_packed_tokens / (
            self.max_seq_len * self.n_packed_examples
        )

    def __call__(
        self,
        examples: list[dict[str, torch.Tensor]],
    ) -> dict[str, torch.Tensor]:
        batch = self.base_collator(examples)
        return self.pack(batch)

    def pack(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if self._is_profiling:
            raise ValueError('Cannot pack in profiling mode.')

        assert 'attention_mask' in batch
        assert 'input_ids' in batch

        for key in batch.keys():
            assert key in [
                'input_ids',
                'labels',
                'attention_mask',
                'sequence_id',
            ]
        # Cut everything down to size
        sizes, trimmed_examples = self._trim_batch(batch)
        packed_batch = self._pack_trimmed_examples(trimmed_examples, sizes)
        assert packed_batch is not None
        return packed_batch

    def _pack_trimmed_examples(
        self,
        trimmed_examples: list[dict[str, torch.Tensor]],
        sizes: list[int],
    ) -> Optional[dict[str, torch.Tensor]]:
        """Packs trimmed examples into fixed-size bins and repads them.

        Args:
            trimmed_examples (List[Dict[str, torch.Tensor]]): A list of trimmed examples.
            sizes (List[int]): The sizes of the trimmed examples.

        Returns:
            Optional[Dict[str, torch.Tensor]]: A batch of repadded examples
                ready for processing. If the collator is in profiling mode,
                returns None.
        """
        # Apply our CS 101 bin packing algorithm.
        packed_examples, n_packed_tokens, n_total_tokens, leftover_bins = self._first_fit_bin_packing(
            sizes=sizes,
            examples=trimmed_examples,
            num_bins=self.out_size,
            max_bin_size=self.max_seq_len,
            existing_bins=self._leftover_bins,
        )
        self.n_packed_tokens += n_packed_tokens
        self.n_total_tokens += n_total_tokens
        self.n_packed_examples += self.out_size
        self._leftover_bins = leftover_bins[:self.max_leftover_bins_to_keep]

        if self._is_profiling:
            return None
        # Re-pad to max_seq_len and batch
        batch = self._convert_to_batch(packed_examples)
        return batch

    def _convert_to_batch(
        self,
        packed_examples: list[dict[str, torch.Tensor]],
    ) -> dict[str, torch.Tensor]:

        pad_vals = {
            'input_ids': self.pad_token_id,
            'labels': CROSS_ENTROPY_IGNORE_INDEX,
            'attention_mask': 0,
            'sequence_id': -1,
        }
        keys = packed_examples[0].keys()
        batch = {}
        for key in keys:
            batch[key] = torch.stack([
                _pad_tensor(
                    example[key],
                    pad_vals[key],
                    self.max_seq_len,
                    self.padding_side,
                ) for example in packed_examples
            ])
        return batch

    def _first_fit_bin_packing(
        self,
        sizes: list[int],
        examples: list[dict[str, torch.Tensor]],
        num_bins: int,
        max_bin_size: int,
        existing_bins: list[tuple[int, dict[str, torch.Tensor]]],
    ) -> tuple[list[dict[str, torch.Tensor]], int, int, list[tuple[int, dict[
        str, torch.Tensor]]]]:

        # Will contain tuples (bin_size_size, packed_example)
        bins: list[tuple[int, dict[str, torch.Tensor]]] = existing_bins

        starting_total_bin_sizes = sum([bin_size for bin_size, _ in bins])

        sizes_and_examples = list(zip(sizes, examples))
        sorted_sizes_and_examples = sorted(
            sizes_and_examples,
            key=lambda x: x[0],
            reverse=True,
        )

        required_num_examples = max(0, num_bins - len(bins))
        num_examples = len(sizes)
        if num_examples < required_num_examples:
            for size, example in sorted_sizes_and_examples:
                # Can't keep packing. All remaining items get their own bin.
                bins.append((size, example))

            total_bin_sizes = sum([bin_size for bin_size, _ in bins])
            total_new_bin_sizes = total_bin_sizes - starting_total_bin_sizes
            total_example_sizes = sum(sizes)
            if total_new_bin_sizes != total_example_sizes:
                raise AssertionError(
                    f'Error in packing. {total_example_sizes=} does not equal {total_new_bin_sizes=}.',
                )

            sorted_bins = sorted(bins, key=lambda x: x[0], reverse=True)
            bin_sizes, packed_examples = [], []
            for bin_size, packed_example in sorted_bins:
                bin_sizes.append(bin_size)
                packed_examples.append(packed_example)

            # Return:
            #  - the num_bins largest packed examples
            #  - the total tokens in those examples
            #  - the total size of all new examples
            #  - leftover bins
            return packed_examples[:num_bins], sum(
                bin_sizes[:num_bins],
            ), sum(sizes), sorted_bins[num_bins:]

        # Go through each item from longest to shortest.
        # Note: all items will either go into an existing or new bin.
        for i, (size, example) in enumerate(sorted_sizes_and_examples):
            # If we can't keep packing, all remaining items get their own bin.
            required_num_examples = max(0, num_bins - len(bins))
            n_remaining = num_examples - i
            assert n_remaining >= required_num_examples
            if n_remaining == required_num_examples:
                # Can't keep packing. All remaining items get their own bin.
                bins.append((size, example))
                continue

            # Add it to the first bin it fits in
            added = False
            for bidx in range(len(bins)):
                if bins[bidx][0] + size <= max_bin_size:
                    bin_size, packed_example = bins.pop(bidx)
                    bin_size = bin_size + size
                    # When profiling, don't combine the tensor for efficiency
                    # and return the first example which isn't "correct"
                    if not self._is_profiling:
                        packed_example = _combine_in_place(
                            packed_example,
                            example,
                        )

                    bins.append((bin_size, packed_example))
                    added = True
                    break
            # If it didn't fit anywhere, open a new bin
            if not added:
                bins.append((size, example))

        total_bin_sizes = sum([bin_size for bin_size, _ in bins])
        total_new_bin_sizes = total_bin_sizes - starting_total_bin_sizes
        total_example_sizes = sum(sizes)
        if total_new_bin_sizes != total_example_sizes:
            raise AssertionError(
                f'Error in packing. {total_example_sizes=} does not equal {total_new_bin_sizes=}.',
            )

        sorted_bins = sorted(bins, key=lambda x: x[0], reverse=True)
        bin_sizes, packed_examples = [], []
        for bin_size, packed_example in sorted_bins:
            bin_sizes.append(bin_size)
            packed_examples.append(packed_example)

        # Return:
        #  - the num_bins largest packed examples
        #  - the total tokens in those examples
        #  - the total size of all new examples
        #  - leftover bins
        return packed_examples[:num_bins], sum(
            bin_sizes[:num_bins],
        ), sum(sizes), sorted_bins[num_bins:]

    @classmethod
    def _trim_batch(
        cls,
        batch: dict[str, torch.Tensor],
    ) -> tuple[list[int], list[dict[str, torch.Tensor]]]:
        """Trims padding off all examples in batch.

        Args:
            batch (Dict[str, torch.Tensor]): Batch of padded data with tensors as values.

        Returns:
            A tuple with unpadded lengths of examples and a list of each trimmed example from the batch.
        """
        # Cut everything down to size
        sizes, trimmed_examples = [], []
        for idx in range(batch['attention_mask'].shape[0]):
            size, trimmed_example = cls._extract_trim_batch_idx(
                batch,
                idx,
            )
            sizes.append(size)
            trimmed_examples.append(trimmed_example)
        return sizes, trimmed_examples

    @classmethod
    def _extract_trim_batch_idx(
        cls,
        batch: dict[str, torch.Tensor],
        idx: int,
    ) -> tuple[int, dict[str, torch.Tensor]]:
        example = {k: v[idx] for k, v in batch.items()}

        keep = example['attention_mask'] == 1
        size = int(keep.sum())
        trim_example = {k: v[keep] for k, v in example.items()}
        trim_example['sequence_id'] = torch.zeros_like(
            trim_example['input_ids'],
        )

        return size, trim_example


def _combine_in_place(
    example: dict[str, torch.Tensor],
    add_on: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    if 'labels' in add_on:
        # Prevents the last token in example from being trained to
        # predict the first token in add_on, which would make no sense.
        add_on['labels'][0] = CROSS_ENTROPY_IGNORE_INDEX

    for k in example.keys():
        if k == 'sequence_id':
            example[k] = torch.cat([
                example[k],
                add_on[k] + 1 + torch.max(example[k]),
            ])
        else:
            example[k] = torch.cat([example[k], add_on[k]])
    return example


def _pad_tensor(
    tensor: torch.Tensor,
    pad_value: int,
    max_seq_len: int,
    padding_side: str,
) -> torch.Tensor:
    if len(tensor) == max_seq_len:
        return tensor
    t = torch.full((max_seq_len,),
                   pad_value,
                   dtype=tensor.dtype,
                   device=tensor.device)
    if padding_side == 'left':
        t[-len(tensor):] = tensor
    elif padding_side == 'right':
        t[:len(tensor)] = tensor
    else:
        raise ValueError(f'Unknown {padding_side=}')
    return t
