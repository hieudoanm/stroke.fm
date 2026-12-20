# Architecture notes

## Tokenization

An input `x` has shape `(B, C, T)`. Channels are zero-padded to a multiple of the spatial patch
size and time is zero-padded to a multiple of the temporal patch size. Rearrangement produces tokens
of shape `(B, P * U, S * Q)`, where `P` is the number of spatial patches, `U` temporal patches,
`S` channels per spatial patch, and `Q` timepoints per temporal patch.

A linear input projection maps each flattened patch to the encoder width. Learned spatial and
temporal position embeddings are summed so a token at the same cortical position or same latency
receives consistent information across windows.

## Masked reconstruction

A uniform random permutation selects visible tokens. The transformer encoder processes only those
tokens. A learned mask token fills the hidden positions before the decoder, and the decoder output
is linearly projected back to flattened signal patches. The mean squared error is averaged over
masked tokens after per-patch normalization.

## Known limitations

- Contiguous grayordinate groups are only a placeholder for anatomically informed parcels.
- Padding channels to a fixed patch width can create tokens containing partially empty channels.
- The current processor does not perform motion censoring, confound regression, or parcellation;
  those operations belong to preprocessing.
- A foundation model trained on mostly non-stroke data is a representation initializer, not a
  clinical stroke model, until adapted and validated on stroke cohorts.
