# Design decisions
Use BHQD tensors and map query head h to KV head floor(h / group ratio). A causal query block ends at the valid KV length for each batch item. Use MLX runtime compilation to avoid a standalone Xcode build dependency. Use a seeded, small local decoder for reproducibility without weight downloads.
