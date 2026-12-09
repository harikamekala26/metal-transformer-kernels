# Independent Key and Value Quantization

## Environment

- Apple M4 GPU
- MLX 0.32.5
- Qwen2.5-1.5B-Instruct
- WikiText-2 raw test corpus
- Group-wise symmetric quantization
- Group size 16
- FP16 scales

## Method

Independently evaluate FP16, INT8 and INT4
precision for keys and values.

Use the existing custom Metal quantizer,
reconstruct tensors in FP16, and execute
native MLX attention to isolate quantization
sensitivity from custom attention arithmetic.

Evaluate three context lengths and three
corpus windows with 128 teacher-forced
target tokens per run.

## Results

- 436/436 regression tests passed.
- 90 evaluation runs.
- 11520 scored tokens.
- 1152 scored tokens per configuration.

FP16 reference:
- Perplexity: 10.1555

INT8 keys / INT4 values:
- Perplexity: 10.2097
- Perplexity degradation: 0.53%
- Top-1 agreement: 97.48%
- Estimated KV storage reduction: 56.25%

INT4 keys / FP16 values:
- Perplexity: 473.2517
- Top-1 agreement: 28.99%

FP16 keys / INT4 values:
- Perplexity: 10.1863
- Top-1 agreement: 97.92%

## Conclusion

Key quantization is substantially more sensitive
than value quantization under the evaluated
symmetric group-wise quantization scheme.

INT8 keys and INT4 values provide a promising
quality-compression trade-off.

Uniform INT4 key quantization produces severe
quality degradation, particularly at long contexts.

## Limitations

Compressed storage is estimated because the
reference cache physically stores reconstructed
FP16 tensors.

Reference execution throughput does not represent
a fused asymmetric Metal implementation.

The underlying cause of key sensitivity has not
yet been established.

Final precision selection requires independent
held-out evaluation.
