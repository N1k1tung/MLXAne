#MLX ANE

This repo is playground for experimenting with ANE backend for MLX.

Note that it's using private API discovered by [maderix](https://github.com/maderix/ANE).

What it does:

It uses implemented MLX ANE backend which supports a number of operations, 
and fallbacks to GPU/CPU on ones that are either not supported or have unsupported size or dtype.

Currently works only with fp16 models (no quantization, need to convert bf16 to fp16, you can do so via `mlx_lm.convert --dtype float16 --model ..`).

## What does it support

It supports both 'pure' ANE and dual GPU+ANE configurations. The latter works in tensor-parallel-like style with GPU and ANE working in parallel.

## How does it perform

Everyone out there compares ANE to CPU, but that's just unfair. Yes it can be faster than your CPU, the operations are actually on par with GPU.
But how does it actually perform compared to full GPU workflow?

The best I got out of it on my M1Pro is only about 20% of GPU backend TG speed. It does involve a lot of hopping due to unsupported operations. 
That's for 'pure' ANE.

The dual workflow is not very stable - it requires constant sync that tanks performance too much (around 8x), 
without it output is not coherent, and even then the max I got was only 80-90% of simple GPU flow. 
I've tested my dual flow with GPU-GPU, there's this option too, it's about identical: 98-99% of pure GPU, so overhead is quite sensible.
If ANE + GPU was a viable choice we'd be able to get a decent boost out of it.

As a side note - again it was M1, the ANE is very limited, the source repo for ANE didn't even run out of the box, the operation list is very limited, memory addressing is limited. Perhaps it will be worth to return to it for M5.
