# LLM-TZ GGUF split tools

These tools implement the first-stage offline split for one protected GGUF tensor.

The first prototype expects one Q8_0 tensor, normally:

```sh
python3 tools/gguf_split/split_layer.py model.gguf \
  --tensor blk.0.ffn_down.weight \
  --public-model public_model.gguf \
  --protected-bin protected_layer.bin \
  --meta protected_layer.meta.json
```

Outputs:

- `public_model.gguf`: a byte-for-byte copy of the input GGUF except the protected tensor data is zeroed in place.
- `protected_layer.bin`: the original protected tensor bytes.
- `protected_layer.meta.json`: non-secret metadata consumed by provisioning and runtime.

Validate:

```sh
python3 tools/gguf_split/inspect_meta.py protected_layer.meta.json protected_layer.bin \
  --public-model public_model.gguf
```

The runtime may read `protected_layer.meta.json`, but must not read `protected_layer.bin`.
