# LLM-TZ GGUF 拆分工具

拆分工具从 GGUF 模型中提取一个 Q8_0 张量，并将公开模型中对应位置的数据清零。下面以第一个 Transformer 块的 FFN Down 权重为例

```sh
python3 tools/gguf_split/split_layer.py model.gguf \
  --tensor blk.0.ffn_down.weight \
  --public-model public_model.gguf \
  --protected-bin protected_layer.bin \
  --meta protected_layer.meta.json
```

| 文件 | 内容 |
| --- | --- |
| public_model.gguf | 保留输入 GGUF 的其余内容，并将受保护张量的数据原位清零 |
| protected_layer.bin | 受保护张量的原始字节 |
| protected_layer.meta.json | 部署和推理时使用的公开元数据 |

```sh
python3 tools/gguf_split/inspect_meta.py protected_layer.meta.json protected_layer.bin \
  --public-model public_model.gguf
```

运行时可以读取 protected_layer.meta.json，不得读取 protected_layer.bin
