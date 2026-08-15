# LLM-TZ Demo

这个目录是 LLM-TZ 的前后端演示层，只调用现有命令，不修改 TA、driver、GGML/RKNPU backend 或模型保护逻辑。

## 功能范围

- Protected 单路聊天演示
- TNB单路聊天演示
- Public-only -> Protected 一键串行对比
- 右侧 Trust Rail：TEE/RKNPU/TA restore 状态
- 轻量运行摘要：generated tokens、decode throughput
- Evidence Log：展示后端日志中解析到的可信路径证据

当前版本不展示 TTFT，不实现 Attack Lab，也不做完整 benchmark dashboard。

## 配置

先确认 `demo/backend/config.yaml` 中的路径符合当前开发板：

```yaml
project_root: /home/radxa/file/rk-llama.cpp

commands:
  llama_cli: /home/radxa/file/rk-llama.cpp/build-llmtz/bin/llama-cli
  llm_tz_run: sudo -n /usr/local/bin/llm-tz-run
```

如果在另一块板上运行，例如项目目录是 `/home/radxa/project3136859-387887`，需要同步改：

```yaml
project_root: /home/radxa/project3136859-387887
commands:
  llama_cli: /home/radxa/project3136859-387887/build-llmtz/bin/llama-cli
```

4B 演示可把默认模型改成：

```yaml
models:
  default: qwen3_4b
```

## TNB模式

选择`TNB`后输入问题并点击`运行`，用于验证TNB安全NPU数据面和Layer TA协同推理

TNB模式使用策略`qwen3-1.7b-0.35`，当前只支持单次推理

## 启动后端

启动Protected或TNB模式前刷新sudo凭据

```bash
sudo -v
```

```bash
cd /home/radxa/file/rk-llama.cpp/demo/backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

fuser -k 8000/tcp

uvicorn main:app --host 0.0.0.0 --port 8000
```

快速启动

```
cd /home/radxa/file/rk-llama.cpp/demo/backend
source .venv/bin/activate
fuser -k 8000/tcp
uvicorn main:app --host 0.0.0.0 --port 8000
```

快速检查：

```bash
curl http://127.0.0.1:8000/api/health
curl http://127.0.0.1:8000/api/status
```

## 启动前端

```bash
cd /home/radxa/file/rk-llama.cpp/demo/frontend
npm install
npm run dev -- --host 0.0.0.0
```

快速启动

```
cd /home/radxa/file/rk-llama.cpp/demo/frontend
npm run dev -- --host 0.0.0.0

```

浏览器打开：

```text
http://<board-ip>:5173
```

如果浏览器不在板子本机，把 `VITE_API_BASE_URL` 改成板子的 IP：

```bash
VITE_API_BASE_URL=http://<board-ip>:8000 npm run dev -- --host 0.0.0.0
```

## 演示流程

1. 保持模式为 `Protected`，输入中文问题，点击 `运行`。
2. 右侧 Trust Rail 应显示 Protected/measurement/restore 状态。
3. 点击 `Public-only vs Protected 对比`。
4. 前端会先跑 Public-only，限制输出长度；再跑 Protected，展示恢复后的输出。
5. 点击 `Evidence Log` 查看后端解析到的 RKNPU measurement、TA restore 等日志证据。

## 后端接口

- `GET /api/health`
- `GET /api/status`
- `POST /api/stop`
- `POST /api/infer`
- `GET /api/infer/stream`
- `POST /api/compare`
- `GET /api/compare/stream`
- `GET /api/logs/recent`

`/api/compare/stream` 使用 SSE，按 Public-only -> Protected 串行输出。若前端 SSE 失败，会降级到 `POST /api/compare` 并标注 `Demo playback`。

## 注意

- Public-only 对比默认限制 `-n 48`，避免退化输出过长。
- Baseline / Protected 流式演示不显式加 `-n`，由模型 EOS 或停止按钮结束。
- Public-only 连续 8 秒无新输出会自动停止，并显示“未恢复受保护变换，Public-only 输出退化并停止”。
- 停止按钮会请求后端终止当前推理进程；后端仍保留 stream finally 的兜底清理。
- UI 不展示 TTFT，因为当前演示关注交互输出与可信路径证据。
- 后端调用外部命令使用参数数组，没有 `shell=True`。
