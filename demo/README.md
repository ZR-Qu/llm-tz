# LLM-TZ Demo

## 功能范围

- 分别使用 Protected 和 TNB 模式进行对话
- 依次运行 Public-only 和 Protected，对比两种模式的输出
- 右侧 Trust Rail 展示 TEE、RKNPU 和 TA 恢复状态
- 运行摘要展示生成的 token 数和解码吞吐量
- Evidence Log 显示受保护会话和 TA 校正的运行日志

## 配置

在 demo/backend/config.yaml 中设置项目目录和程序路径

```yaml
project_root: /home/radxa/file/rk-llama.cpp

commands:
  llama_cli: /home/radxa/file/rk-llama.cpp/build-llmtz/bin/llama-cli
  llm_tz_run: sudo -n /usr/local/bin/llm-tz-run
```

如果项目目录为 /home/radxa/project3136859-387887，同步修改项目根目录和 llama-cli 路径

```yaml
project_root: /home/radxa/project3136859-387887
commands:
  llama_cli: /home/radxa/project3136859-387887/build-llmtz/bin/llama-cli
```

将默认模型设为 Qwen3-4B

```yaml
models:
  default: qwen3_4b
```

## TNB 模式

选择 TNB，输入问题后点击运行。使用 4B 或 8B 模型时，在 demo/backend/config.yaml 中配置对应的原始模型路径和已部署的策略 ID

运行后，可在后端原始日志中查找 TNB FFN path active，确认 FFN 已进入 TNB 路径

## 启动后端

启动 Protected 或 TNB 模式前，刷新 sudo 凭据

```bash
sudo -v
```

首次启动时创建虚拟环境并安装依赖。将示例路径改为开发板上的项目路径

```bash
cd /home/radxa/file/rk-llama.cpp/demo/backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

如果 8000 端口仍由上一次演示进程占用，确认可以结束该进程后再释放端口

```bash
fuser -k 8000/tcp
```

启动后端服务

```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

后续启动时，直接激活虚拟环境并运行后端服务

```bash
cd /home/radxa/file/rk-llama.cpp/demo/backend
source .venv/bin/activate
uvicorn main:app --host 0.0.0.0 --port 8000
```

检查后端接口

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

已安装依赖时，直接启动前端服务

```bash
cd /home/radxa/file/rk-llama.cpp/demo/frontend
npm run dev -- --host 0.0.0.0
```

在浏览器中打开以下地址，将 board-ip 替换为开发板 IP

```text
http://<board-ip>:5173
```

前后端命令监听所有网卡。演示期间应限制为可信网络访问。需要指定后端地址时，可设置 VITE_API_BASE_URL

```bash
VITE_API_BASE_URL="http://<board-ip>:8000" npm run dev -- --host 0.0.0.0
```

## 演示流程

1. 选择 Protected，输入问题并点击运行
2. 查看右侧 Trust Rail 中的会话和恢复状态
3. 点击 Public-only vs Protected 对比
4. 前端先运行 Public-only 并限制输出长度，再运行 Protected，展示恢复后的输出
5. 打开 Evidence Log，查看后端解析出的 RKNPU 会话和 TA 恢复等日志

## 后端接口

| 方法 | 路径 |
| --- | --- |
| GET | /api/health |
| GET | /api/status |
| POST | /api/stop |
| POST | /api/infer |
| GET | /api/infer/stream |
| POST | /api/compare |
| GET | /api/compare/stream |
| GET | /api/logs/recent |

对比演示的流式请求失败时，前端改用 POST /api/compare，并显示 Demo playback

## 注意

- Public-only 对比默认将输出上限设为 -n 48
- Baseline 和 Protected 的流式演示不显式传入 -n，由模型的 EOS 或停止按钮结束
- Public-only 连续 8 秒没有新输出时会自动停止，并显示未恢复受保护变换、输出退化并停止的提示
- 停止按钮会请求后端终止当前推理进程。流结束时，后端也会清理进程
