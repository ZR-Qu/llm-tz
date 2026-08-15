import { Copy, Loader2, MessageSquare, Power, ScrollText, Send, ShieldCheck, Square } from "lucide-react";
import { useEffect, useMemo, useRef } from "react";
import ReactMarkdown from "react-markdown";
import rehypeKatex from "rehype-katex";
import remarkBreaks from "remark-breaks";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import type { InferResponse, Metrics, Mode } from "../api/client";

type Props = {
  mode: Mode;
  conversationMode: "single" | "continuous";
  sessionActive: boolean;
  sessionStarting: boolean;
  prompt: string;
  answer: string;
  messages: Array<{ role: "user" | "assistant"; content: string }>;
  metrics?: Metrics | null;
  loading: boolean;
  busy: boolean;
  lastRun?: InferResponse | null;
  onConversationModeChange: (mode: "single" | "continuous") => void;
  onSessionStart: () => void;
  onSessionStop: () => void;
  onPromptChange: (prompt: string) => void;
  onSubmit: () => void;
  onStop: () => void;
  onEvidence: () => void;
};

export function ChatPanel({
  mode,
  conversationMode,
  sessionActive,
  sessionStarting,
  prompt,
  answer,
  messages,
  metrics,
  loading,
  busy,
  lastRun,
  onConversationModeChange,
  onSessionStart,
  onSessionStop,
  onPromptChange,
  onSubmit,
  onStop,
  onEvidence,
}: Props) {
  const answerRef = useRef<HTMLDivElement | null>(null);
  const userScrolledUp = useRef(false);
  const rendered = useMemo(() => {
    const raw = lastRun?.raw_output || answer;
    return splitThink(raw);
  }, [answer, lastRun?.raw_output]);
  const continuous = conversationMode === "continuous";

  const handleScroll = () => {
    const el = answerRef.current;
    if (!el) return;
    userScrolledUp.current = el.scrollHeight - el.scrollTop - el.clientHeight > 40;
  };

  useEffect(() => {
    if (userScrolledUp.current) return;
    const el = answerRef.current;
    if (!el) return;
    requestAnimationFrame(() => {
      if (answerRef.current) {
        answerRef.current.scrollTop = answerRef.current.scrollHeight;
      }
    });
  }, [answer, lastRun?.raw_output, messages, loading, busy, mode]);

  return (
    <main className="relative flex min-w-0 flex-1 flex-col overflow-hidden bg-[#f7f7f8]">
      <div className="mx-auto flex min-h-0 w-full max-w-[940px] flex-1 flex-col px-7 py-4">
        <div className="flex min-h-0 flex-1 flex-col rounded-xl border border-zinc-200 bg-white p-4 shadow-[0_1px_2px_rgba(15,23,42,0.04)]">
          <div className="mb-3 flex items-center justify-between">
            <div className="flex items-center gap-3">
              <div className="flex h-8 w-8 items-center justify-center rounded-lg border border-zinc-200 bg-white text-zinc-700">
                <ShieldCheck size={17} strokeWidth={1.5} />
              </div>
              <div>
                <div className="text-sm font-semibold text-zinc-900">
                  {mode === "tee" ? "LLM-TZ Agent" : mode === "tnb" ? "TNB Agent" : mode === "public-only" ? "Public-only Path" : "Baseline Model"}
                </div>
                <div className="text-xs text-zinc-500">
                  {mode === "tee" ? "Protected Path Active" : mode === "tnb" ? "TNB direct-core Path Active" : mode === "public-only" ? "输出退化（缺少 TEE restore）" : "原始模型（无 TEE 保护）"}
                </div>
              </div>
            </div>
            <div className="flex items-center gap-2">
              <div className="flex rounded-lg border border-zinc-200 bg-zinc-50 p-0.5 text-xs">
                <button
                  type="button"
                  onClick={() => onConversationModeChange("single")}
                  className={`h-7 rounded-md px-2.5 ${conversationMode === "single" ? "bg-white text-zinc-900 shadow-sm" : "text-zinc-500 hover:text-zinc-800"}`}
                >
                  单次
                </button>
                <button
                  type="button"
                  onClick={() => onConversationModeChange("continuous")}
                  disabled={mode !== "tee"}
                  className={`h-7 rounded-md px-2.5 ${continuous ? "bg-white text-zinc-900 shadow-sm" : "text-zinc-500 hover:text-zinc-800"} disabled:cursor-not-allowed disabled:text-zinc-300`}
                >
                  连续
                </button>
              </div>
              {busy || sessionStarting ? (
                <div className="flex items-center gap-2 text-xs text-zinc-500">
                  <Loader2 size={14} strokeWidth={1.6} className="animate-spin" />
                  {sessionStarting ? "正在启动会话" : "正在运行"}
                </div>
              ) : null}
            </div>
          </div>

          {lastRun && lastRun.mode !== mode ? (
            <div className="mb-3 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-800">
              当前结果来自 {modeLabel(lastRun.mode)} 模式。切换到 {modeLabel(mode)} 后请重新运行。
            </div>
          ) : null}
          <div ref={answerRef} onScroll={handleScroll} className="min-h-0 flex-1 overflow-y-auto pr-1 text-[15px] leading-7 text-zinc-800 thin-scrollbar">
            {continuous && messages.length > 0 ? (
              <div className="space-y-5">
                {messages.map((message, index) =>
                  message.role === "user" ? (
                    <div key={index} className="flex justify-end">
                      <div className="max-w-[72%] rounded-2xl bg-zinc-100 px-4 py-2.5 text-sm leading-6 text-zinc-900">
                        {message.content}
                      </div>
                    </div>
                  ) : (
                    <AssistantBubble key={index} text={message.content} />
                  ),
                )}
              </div>
            ) : answer && (rendered.pre || rendered.think || rendered.post) ? (
              <>
                <div className="mb-5 flex justify-end">
                  <div className="max-w-[72%] rounded-2xl bg-zinc-100 px-4 py-2.5 text-sm leading-6 text-zinc-900">
                    {prompt}
                  </div>
                </div>
                <AssistantMessage pre={rendered.pre} think={rendered.think} post={rendered.post} />
              </>
            ) : busy || sessionStarting ? (
              sessionStarting ? "正在启动连续会话..." : "正在加载模型..."
            ) : (
              "输入问题后运行当前模型"
            )}
          </div>

          <div className="mt-3 flex shrink-0 flex-wrap items-center justify-between gap-2 border-t border-zinc-100 pt-3">
            <div className="flex items-center gap-2">
              <GeneratedTokensPill metrics={metrics} />
            </div>
            <div className="flex flex-wrap items-center gap-2 text-sm text-zinc-500">
              <button className="flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 hover:bg-zinc-50" type="button">
                <Copy size={15} strokeWidth={1.5} />
                复制
              </button>
              <button className="flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 hover:bg-zinc-50" type="button" onClick={onEvidence}>
                <ScrollText size={15} strokeWidth={1.5} />
                Evidence Log · {lastRun?.evidence.length || 0}条证据
              </button>
            </div>
          </div>
        </div>
      </div>

      <div className="sticky bottom-0 mx-auto w-full max-w-[940px] bg-[#f7f7f8] px-7 pb-4">
        <div className="rounded-2xl border border-zinc-200 bg-white p-3 shadow-[0_8px_24px_rgba(15,23,42,0.08)]">
          <textarea
            value={prompt}
            onChange={(event: { target: { value: string } }) => onPromptChange(event.target.value)}
            rows={2}
            className="block w-full resize-none rounded-xl border-0 bg-transparent px-2 py-2 text-sm leading-6 text-zinc-900 outline-none placeholder:text-zinc-400"
            placeholder={mode === "tee" ? "向 Protected 路径提问..." : mode === "tnb" ? "向 TNB direct-core 路径提问..." : mode === "public-only" ? "向 Public-only 路径提问（输出将退化）..." : "向 Baseline 原始模型提问..."}
          />
          <div className="mt-2 flex items-center justify-between border-t border-zinc-100 pt-2">
            <div className="text-xs text-zinc-400">
              {continuous
                ? sessionActive
                  ? "连续对话已启动，当前上下文会保留在常驻 TEE server 中"
                  : "启动连续对话后可连续追问，当前仅支持 Protected 路径"
                : "顶部切换路径后运行，Public-only 会展示退化输出"}
            </div>
            {busy ? (
              <button
                type="button"
                onClick={onStop}
                className="flex h-9 items-center gap-2 rounded-lg border border-zinc-200 bg-white px-4 text-sm text-zinc-700 hover:border-red-700 hover:bg-red-700 hover:text-white"
              >
                <Square size={14} strokeWidth={2} />
                停止
              </button>
            ) : continuous && !sessionActive ? (
              <button
                type="button"
                onClick={onSessionStart}
                disabled={sessionStarting || mode !== "tee"}
                className="flex h-9 items-center gap-2 rounded-lg bg-zinc-900 px-4 text-sm text-white disabled:cursor-not-allowed disabled:bg-zinc-300"
              >
                {sessionStarting ? <Loader2 size={15} strokeWidth={1.6} className="animate-spin" /> : <Power size={15} strokeWidth={1.6} />}
                启动连续对话
              </button>
            ) : (
              <div className="flex items-center gap-2">
                {continuous ? (
                  <button
                    type="button"
                    onClick={onSessionStop}
                    className="flex h-9 items-center gap-2 rounded-lg border border-zinc-200 bg-white px-3 text-sm text-zinc-700 hover:border-red-700 hover:bg-red-700 hover:text-white"
                  >
                    <Square size={14} strokeWidth={2} />
                    结束连续对话
                  </button>
                ) : null}
                <button
                  type="button"
                  onClick={onSubmit}
                  disabled={!prompt.trim() || (continuous && !sessionActive)}
                  className="flex h-9 items-center gap-2 rounded-lg bg-zinc-900 px-4 text-sm text-white disabled:cursor-not-allowed disabled:bg-zinc-300"
                >
                  {continuous ? <MessageSquare size={15} strokeWidth={1.6} /> : <Send size={15} strokeWidth={1.6} />}
                  {continuous ? "发送" : "运行"}
                </button>
              </div>
            )}
          </div>
        </div>
      </div>
    </main>
  );
}

function modeLabel(mode: Mode): string {
  return mode === "tee" ? "Protected" : mode === "tnb" ? "TNB" : mode === "public-only" ? "Public-only" : "Baseline";
}

function AssistantBubble({ text }: { text: string }) {
  const rendered = splitThink(text);
  return (
    <div className="max-w-[86%]">
      <AssistantMessage pre={rendered.pre} think={rendered.think} post={rendered.post} />
    </div>
  );
}

function AssistantMessage({ pre, think, post }: { pre: string; think: string; post: string }) {
  return (
    <div className="space-y-4">
      {pre ? <MarkdownText text={pre} /> : null}
      {think ? <ThinkBlock text={think} /> : null}
      {post ? <MarkdownText text={post} /> : null}
    </div>
  );
}

function MarkdownText({ text }: { text: string }) {
  return (
    <div className="markdown-body">
      <ReactMarkdown remarkPlugins={[remarkGfm, remarkMath, remarkBreaks]} rehypePlugins={[rehypeKatex]}>
        {text}
      </ReactMarkdown>
    </div>
  );
}

function ThinkBlock({ text }: { text: string }) {
  return (
    <details open className="rounded-lg border border-zinc-200 bg-zinc-50 px-4 py-3 text-sm text-zinc-500">
      <summary className="cursor-pointer select-none list-none text-xs font-medium uppercase tracking-wide text-zinc-400">
        思考过程
      </summary>
      <blockquote className="mt-3 border-l-2 border-zinc-300 pl-3 whitespace-pre-wrap break-words leading-6 text-zinc-500">
        {text}
      </blockquote>
    </details>
  );
}

function isGarbageLine(line: string): boolean {
  const s = line.trim();
  if (!s) return true;
  if (/^[\s▀-▟─-╿|+\-><]+$/.test(s)) return true; // banner / box chars
  if (/^>/.test(s)) return true; // prompt echo
  if (/^(LLM_TZ_BENCH|\\\[ ?Prompt:|Exiting|llama_memory_breakdown_print:)/.test(s)) return true;
  if (/^(build|model|modalities)\s+:/.test(s)) return true;
  if (/^(available commands:|\/)/.test(s)) return true;
  if (/^Loading model/.test(s)) return true;
  return false;
}

function cleanText(text: string): string {
  return text
    .replace(/\r/g, "")
    .split("\n")
    .filter((line) => !isGarbageLine(line))
    .join("\n")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
}

function splitThink(text: string): { pre: string; think: string; post: string } {
  const normalized = text.replace(/\r/g, "");
  const start = normalized.indexOf("<think>");
  if (start === -1) {
    return { pre: "", think: "", post: cleanText(normalized) };
  }
  const end = normalized.indexOf("</think>");
  const beforeThink = normalized.slice(0, start);
  const thinkContent = end !== -1 && end > start
    ? normalized.slice(start + 7, end)
    : normalized.slice(start + 7);
  const afterThink = end !== -1 && end > start
    ? normalized.slice(end + 8)
    : "";
  return {
    pre: cleanText(beforeThink),
    think: thinkContent.trim(),
    post: cleanText(afterThink),
  };
}

function GeneratedTokensPill({ metrics }: { metrics?: Metrics | null }) {
  const generated = metrics?.generated_n;
  const tps = metrics?.throughput_tps;
  return (
    <div className="inline-flex items-center gap-3 rounded-full border border-zinc-200 bg-zinc-50 px-3 py-1 text-xs text-zinc-500">
      <span>Tokens <span className="font-medium text-zinc-900">{generated != null ? generated : "-"}</span></span>
      {tps != null ? <span>Throughput <span className="font-medium text-zinc-900">{tps.toFixed(1)} tok/s</span></span> : null}
    </div>
  );
}
