import { useEffect, useRef, useState } from "react";
import type { AttackName, AttackReport, CompareResult, InferResponse, Mode, StatusResponse } from "./api/client";
import { compare, getLatestAttackReport, getStatus, runAttack, stopInference, streamCompare, streamInfer } from "./api/client";
import { AttackLab } from "./components/AttackLab";
import { ChatPanel } from "./components/ChatPanel";
import { PipelineCard } from "./components/PipelineCard";
import { Sidebar } from "./components/Sidebar";
import { StatusCard } from "./components/StatusCard";
import { ToolSheet } from "./components/ToolSheet";
import { TopBar } from "./components/TopBar";

type CompareSide = {
  text: string;
  status: "idle" | "running" | "done" | "error";
  note?: string;
  result?: CompareResult | null;
};

const initialPrompt = "请一句话解释LLM-TZ如何结合RKNPU和OP-TEE实现可信端侧大模型推理";

export default function App() {
  const [mode, setMode] = useState<Mode>("tee");
  const [prompt, setPrompt] = useState(initialPrompt);
  const [answer, setAnswer] = useState("");
  const [loading, setLoading] = useState(false);
  const [lastRun, setLastRun] = useState<InferResponse | null>(null);
  const [status, setStatus] = useState<StatusResponse | null>(null);
  const [rightCollapsed, setRightCollapsed] = useState(false);
  const [toolOpen, setToolOpen] = useState(false);
  const [toolTab, setToolTab] = useState<"compare" | "evidence">("compare");
  const [playback, setPlayback] = useState(false);
  const [activeView, setActiveView] = useState<"chat" | "attack">("chat");
  const [attackReport, setAttackReport] = useState<AttackReport | null>(null);
  const [attackRunning, setAttackRunning] = useState(false);
  const [runningAttack, setRunningAttack] = useState<AttackName | "recommended" | null>(null);
  const [activeAttack, setActiveAttack] = useState<AttackName | null>("malicious-ca");
  const [publicOnly, setPublicOnly] = useState<CompareSide>({ text: "", status: "idle" });
  const [protectedRun, setProtectedRun] = useState<CompareSide>({ text: "", status: "idle" });
  const cancelStreamRef = useRef<(() => void) | null>(null);
  const lastRunModeRef = useRef<Mode | null>(null);

  useEffect(() => {
    getStatus()
      .then(setStatus)
      .catch(() => {
        setStatus(null);
      });
  }, []);

  useEffect(() => {
    return () => {
      cancelStreamRef.current?.();
    };
  }, []);

  const runSingle = () => {
    if (!prompt.trim()) {
      return;
    }
    cancelStreamRef.current?.();
    setToolOpen(false);
    setAnswer("");
    setLastRun(null);
    setLoading(true);

    cancelStreamRef.current = streamInfer(
      mode,
      prompt,
      undefined,
      (event) => {
        if (event.type === "start") {
          setAnswer("正在加载模型...");
        }
        if (event.type === "chunk") {
          setAnswer((prev) => (prev === "正在加载模型..." ? event.text : prev + event.text));
        }
        if (event.type === "done") {
          const result = event.result;
          setLastRun(result);
          lastRunModeRef.current = mode;
          if (result.status === "error") {
            setAnswer(result.error_summary || "运行失败，请查看详细日志。");
          } else {
            setAnswer(result.output || "运行完成，但没有解析到可展示输出。");
          }
          if (result.trust) {
            setStatus((prev) =>
              prev
                ? {
                    ...prev,
                    rknpu_measurement: result.trust!.rknpu_measurement,
                    ta_secret_restore: result.trust!.ta_secret_restore,
                    protected_inference: result.trust!.protected_inference,
                    protected_ffn_blocks: result.trust!.protected_ffn_blocks,
                    activation_group_blocks: result.trust!.activation_group_blocks,
                  }
                : prev,
            );
          }
          setLoading(false);
          cancelStreamRef.current = null;
        }
      },
      (error) => {
        setAnswer(error.message);
        setLoading(false);
        cancelStreamRef.current = null;
      },
    );
  };

  const runCompare = () => {
    if (!prompt.trim()) {
      return;
    }
    cancelStreamRef.current?.();
    setToolOpen(true);
    setToolTab("compare");
    setPlayback(false);
    setPublicOnly({ text: "", status: "idle" });
    setProtectedRun({ text: "", status: "idle" });

    cancelStreamRef.current = streamCompare(
      prompt,
      undefined,
      (event) => {
        if (event.type === "phase_start") {
          if (event.phase === "public-only") {
            setPublicOnly({ text: "", status: "running" });
            setProtectedRun({ text: "", status: "idle" });
          } else {
            setPublicOnly((current) => ({ ...current, status: "done" }));
            setProtectedRun({ text: "", status: "running" });
          }
        }
        if (event.type === "chunk") {
          if (event.phase === "public-only") {
            const stopped = event.text.includes("未恢复受保护变换，Public-only 输出退化并停止");
            setPublicOnly((current) => ({
              ...current,
              text: stopped ? current.text : current.text + event.text,
              note: stopped ? "未恢复受保护变换，Public-only 输出退化并停止" : current.note,
            }));
          } else {
            setProtectedRun((current) => ({ ...current, text: current.text + event.text }));
          }
        }
        if (event.type === "phase_done") {
          if (event.phase === "public-only") {
            setPublicOnly((current) => ({
              ...current,
              status: "done",
              result: {
                mode: "public-only",
                status: "success",
                semantic_status: event.semantic_status,
                n_predict: 48,
                output: current.text,
                metrics: event.metrics,
                evidence: event.evidence,
              },
            }));
          } else {
            setProtectedRun((current) => ({
              ...current,
              status: "done",
              result: {
                mode: "tee",
                status: "success",
                semantic_status: event.semantic_status,
                n_predict: 128,
                output: current.text,
                metrics: event.metrics,
                evidence: event.evidence,
              },
            }));
          }
        }
        if (event.type === "done") {
          cancelStreamRef.current = null;
        }
      },
      () => {
        cancelStreamRef.current = null;
        runComparePlayback();
      },
    );
  };

  const runComparePlayback = async () => {
    setPlayback(true);
    setPublicOnly({ text: "", status: "running" });
    setProtectedRun({ text: "", status: "idle" });
    try {
      const result = await compare(prompt);
      setPublicOnly({
        text: result.public_only.output,
        status: "done",
        result: result.public_only,
      });
      setProtectedRun({
        text: result.protected.output,
        status: "done",
        result: result.protected,
      });
      lastRunModeRef.current = mode;
      if (result.protected.trust) {
        setLastRun({
          mode: "tee",
          status: "success",
          output: result.protected.output,
          metrics: result.protected.metrics,
          trust: result.protected.trust,
          evidence: result.protected.evidence,
          logs: [],
        });
      }
    } catch (error) {
      let message = error instanceof Error ? error.message : String(error);
      try {
        const parsed = JSON.parse(message);
        message = parsed.error_summary || parsed.message || message;
      } catch {
        // not JSON, use raw message
      }
      setPublicOnly((current) => ({ ...current, status: "error", text: current.text || message }));
      setProtectedRun((current) => ({ ...current, status: "error", text: current.text || message }));
    }
  };

  const runAttackLab = async (name: AttackName | "recommended") => {
    if (busy || attackRunning) {
      return;
    }
    if (name !== "recommended") {
      setActiveAttack(name);
    } else if (!activeAttack) {
      setActiveAttack("malicious-ca");
    }
    setAttackRunning(true);
    setRunningAttack(name);
    try {
      const report = await runAttack(name);
      setAttackReport(report);
    } catch {
      try {
        const latest = await getLatestAttackReport();
        setAttackReport({ ...latest, fallback: true });
      } catch {
        setAttackReport({
          timestamp: "",
          fallback: true,
          summary: { status: "error", passed: 0, total: 0, message: "攻击验证运行失败，且没有最近结果" },
          results: [],
        });
      }
    } finally {
      setAttackRunning(false);
      setRunningAttack(null);
    }
  };

  const loadLatestAttack = async () => {
    try {
      const latest = await getLatestAttackReport();
      setAttackReport(latest);
    } catch {
      setAttackReport({
        timestamp: "",
        fallback: true,
        summary: { status: "ready", passed: 0, total: 0, message: "没有最近一次攻击验证结果" },
        results: [],
      });
    }
  };

  const handleModeChange = (nextMode: Mode) => {
    if (nextMode === mode) {
      return;
    }
    setMode(nextMode);
  };

  const comparing = toolOpen && (publicOnly.status === "running" || protectedRun.status === "running");
  const busy = loading || comparing || attackRunning;
  const evidence = [
    ...(lastRun?.evidence || []),
    ...(publicOnly.result?.evidence || []),
    ...(protectedRun.result?.evidence || []),
  ].slice(-8);
  const logs = lastRun?.logs || [];
  const trust = lastRun?.trust || protectedRun.result?.trust || null;
  const metrics = lastRun?.metrics || protectedRun.result?.metrics || null;

  return (
    <div className="flex h-screen overflow-hidden bg-[#f7f7f8] text-zinc-950">
      <Sidebar mode={mode} activeView={activeView} onViewChange={setActiveView} />
      <div className="flex min-w-0 flex-1 flex-col">
        <TopBar mode={mode} onModeChange={handleModeChange} />
        <div className="border-b border-zinc-200 bg-[#f7f7f8] px-7 py-3">
          <div className="mx-auto max-w-[940px]">
            <PipelineCard />
          </div>
        </div>
        <div className="relative flex min-h-0 flex-1">
          {activeView === "attack" ? (
            <AttackLab
              report={attackReport}
              running={attackRunning}
              runningName={runningAttack}
              activeName={activeAttack}
              onActiveNameChange={setActiveAttack}
              onRun={runAttackLab}
              onLoadLatest={loadLatestAttack}
            />
          ) : (
            <>
              <ChatPanel
                mode={mode}
                prompt={prompt}
                answer={answer}
                metrics={metrics}
                loading={loading}
                busy={busy}
                lastRun={lastRun}
                onPromptChange={setPrompt}
                onSubmit={runSingle}
                onStop={() => {
                  cancelStreamRef.current?.();
                  cancelStreamRef.current = null;
                  stopInference().catch(() => {
                    // The stream finally block still performs cleanup.
                  });
                  setLoading(false);
                }}
                onEvidence={() => {
                  setToolOpen(true);
                  setToolTab("evidence");
                }}
              />
              <ToolSheet
                open={toolOpen}
                activeTab={toolTab}
                publicOnly={publicOnly}
                protectedRun={protectedRun}
                playback={playback}
                evidence={evidence}
                logs={logs}
                onTabChange={setToolTab}
                onClose={() => setToolOpen(false)}
              />
            </>
          )}
        </div>
      </div>
      <StatusCard
        collapsed={rightCollapsed}
        status={status}
        trust={trust}
        onToggle={() => setRightCollapsed((value) => !value)}
      />
    </div>
  );
}
