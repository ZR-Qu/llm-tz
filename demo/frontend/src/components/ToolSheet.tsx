import { AlertTriangle, CheckCircle2, Loader2, X } from "lucide-react";
import type { CompareResult, Metrics } from "../api/client";
import { EvidenceLog } from "./EvidenceLog";
import { RuntimeMetricsCard } from "./RuntimeMetricsCard";

type CompareSide = {
  text: string;
  status: "idle" | "running" | "done" | "error";
  note?: string;
  result?: CompareResult | null;
};

type Props = {
  open: boolean;
  activeTab: "compare" | "evidence";
  publicOnly: CompareSide;
  protectedRun: CompareSide;
  playback: boolean;
  evidence: string[];
  logs: string[];
  onTabChange: (tab: "compare" | "evidence") => void;
  onClose: () => void;
};

export function ToolSheet({
  open,
  activeTab,
  publicOnly,
  protectedRun,
  playback,
  evidence,
  logs,
  onTabChange,
  onClose,
}: Props) {
  if (!open) {
    return null;
  }

  return (
    <div className="absolute bottom-[116px] left-1/2 z-20 w-[min(920px,calc(100%-32px))] -translate-x-1/2 rounded-xl border border-zinc-200 bg-white shadow-[0_12px_32px_rgba(15,23,42,0.12)]">
      <div className="flex items-center justify-between border-b border-zinc-200 px-4 py-3">
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => onTabChange("compare")}
            className={`rounded-lg px-3 py-1.5 text-sm ${
              activeTab === "compare" ? "bg-zinc-100 text-zinc-950" : "text-zinc-500 hover:bg-zinc-50"
            }`}
          >
            对比结果
          </button>
          <button
            type="button"
            onClick={() => onTabChange("evidence")}
            className={`rounded-lg px-3 py-1.5 text-sm ${
              activeTab === "evidence" ? "bg-zinc-100 text-zinc-950" : "text-zinc-500 hover:bg-zinc-50"
            }`}
          >
            Evidence Log
          </button>
          {playback ? <span className="text-xs text-zinc-400">Demo playback</span> : null}
        </div>
        <button type="button" onClick={onClose} className="rounded-lg p-1.5 text-zinc-500 hover:bg-zinc-100">
          <X size={17} strokeWidth={1.5} />
        </button>
      </div>

      <div className="max-h-[38vh] overflow-y-auto p-4 thin-scrollbar">
        {activeTab === "compare" ? (
          <div className="grid grid-cols-2 gap-4">
            <CompareColumn
              title="Public-only"
              subtitle="缺少 TEE restore，输出退化"
              tone="amber"
              text={publicOnly.text}
              status={publicOnly.status}
              note={publicOnly.note}
              metrics={publicOnly.result?.metrics}
            />
            <CompareColumn
              title="Protected"
              subtitle="通过 OP-TEE TA restore 恢复可信输出"
              tone="green"
              text={protectedRun.text}
              status={protectedRun.status}
              metrics={protectedRun.result?.metrics}
            />
          </div>
        ) : (
          <EvidenceLog evidence={evidence} logs={logs} />
        )}
      </div>
    </div>
  );
}

function CompareColumn({
  title,
  subtitle,
  tone,
  text,
  status,
  metrics,
  note,
}: {
  title: string;
  subtitle: string;
  tone: "amber" | "green";
  text: string;
  status: "idle" | "running" | "done" | "error";
  note?: string;
  metrics?: Metrics | null;
}) {
  const icon =
    status === "running" ? (
      <Loader2 size={15} strokeWidth={1.6} className="animate-spin text-zinc-500" />
    ) : tone === "amber" ? (
      <AlertTriangle size={15} strokeWidth={1.6} className="text-[#b45309]" />
    ) : (
      <CheckCircle2 size={15} strokeWidth={1.6} className="text-[#166534]" />
    );

  return (
    <div className="rounded-xl border border-zinc-200 bg-[#fbfbfb] p-4">
      <div className="mb-3 flex items-start justify-between gap-3">
        <div>
          <div className="flex items-center gap-2 text-sm font-semibold text-zinc-900">
            {icon}
            {title}
          </div>
          <div className="mt-1 text-xs text-zinc-500">{subtitle}</div>
        </div>
        <span
          className={`rounded-md px-2 py-1 text-xs ${
            tone === "amber" ? "bg-[#fef7ed] text-[#b45309]" : "bg-[#eef5f0] text-[#166534]"
          }`}
        >
          {status === "running" ? "运行中" : tone === "amber" ? "输出退化" : "已恢复"}
        </span>
      </div>
      <div className="min-h-32 max-h-56 overflow-y-auto whitespace-pre-wrap rounded-lg border border-zinc-200 bg-white p-3 text-sm leading-6 text-zinc-800 thin-scrollbar">
        {text || <span className="text-zinc-400">等待运行...</span>}
      </div>
      {note ? <div className="mt-2 text-xs text-zinc-500">{note}</div> : null}
      <div className="mt-3">
        <RuntimeMetricsCard metrics={metrics} />
      </div>
    </div>
  );
}
