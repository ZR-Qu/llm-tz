import { CheckCircle2, MessageSquare, Power, Settings, ShieldCheck, Square } from "lucide-react";
import type { Mode, StatusResponse } from "../api/client";
import { ModeSelector } from "./ModeSelector";

type Props = {
  mode: Mode;
  status?: StatusResponse | null;
  sessionActive: boolean;
  sessionStarting: boolean;
  onModeChange: (mode: Mode) => void;
  onSessionStart: () => void;
  onSessionStop: () => void;
};

export function SettingsView({
  mode,
  status,
  sessionActive,
  sessionStarting,
  onModeChange,
  onSessionStart,
  onSessionStop,
}: Props) {
  return (
    <main className="min-w-0 flex-1 overflow-y-auto bg-[#f7f7f8] px-7 py-5 thin-scrollbar">
      <div className="mx-auto max-w-[940px] space-y-4">
        <section className="rounded-xl border border-zinc-200 bg-white p-5 shadow-[0_1px_2px_rgba(15,23,42,0.04)]">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg border border-zinc-200 bg-zinc-50 text-zinc-700">
              <Settings size={18} strokeWidth={1.5} />
            </div>
            <div>
              <h2 className="text-base font-semibold text-zinc-950">设置</h2>
              <p className="mt-0.5 text-sm text-zinc-500">调整演示路径，查看当前部署和会话状态</p>
            </div>
          </div>
        </section>

        <section className="grid grid-cols-[1fr_340px] gap-4">
          <div className="rounded-xl border border-zinc-200 bg-white p-5">
            <div className="mb-4 flex items-center gap-2">
              <ShieldCheck size={17} strokeWidth={1.6} className="text-zinc-700" />
              <h3 className="text-sm font-semibold text-zinc-900">推理路径</h3>
            </div>
            <ModeSelector mode={mode} onChange={onModeChange} />
            <div className="mt-4 grid grid-cols-4 gap-3">
              <ModeNote title="Baseline" text="原始模型路径，用作效果和性能参照" active={mode === "baseline"} />
              <ModeNote title="Public-only" text="公开模型单独运行，用于展示保护后的退化效果" active={mode === "public-only"} />
              <ModeNote title="Protected" text="通过 OP-TEE 与 RKNPU 协同完成可信推理" active={mode === "tee"} />
              <ModeNote title="TNB" text="通过 TNB PTA 承载安全 NPU 数据面" active={mode === "tnb"} />
            </div>
          </div>

          <div className="rounded-xl border border-zinc-200 bg-white p-5">
            <div className="mb-4 flex items-center gap-2">
              <MessageSquare size={17} strokeWidth={1.6} className="text-zinc-700" />
              <h3 className="text-sm font-semibold text-zinc-900">连续对话</h3>
            </div>
            <div className="mb-4 rounded-lg bg-zinc-50 px-3 py-2 text-sm text-zinc-600">
              当前状态：<span className={sessionActive ? "font-medium text-[#166534]" : "font-medium text-zinc-900"}>{sessionActive ? "已启动" : "未启动"}</span>
            </div>
            {sessionActive ? (
              <button
                type="button"
                onClick={onSessionStop}
                className="flex h-9 w-full items-center justify-center gap-2 rounded-lg border border-zinc-200 bg-white px-4 text-sm text-zinc-700 hover:border-red-700 hover:bg-red-700 hover:text-white"
              >
                <Square size={14} strokeWidth={2} />
                结束连续对话
              </button>
            ) : (
              <button
                type="button"
                onClick={onSessionStart}
                disabled={mode !== "tee" || sessionStarting}
                className="flex h-9 w-full items-center justify-center gap-2 rounded-lg bg-zinc-900 px-4 text-sm text-white disabled:cursor-not-allowed disabled:bg-zinc-300"
              >
                <Power size={15} strokeWidth={1.6} />
                {sessionStarting ? "正在启动" : "启动连续对话"}
              </button>
            )}
          </div>
        </section>

        <section className="grid grid-cols-2 gap-4">
          <div className="rounded-xl border border-zinc-200 bg-white p-5">
            <div className="mb-4 flex items-center gap-2">
              <CheckCircle2 size={17} strokeWidth={1.6} className="text-[#166534]" />
              <h3 className="text-sm font-semibold text-zinc-900">当前保护配置</h3>
            </div>
            <div className="space-y-2 text-sm">
              <SettingRow label="Policy Binding" value={status?.policy_binding || "Configured"} />
              <SettingRow label="RKNPU Measurement" value={status?.rknpu_measurement || "Configured"} />
              <SettingRow label="TA Restore" value={status?.ta_secret_restore || "Configured"} />
              <SettingRow label="Protected FFN Blocks" value={String(status?.protected_ffn_blocks ?? "-")} />
              <SettingRow label="Activation Group Blocks" value={String(status?.activation_group_blocks ?? "-")} />
            </div>
          </div>

          <div className="rounded-xl border border-zinc-200 bg-white p-5">
            <h3 className="mb-4 text-sm font-semibold text-zinc-900">部署路径</h3>
            <div className="space-y-2 text-sm">
              <PathRow label="Project Root" value="./" />
              <PathRow label="LLM-TZ Source" value="./llm-tz" />
              <PathRow label="Policy" value="/opt/llm-tz/policies/<policy-id>/policy.json" />
              <PathRow label="Protected Model" value="/opt/llm-tz/policies/qwen3-1.7b-0.35/public_ffn_orthmix.gguf" />
              <PathRow label="Runtime Meta" value="/opt/llm-tz/policies/<policy-id>/runtime_public.meta.json" />
            </div>
          </div>
        </section>
      </div>
    </main>
  );
}

function ModeNote({ title, text, active }: { title: string; text: string; active: boolean }) {
  return (
    <div className={`rounded-lg border p-3 ${active ? "border-[#166534] bg-[#eef5f0]" : "border-zinc-200 bg-zinc-50"}`}>
      <div className="text-xs font-medium text-zinc-900">{title}</div>
      <div className="mt-1 text-xs leading-5 text-zinc-500">{text}</div>
    </div>
  );
}

function SettingRow({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex items-center justify-between rounded-lg bg-zinc-50 px-3 py-2">
      <span className="text-zinc-600">{label}</span>
      <span className="font-medium text-zinc-900">{value}</span>
    </div>
  );
}

function PathRow({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-lg bg-zinc-50 px-3 py-2">
      <div className="text-xs text-zinc-500">{label}</div>
      <div className="mt-1 break-all font-mono text-xs text-zinc-800">{value}</div>
    </div>
  );
}
