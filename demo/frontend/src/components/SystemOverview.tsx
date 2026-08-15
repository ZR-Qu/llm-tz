import { CheckCircle2, Cpu, Database, KeyRound, LockKeyhole, ShieldCheck } from "lucide-react";
import type { Metrics, Mode, StatusResponse, TrustState } from "../api/client";
import { RuntimeMetricsCard } from "./RuntimeMetricsCard";

type Props = {
  mode: Mode;
  status?: StatusResponse | null;
  trust?: TrustState | null;
  metrics?: Metrics | null;
  sessionActive: boolean;
};

const pipeline = [
  { title: "llama.cpp runtime", detail: "负责模型解析、推理调度和前后处理", icon: Database },
  { title: "RKNPU public compute", detail: "执行公开权重上的主要矩阵计算", icon: Cpu },
  { title: "OP-TEE restore gate", detail: "校验策略绑定并保护关键恢复信息", icon: LockKeyhole },
  { title: "trusted output", detail: "完成可信校正后返回推理结果", icon: ShieldCheck },
];

export function SystemOverview({ mode, status, trust, metrics, sessionActive }: Props) {
  const ffnBlocks = trust?.protected_ffn_blocks ?? status?.protected_ffn_blocks ?? 0;
  const actBlocks = trust?.activation_group_blocks ?? status?.activation_group_blocks ?? 0;

  return (
    <main className="min-w-0 flex-1 overflow-y-auto bg-[#f7f7f8] px-7 py-5 thin-scrollbar">
      <div className="mx-auto max-w-[940px] space-y-4">
        <section className="rounded-xl border border-zinc-200 bg-white p-5 shadow-[0_1px_2px_rgba(15,23,42,0.04)]">
          <div className="flex items-start justify-between gap-4">
            <div>
              <h2 className="text-base font-semibold text-zinc-950">系统概览</h2>
              <p className="mt-1 text-sm leading-6 text-zinc-500">
                LLM-TZ 基于 rkllama/llama.cpp 推理框架，将公开计算保留在 REE 与 RKNPU 路径中，将策略校验和关键恢复信息保护在 OP-TEE 中
              </p>
            </div>
            <div className="rounded-lg border border-zinc-200 bg-zinc-50 px-3 py-2 text-xs text-zinc-600">
              {mode === "tee" ? "Protected Path" : mode === "tnb" ? "TNB direct-core Path" : mode === "public-only" ? "Public-only Path" : "Baseline Path"}
            </div>
          </div>
        </section>

        <section className="grid grid-cols-4 gap-3">
          <SummaryTile label="TEE Session" value={sessionActive ? "Active" : status?.tee_session || "Ready"} />
          <SummaryTile label="Policy Binding" value={status?.policy_binding || "Configured"} />
          <SummaryTile label="FFN Blocks" value={ffnBlocks ? String(ffnBlocks) : "-"} />
          <SummaryTile label="Activation Blocks" value={actBlocks ? String(actBlocks) : "-"} />
        </section>

        <section className="rounded-xl border border-zinc-200 bg-white p-5">
          <div className="mb-4 flex items-center gap-2">
            <KeyRound size={17} strokeWidth={1.6} className="text-zinc-700" />
            <h3 className="text-sm font-semibold text-zinc-900">可信推理路径</h3>
          </div>
          <div className="grid grid-cols-4 gap-3">
            {pipeline.map((step, index) => {
              const Icon = step.icon;
              return (
                <div key={step.title} className="rounded-lg border border-zinc-200 bg-[#fbfbfb] p-3">
                  <div className="mb-3 flex items-center justify-between">
                    <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-white text-zinc-700">
                      <Icon size={16} strokeWidth={1.5} />
                    </div>
                    <span className="text-xs text-zinc-400">0{index + 1}</span>
                  </div>
                  <div className="text-sm font-medium text-zinc-900">{step.title}</div>
                  <div className="mt-1 text-xs leading-5 text-zinc-500">{step.detail}</div>
                </div>
              );
            })}
          </div>
        </section>

        <section className="grid grid-cols-[1fr_320px] gap-4">
          <div className="rounded-xl border border-zinc-200 bg-white p-5">
            <div className="mb-4 flex items-center gap-2">
              <CheckCircle2 size={17} strokeWidth={1.6} className="text-[#166534]" />
              <h3 className="text-sm font-semibold text-zinc-900">运行状态</h3>
            </div>
            <div className="grid grid-cols-2 gap-3 text-sm">
              <StateRow label="RKNPU Measurement" value={trust?.rknpu_measurement || status?.rknpu_measurement || "Configured"} />
              <StateRow label="TA Restore" value={trust?.ta_secret_restore || status?.ta_secret_restore || "Configured"} />
              <StateRow label="Protected Inference" value={trust?.protected_inference || status?.protected_inference || "Configured"} />
              <StateRow label="Status Source" value={status?.source || "frontend"} />
            </div>
          </div>
          <div className="rounded-xl border border-zinc-200 bg-white p-5">
            <h3 className="mb-4 text-sm font-semibold text-zinc-900">最近一次运行</h3>
            <RuntimeMetricsCard metrics={metrics} />
          </div>
        </section>
      </div>
    </main>
  );
}

function SummaryTile({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-xl border border-zinc-200 bg-white p-4">
      <div className="text-xs text-zinc-500">{label}</div>
      <div className="mt-2 text-lg font-semibold text-zinc-950">{value}</div>
    </div>
  );
}

function StateRow({ label, value }: { label: string; value: string }) {
  const active = ["Active", "Verified", "Enabled", "On"].includes(value);
  return (
    <div className="flex items-center justify-between rounded-lg bg-zinc-50 px-3 py-2">
      <span className="text-zinc-600">{label}</span>
      <span className={active ? "text-[#166534]" : "text-zinc-500"}>{value}</span>
    </div>
  );
}
