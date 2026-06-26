import { CheckCircle2, ChevronLeft, ChevronRight, ShieldCheck } from "lucide-react";
import type { StatusResponse, TrustState } from "../api/client";

type Props = {
  collapsed: boolean;
  status?: StatusResponse | null;
  trust?: TrustState | null;
  onToggle: () => void;
};

export function StatusCard({ collapsed, status, trust, onToggle }: Props) {
  if (collapsed) {
    return (
      <aside className="flex h-screen w-11 shrink-0 flex-col items-center border-l border-zinc-200 bg-[#fbfbfb] py-4">
        <button className="mb-5 rounded-lg p-2 text-zinc-500 hover:bg-zinc-100" type="button" onClick={onToggle}>
          <ChevronLeft size={17} strokeWidth={1.5} />
        </button>
        <ShieldCheck size={18} strokeWidth={1.5} className="text-[#166534]" />
      </aside>
    );
  }

  const ffnBlocks = trust?.protected_ffn_blocks ?? status?.protected_ffn_blocks ?? 0;
  const actBlocks = trust?.activation_group_blocks ?? status?.activation_group_blocks ?? 0;

  return (
    <aside className="h-screen w-[316px] shrink-0 overflow-y-auto border-l border-zinc-200 bg-[#fbfbfb] px-4 py-4 thin-scrollbar">
      <div className="mb-4 flex items-center justify-between">
        <div className="text-sm font-semibold text-zinc-900">Trust Rail</div>
        <button className="rounded-lg p-1.5 text-zinc-500 hover:bg-zinc-100" type="button" onClick={onToggle}>
          <ChevronRight size={17} strokeWidth={1.5} />
        </button>
      </div>

      <section className="rounded-xl border border-zinc-200 bg-white p-4 shadow-[0_1px_2px_rgba(15,23,42,0.04)]">
        <div className="mb-3 flex items-center gap-2">
          <CheckCircle2 size={17} strokeWidth={1.6} className="text-[#166534]" />
          <h2 className="text-sm font-semibold text-zinc-900">Security & Trust Status</h2>
        </div>
        <div className="space-y-2 text-sm">
          <StatusRow label="TEE Session" value={status?.tee_session || "Configured"} />
          <StatusRow label="Policy Binding" value={status?.policy_binding || "Configured"} />
          <StatusRow label="RKNPU Measurement" value={trust?.rknpu_measurement || status?.rknpu_measurement || "Configured"} />
          <StatusRow label="TA Secret Restore" value={trust?.ta_secret_restore || status?.ta_secret_restore || "Configured"} />
          <StatusRow label="Protected Inference" value={trust?.protected_inference || status?.protected_inference || "Configured"} />
        </div>
      </section>

      <section className="mt-3 rounded-xl border border-zinc-200 bg-white p-4">
        <h2 className="mb-3 text-sm font-semibold text-zinc-900">System Pipeline</h2>
        <ol className="space-y-3 text-sm text-zinc-600">
          {["REE / llama.cpp", "RKNPU public tensor path", "OP-TEE TA restore gate", "Protected linear low-rank restore", "Activation permutation guard"].map((item, index) => (
            <li key={item} className="flex gap-3">
              <span className="mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full border border-zinc-200 text-[11px] text-zinc-500">
                {index + 1}
              </span>
              <span>{item}</span>
            </li>
          ))}
        </ol>
      </section>

      <section className="mt-3 rounded-xl border border-zinc-200 bg-white p-4">
        <h2 className="mb-3 text-sm font-semibold text-zinc-900">Protection Scope</h2>
        <div className="grid grid-cols-2 gap-2">
          <div className="rounded-lg bg-zinc-50 p-3">
            <div className="text-[11px] text-zinc-500">FFN Blocks</div>
            <div className="mt-1 text-lg font-semibold text-zinc-900">{ffnBlocks || "-"}</div>
          </div>
          <div className="rounded-lg bg-zinc-50 p-3">
            <div className="text-[11px] text-zinc-500">Activation Groups</div>
            <div className="mt-1 text-lg font-semibold text-zinc-900">{actBlocks || "-"}</div>
          </div>
        </div>
      </section>
    </aside>
  );
}

function StatusRow({ label, value }: { label: string; value: string }) {
  const active = ["Active", "Verified", "Enabled", "On"].includes(value);
  return (
    <div className="flex items-center justify-between gap-3 rounded-lg bg-zinc-50 px-3 py-2">
      <span className="text-zinc-600">{label}</span>
      <span className="flex items-center gap-2">
        <span className={`text-xs ${active ? "text-[#166534]" : "text-zinc-500"}`}>{value}</span>
        <span className={`h-2 w-2 rounded-full ${active ? "animate-pulse bg-[#22c55e]" : "bg-zinc-300"}`} />
      </span>
    </div>
  );
}
