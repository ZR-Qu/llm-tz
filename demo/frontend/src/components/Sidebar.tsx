import { FileText, MessageSquareText, Settings, ShieldCheck, TerminalSquare } from "lucide-react";
import type { Mode } from "../api/client";

const navItems = [
  { label: "Chat Demo", icon: MessageSquareText, active: true },
  { label: "系统概览", icon: ShieldCheck },
  { label: "Logs", icon: TerminalSquare },
  { label: "Attack Lab", icon: FileText, planned: true },
  { label: "设置", icon: Settings },
];

type Props = {
  mode: Mode;
};

export function Sidebar({ mode }: Props) {
  return (
    <aside className="flex h-screen w-[232px] shrink-0 flex-col border-r border-zinc-200 bg-[#fbfbfb] px-3 py-4">
      <div className="mb-7 flex items-center gap-3 px-2">
        <div className="flex h-8 w-8 items-center justify-center rounded-lg border border-zinc-200 bg-white">
          <ShieldCheck size={18} strokeWidth={1.6} className="text-zinc-700" />
        </div>
        <div>
          <div className="text-sm font-semibold text-zinc-950">LLM-TZ Demo</div>
          <div className="text-xs text-zinc-500">可信端侧大模型推理</div>
        </div>
      </div>

      <nav className="space-y-1">
        {navItems.map((item) => {
          const Icon = item.icon;
          return (
            <button
              key={item.label}
              className={`flex h-10 w-full items-center justify-between rounded-lg px-3 text-sm transition ${
                item.active ? "bg-[#eef5f0] text-zinc-950" : "text-zinc-600 hover:bg-zinc-100"
              }`}
              type="button"
            >
              <span className="flex items-center gap-3">
                <Icon size={17} strokeWidth={1.5} />
                {item.label}
              </span>
              {item.planned ? (
                <span className="rounded border border-zinc-200 px-1.5 py-0.5 text-[10px] text-zinc-500">
                  Planned
                </span>
              ) : null}
            </button>
          );
        })}
      </nav>

      <div className="mt-auto rounded-lg border border-zinc-200 bg-white px-3 py-3 text-xs text-zinc-500">
        <div className="mb-1 flex items-center gap-2 text-zinc-700">
          <span className={`h-2 w-2 rounded-full ${mode === "tee" ? "bg-[#166534]" : mode === "public-only" ? "bg-[#b45309]" : "bg-zinc-400"}`} />
          {mode === "tee" ? "Protected Active" : mode === "public-only" ? "Public-only Degraded" : "Baseline (No TEE)"}
        </div>
        <div>v2.13 Demo · RKNPU / OP-TEE</div>
      </div>
    </aside>
  );
}
