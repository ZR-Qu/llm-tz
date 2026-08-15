import { FileText, MessageSquareText, Settings, ShieldCheck, TerminalSquare } from "lucide-react";
import type { Mode } from "../api/client";

export type AppView = "chat" | "overview" | "logs" | "attack" | "settings";

const navItems = [
  { id: "chat", label: "Chat Demo", icon: MessageSquareText },
  { id: "overview", label: "系统概览", icon: ShieldCheck },
  { id: "logs", label: "Logs", icon: TerminalSquare },
  { id: "attack", label: "Attack Lab", icon: FileText },
  { id: "settings", label: "设置", icon: Settings },
] satisfies Array<{ id: AppView; label: string; icon: typeof MessageSquareText }>;

type Props = {
  mode: Mode;
  activeView: AppView;
  onViewChange: (view: AppView) => void;
};

export function Sidebar({ mode, activeView, onViewChange }: Props) {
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
          const active = item.id === activeView;
          return (
            <button
              key={item.label}
              className={`flex h-10 w-full items-center justify-between rounded-lg px-3 text-sm transition ${
                active ? "bg-[#eef5f0] text-zinc-950" : "text-zinc-600 hover:bg-zinc-100"
              }`}
              type="button"
              onClick={() => onViewChange(item.id)}
            >
              <span className="flex items-center gap-3">
                <Icon size={17} strokeWidth={1.5} />
                {item.label}
              </span>
            </button>
          );
        })}
      </nav>

      <div className="mt-auto rounded-lg border border-zinc-200 bg-white px-3 py-3 text-xs text-zinc-500">
        <div className="mb-1 flex items-center gap-2 text-zinc-700">
          <span className={`h-2 w-2 rounded-full ${mode === "tee" || mode === "tnb" ? "bg-[#166534]" : mode === "public-only" ? "bg-[#b45309]" : "bg-zinc-400"}`} />
          {mode === "tee" ? "Protected Active" : mode === "tnb" ? "TNB Active" : mode === "public-only" ? "Public-only Degraded" : "Baseline (No TEE)"}
        </div>
        <div>v2.13 Demo · RKNPU / OP-TEE</div>
      </div>
    </aside>
  );
}
