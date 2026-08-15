import { Bell, Circle, Moon, UserRound } from "lucide-react";
import type { Mode } from "../api/client";
import { ModeSelector } from "./ModeSelector";

type Props = {
  mode: Mode;
  onModeChange: (mode: Mode) => void;
};

export function TopBar({ mode, onModeChange }: Props) {
  return (
    <header className="flex h-[72px] shrink-0 items-center justify-between border-b border-zinc-200 bg-[#f7f7f8] px-7">
      <div>
        <h1 className="text-[17px] font-semibold text-zinc-950">LLM-TZ 可信端侧推理演示</h1>
        <p className="mt-0.5 text-sm text-zinc-500">安全、私有、可验证</p>
      </div>
      <div className="flex items-center gap-3">
        <ModeSelector mode={mode} onChange={onModeChange} />
        <div className="flex h-8 items-center gap-2 rounded-lg border border-zinc-200 bg-white px-3 text-xs text-zinc-600">
          <Circle size={8} fill={mode === "tee" || mode === "tnb" ? "#166534" : mode === "public-only" ? "#b45309" : "#6b7280"} strokeWidth={0} />
          {mode === "tee" ? "Protected Active" : mode === "tnb" ? "TNB Active" : mode === "public-only" ? "Public-only Degraded" : "Baseline (No TEE)"}
        </div>
        <button className="flex h-8 w-8 items-center justify-center rounded-lg text-zinc-500 hover:bg-zinc-100" type="button">
          <Moon size={17} strokeWidth={1.5} />
        </button>
        <button className="flex h-8 w-8 items-center justify-center rounded-lg text-zinc-500 hover:bg-zinc-100" type="button">
          <Bell size={17} strokeWidth={1.5} />
        </button>
        <div className="flex h-8 w-8 items-center justify-center rounded-full bg-zinc-100 text-zinc-600">
          <UserRound size={16} strokeWidth={1.5} />
        </div>
      </div>
    </header>
  );
}
