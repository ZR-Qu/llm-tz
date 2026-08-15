import { Check } from "lucide-react";
import type { Mode } from "../api/client";

type Props = {
  mode: Mode;
  onChange: (mode: Mode) => void;
};

const modes: Array<{ key: Mode; label: string }> = [
  { key: "baseline", label: "Baseline" },
  { key: "public-only", label: "Public-only" },
  { key: "tee", label: "Protected" },
  { key: "tnb", label: "TNB" },
];

export function ModeSelector({ mode, onChange }: Props) {
  return (
    <div className="flex rounded-lg border border-zinc-200 bg-white p-1 shadow-[0_1px_2px_rgba(15,23,42,0.04)]">
      {modes.map((item) => {
        const active = mode === item.key;
        return (
          <button
            key={item.key}
            type="button"
            onClick={() => onChange(item.key)}
            className={`flex h-8 items-center gap-1.5 rounded-md px-3 text-sm transition ${
              active
                ? "border border-[#b7d8c0] bg-[#eef5f0] text-[#166534]"
                : "border border-transparent text-zinc-600 hover:bg-zinc-50"
            }`}
          >
            {item.label}
            {item.key === "tee" && active ? <Check size={14} strokeWidth={1.8} /> : null}
          </button>
        );
      })}
    </div>
  );
}
