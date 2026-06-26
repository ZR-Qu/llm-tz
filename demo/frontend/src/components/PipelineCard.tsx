import { Cpu, Database, LockKeyhole, ShieldCheck } from "lucide-react";

const steps = [
  { label: "Prompt", detail: "用户输入", icon: Database },
  { label: "REE / RKNPU", detail: "公开张量计算", icon: Cpu },
  { label: "OP-TEE TA", detail: "secret restore", icon: LockKeyhole },
  { label: "Protected", detail: "可信输出", icon: ShieldCheck },
];

export function PipelineCard() {
  return (
    <div className="flex items-center gap-2 overflow-hidden rounded-xl border border-zinc-200 bg-white p-3">
      {steps.map((step, index) => {
        const Icon = step.icon;
        return (
          <div key={step.label} className="flex min-w-0 flex-1 items-center gap-2">
            <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-zinc-50 text-zinc-600">
              <Icon size={16} strokeWidth={1.5} />
            </div>
            <div className="min-w-0">
              <div className="truncate text-xs font-medium text-zinc-900">{step.label}</div>
              <div className="truncate text-[11px] text-zinc-500">{step.detail}</div>
            </div>
            {index < steps.length - 1 ? <div className="h-px w-5 shrink-0 bg-zinc-200" /> : null}
          </div>
        );
      })}
    </div>
  );
}
