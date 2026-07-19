import { FileText, ScrollText, ShieldCheck, TerminalSquare } from "lucide-react";

type Props = {
  evidence: string[];
  logs: string[];
};

export function LogsView({ evidence, logs }: Props) {
  const runtimeRows = logs.length ? logs : ["暂无运行日志，执行一次 Protected 推理后会在这里显示最近日志"];
  const evidenceRows = evidence.length ? evidence : ["暂无可信证据，执行 Protected 推理后会显示 RKNPU measurement 和 TA restore 相关信息"];

  return (
    <main className="min-w-0 flex-1 overflow-y-auto bg-[#f7f7f8] px-7 py-5 thin-scrollbar">
      <div className="mx-auto max-w-[940px] space-y-4">
        <section className="rounded-xl border border-zinc-200 bg-white p-5 shadow-[0_1px_2px_rgba(15,23,42,0.04)]">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg border border-zinc-200 bg-zinc-50 text-zinc-700">
              <TerminalSquare size={18} strokeWidth={1.5} />
            </div>
            <div>
              <h2 className="text-base font-semibold text-zinc-950">Logs</h2>
              <p className="mt-0.5 text-sm text-zinc-500">查看最近一次推理产生的可信证据和运行日志</p>
            </div>
          </div>
        </section>

        <section className="grid grid-cols-[360px_1fr] gap-4">
          <div className="rounded-xl border border-zinc-200 bg-white p-4">
            <div className="mb-3 flex items-center gap-2">
              <ShieldCheck size={17} strokeWidth={1.6} className="text-[#166534]" />
              <h3 className="text-sm font-semibold text-zinc-900">Evidence</h3>
            </div>
            <LogBox rows={evidenceRows} tone="evidence" />
          </div>

          <div className="rounded-xl border border-zinc-200 bg-white p-4">
            <div className="mb-3 flex items-center gap-2">
              <ScrollText size={17} strokeWidth={1.6} className="text-zinc-700" />
              <h3 className="text-sm font-semibold text-zinc-900">Runtime Log</h3>
            </div>
            <LogBox rows={runtimeRows} tone="runtime" />
          </div>
        </section>

        <section className="rounded-xl border border-zinc-200 bg-white p-4">
          <div className="mb-3 flex items-center gap-2">
            <FileText size={17} strokeWidth={1.6} className="text-zinc-700" />
            <h3 className="text-sm font-semibold text-zinc-900">日志说明</h3>
          </div>
          <div className="grid grid-cols-3 gap-3 text-sm text-zinc-600">
            <InfoTile title="RKNPU measurement" text="驱动侧度量结果，用于确认当前 RKNPU 路径与部署策略一致" />
            <InfoTile title="TA restore" text="安全世界完成关键恢复信息校验与可信校正" />
            <InfoTile title="Runtime metrics" text="推理脚本解析出的 token、延迟和吞吐量统计" />
          </div>
        </section>
      </div>
    </main>
  );
}

function LogBox({ rows, tone }: { rows: string[]; tone: "evidence" | "runtime" }) {
  return (
    <div className="h-[420px] overflow-y-auto rounded-lg border border-zinc-200 bg-[#18181b] p-3 thin-scrollbar">
      {rows.map((line, index) => (
        <pre
          key={`${line}-${index}`}
          className={`mb-2 whitespace-pre-wrap break-words text-xs leading-5 last:mb-0 ${
            tone === "evidence" ? "text-emerald-200" : "text-zinc-200"
          }`}
        >
          {line}
        </pre>
      ))}
    </div>
  );
}

function InfoTile({ title, text }: { title: string; text: string }) {
  return (
    <div className="rounded-lg bg-zinc-50 p-3">
      <div className="text-xs font-medium text-zinc-900">{title}</div>
      <div className="mt-1 text-xs leading-5 text-zinc-500">{text}</div>
    </div>
  );
}
