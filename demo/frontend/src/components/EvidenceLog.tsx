type Props = {
  evidence: string[];
  logs?: string[];
};

export function EvidenceLog({ evidence, logs = [] }: Props) {
  const rows = evidence.length ? evidence : logs.slice(-6);
  return (
    <div className="max-h-52 overflow-y-auto rounded-lg border border-zinc-200 bg-[#fbfbfb] p-3 thin-scrollbar">
      {rows.length ? (
        rows.map((line, index) => (
          <pre key={`${line}-${index}`} className="mb-2 whitespace-pre-wrap break-words text-xs leading-5 text-zinc-600 last:mb-0">
            {line}
          </pre>
        ))
      ) : (
        <div className="text-sm text-zinc-500">运行 Protected 后会显示 RKNPU measurement 和 TA restore 证据。</div>
      )}
    </div>
  );
}
