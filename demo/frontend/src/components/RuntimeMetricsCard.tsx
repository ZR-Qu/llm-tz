import type { Metrics } from "../api/client";
import { MetricPill } from "./MetricPill";

type Props = {
  metrics?: Metrics | null;
};

export function RuntimeMetricsCard({ metrics }: Props) {
  const generated = metrics?.generated_n;
  const showThroughput = generated != null && generated > 1 && metrics?.throughput_tps != null;

  return (
    <div className="grid grid-cols-2 gap-2">
      <MetricPill label="Generated Tokens" value={generated != null ? String(generated) : "-"} />
      <MetricPill label="Total Latency" value={metrics?.total_ms != null ? `${metrics.total_ms.toFixed(1)} ms` : "-"} />
      {showThroughput ? (
        <div className="col-span-2">
          <MetricPill label="Decode Throughput" value={`${metrics!.throughput_tps!.toFixed(2)} tok/s`} />
        </div>
      ) : null}
    </div>
  );
}
