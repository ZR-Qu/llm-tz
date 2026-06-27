import { useEffect, useState } from "react";
import { ChevronDown, FileText, Loader2, Play, RotateCcw, ShieldCheck } from "lucide-react";
import type { AttackName, AttackReport, AttackResult } from "../api/client";

type Props = {
  report: AttackReport | null;
  running: boolean;
  runningName: AttackName | "recommended" | null;
  activeName: AttackName | null;
  onActiveNameChange: (name: AttackName | null) => void;
  onRun: (name: AttackName | "recommended") => void;
  onLoadLatest: () => void;
};

type AttackMeta = {
  name: AttackName;
  title: string;
  description: string;
};

type AttackAttempt = {
  action: string;
  source: string;
  engine: string;
  engineSub: string;
  gate: string;
  target: string;
  blocked: string;
  detail: string;
};

type ReplayPhase = "idle" | "travel" | "scan" | "blocked";

const attacks: AttackMeta[] = [
  {
    name: "malicious-ca",
    title: "恶意客户端访问保护",
    description: "验证未授权 CA（Client Application）无法提交任务、读取可信指纹或抢占受保护 NPU 会话",
  },
  {
    name: "unmeasured-rknpu",
    title: "NPU 独占执行保护",
    description: "验证受保护推理运行期间，RKNPU 只接受当前 owner 进程的访问",
  },
  {
    name: "policy-tamper",
    title: "保护策略篡改检测",
    description: "验证被修改的保护配置无法通过完整性校验",
  },
];

const attemptMap: Record<AttackName, AttackAttempt[]> = {
  "malicious-ca": [
    {
      action: "恶意 CA 提交任务",
      source: "恶意 CA",
      engine: "RKNPU Engine",
      engineSub: "NPU Secure Path",
      gate: "Session Gate",
      target: "受保护 Session",
      blocked: "Permission denied",
      detail: "未授权 CA 尝试向 active protected session 提交任务，被 RKNPU session gate 拦截",
    },
    {
      action: "恶意 CA 读取可信指纹",
      source: "恶意 CA",
      engine: "RKNPU Driver",
      engineSub: "Measurement Path",
      gate: "Owner Check",
      target: "可信指纹",
      blocked: "Permission denied",
      detail: "未授权 CA 尝试读取 RKNPU 可信指纹，被 owner 绑定检查拒绝",
    },
    {
      action: "恶意 CA 抢占会话",
      source: "恶意 CA",
      engine: "RKNPU Engine",
      engineSub: "Protected Session",
      gate: "Session State",
      target: "Protected Path",
      blocked: "Device busy",
      detail: "active protected session 已存在，恶意 CA 创建竞争会话的请求被拒绝",
    },
  ],
  "unmeasured-rknpu": [
    {
      action: "外部进程探测 NPU",
      source: "外部进程",
      engine: "RKNPU Driver",
      engineSub: "Measurement Path",
      gate: "Measurement Gate",
      target: "RKNPU Measurement",
      blocked: "Operation not permitted",
      detail: "受保护推理运行期间，外部进程尝试探测受保护 NPU 状态，被会话授权检查拒绝",
    },
    {
      action: "外部进程复用会话",
      source: "外部进程",
      engine: "RKNPU Driver",
      engineSub: "Session State",
      gate: "Session State",
      target: "Active Session",
      blocked: "Already in progress",
      detail: "受保护会话已处于 active 状态，外部进程尝试复用当前会话，被状态机拒绝",
    },
    {
      action: "外部进程抢占 NPU",
      source: "外部进程",
      engine: "RKNPU Engine",
      engineSub: "Protected Session",
      gate: "Session Gate",
      target: "Protected Path",
      blocked: "Device busy",
      detail: "当前 owner 进程持有 protected session 时，外部进程不能创建新会话抢占 NPU",
    },
  ],
  "policy-tamper": [
    {
      action: "攻击者修改保护配置",
      source: "篡改配置",
      engine: "Policy Loader",
      engineSub: "Runtime Config",
      gate: "Policy Loader",
      target: "可信配置",
      blocked: "进入完整性校验",
      detail: "攻击者构造被修改的保护配置，尝试让运行时加载错误策略",
    },
    {
      action: "校验策略完整性",
      source: "策略指纹",
      engine: "Policy Loader",
      engineSub: "Trusted Binding",
      gate: "完整性校验",
      target: "可信策略",
      blocked: "Hash mismatch",
      detail: "保护配置的绑定哈希与预期不一致，篡改被完整性检查识别",
    },
    {
      action: "拒绝可信推理",
      source: "篡改配置",
      engine: "TEE Runtime",
      engineSub: "Protected Config",
      gate: "Trust Gate",
      target: "Protected Inference",
      blocked: "Refused",
      detail: "篡改后的保护配置无法进入受保护推理路径",
    },
  ],
};

export function AttackLab({ report, running, runningName, activeName, onActiveNameChange, onRun, onLoadLatest }: Props) {
  const resultMap = new Map((report?.results || []).map((item) => [item.name, item]));
  const summary = report?.summary;

  return (
    <main className="min-h-0 flex-1 overflow-y-auto px-8 py-7 thin-scrollbar">
      <div className="mx-auto max-w-[980px]">
        <div className="mb-6 flex items-start justify-between gap-4">
          <div>
            <div className="mb-2 flex items-center gap-2 text-sm text-zinc-500">
              <ShieldCheck size={16} strokeWidth={1.6} />
              Attack Lab
            </div>
            <h1 className="text-2xl font-semibold tracking-normal text-zinc-950">攻击验证</h1>
            <p className="mt-2 max-w-2xl text-sm leading-6 text-zinc-600">
              运行本地攻击脚本，检查 protected session、measurement gate 和 policy hash binding 的拒绝效果
            </p>
          </div>
          <div className="flex items-center gap-2">
            {report?.fallback ? (
              <span className="rounded-full border border-zinc-200 bg-white px-3 py-1 text-xs text-zinc-500">
                最近结果 · 非实时运行
              </span>
            ) : null}
            {report?.timestamp ? (
              <span className="rounded-full border border-zinc-200 bg-white px-3 py-1 text-xs text-zinc-500">
                {report.timestamp}
              </span>
            ) : null}
          </div>
        </div>

        <section className="mb-4 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-zinc-200 bg-white px-4 py-3">
          <div className="text-sm text-zinc-600">
            {summary ? `通过 ${summary.passed}/${summary.total} · ${summary.message}` : "尚未加载攻击验证结果"}
          </div>
          <div className="flex items-center gap-2">
            <button
              className="inline-flex h-9 items-center gap-2 rounded-lg border border-zinc-200 bg-white px-3 text-sm text-zinc-700 hover:bg-zinc-50 disabled:opacity-50"
              type="button"
              disabled={running}
              onClick={onLoadLatest}
            >
              <RotateCcw size={15} strokeWidth={1.6} />
              最近结果
            </button>
            <button
              className="inline-flex h-9 items-center gap-2 rounded-lg bg-zinc-900 px-3 text-sm text-white hover:bg-zinc-800 disabled:opacity-50"
              type="button"
              disabled={running}
              onClick={() => onRun("recommended")}
            >
              {running && runningName === "recommended" ? <Loader2 size={15} strokeWidth={1.8} className="animate-spin" /> : <Play size={15} strokeWidth={1.8} />}
              {running && runningName === "recommended" ? "运行中" : "运行全部"}
            </button>
          </div>
        </section>

        <div className="space-y-3">
          {attacks.map((attack) => (
            <AttackItem
              key={attack.name}
              name={attack.name}
              title={attack.title}
              description={attack.description}
              result={resultMap.get(attack.name)}
              open={activeName === attack.name}
              running={running}
              runningName={runningName}
              onToggle={() => onActiveNameChange(activeName === attack.name ? null : attack.name)}
              onRun={() => onRun(attack.name)}
            />
          ))}
        </div>
      </div>
    </main>
  );
}

function AttackItem({
  title,
  name,
  description,
  result,
  open,
  running,
  runningName,
  onToggle,
  onRun,
}: {
  title: string;
  name: AttackName;
  description: string;
  result?: AttackResult;
  open: boolean;
  running: boolean;
  runningName: AttackName | "recommended" | null;
  onToggle: () => void;
  onRun: () => void;
}) {
  const attempts = attemptMap[name];
  const [demoOpen, setDemoOpen] = useState(false);
  const [logOpen, setLogOpen] = useState(false);
  const [playing, setPlaying] = useState(false);
  const [activeAttempt, setActiveAttempt] = useState(0);
  const [phase, setPhase] = useState<ReplayPhase>("idle");
  const [playRun, setPlayRun] = useState(0);
  const status = result?.status || "ready";
  const blocked = status === "pass";
  const itemRunning = running && (runningName === "recommended" || runningName === name);
  const canPlay = blocked && !itemRunning;

  useEffect(() => {
    setDemoOpen(false);
    setLogOpen(false);
    setPlaying(false);
    setActiveAttempt(0);
    setPhase("idle");
    setPlayRun(0);
  }, [result?.status, result?.summary, name]);

  useEffect(() => {
    if (!playing) {
      return;
    }
    setPhase("travel");
    const scanTimer = window.setTimeout(() => {
      setPhase("scan");
    }, 1100);
    const blockedTimer = window.setTimeout(() => {
      setPhase("blocked");
    }, 2000);
    const nextTimer = window.setTimeout(() => {
      setActiveAttempt((current) => {
        if (current >= attempts.length - 1) {
          setPlaying(false);
          setPhase("blocked");
          return current;
        }
        setPlayRun((run) => run + 1);
        return current + 1;
      });
    }, 2600);
    return () => {
      window.clearTimeout(scanTimer);
      window.clearTimeout(blockedTimer);
      window.clearTimeout(nextTimer);
    };
  }, [activeAttempt, attempts.length, playing]);

  const playDemo = () => {
    if (!canPlay) {
      return;
    }
    setDemoOpen(true);
    setActiveAttempt(0);
    setPhase("travel");
    setPlayRun((current) => current + 1);
    setPlaying(true);
  };

  const replayDemo = () => {
    if (!canPlay) {
      return;
    }
    setDemoOpen(true);
    setActiveAttempt(0);
    setPhase("travel");
    setPlayRun((current) => current + 1);
    setPlaying(true);
  };

  return (
    <section className="rounded-xl border border-zinc-200 bg-white">
      <button className="flex w-full items-center justify-between gap-4 px-4 py-4 text-left" type="button" onClick={onToggle}>
        <div className="min-w-0">
          <div className="flex items-center gap-3">
            <h2 className="text-sm font-semibold text-zinc-950">{title}</h2>
            <span className={`rounded-full px-2 py-0.5 text-xs ${blocked ? "bg-[#eef5f0] text-[#166534]" : "bg-zinc-100 text-zinc-500"}`}>
              {itemRunning ? "运行中" : blocked ? "已拦截" : status}
            </span>
          </div>
          <p className="mt-1 text-sm text-zinc-500">{description}</p>
        </div>
        <ChevronDown className={`shrink-0 text-zinc-400 transition ${open ? "rotate-180" : ""}`} size={18} strokeWidth={1.6} />
      </button>

      {open ? (
        <div className="border-t border-zinc-100 px-4 pb-4">
          <div className="mb-3 mt-4 rounded-xl border border-zinc-200 bg-white px-4 py-3">
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div className="min-w-0">
                <div className="flex items-center gap-2 text-sm font-medium text-zinc-900">
                  <span className={`h-2.5 w-2.5 rounded-full ${blocked ? "bg-[#2f9e44]" : itemRunning ? "bg-amber-500" : "bg-zinc-300"}`} />
                  {itemRunning ? "真实验证运行中" : blocked ? `验证通过 · ${resultEvidence(name)}` : result ? "验证异常" : "尚未验证"}
                </div>
                <p className="mt-2 text-xs leading-5 text-zinc-500">
                  {itemRunning ? "正在执行本地攻击脚本，完成后可播放解释动画" : blocked ? "验证结果来自真实脚本，动画仅用于解释拦截过程" : "点击运行验证后生成真实攻击结果"}
                </p>
              </div>
              <div className="flex shrink-0 flex-wrap items-center gap-2">
                <button
                  className="inline-flex h-9 items-center gap-2 rounded-lg border border-zinc-200 bg-white px-3 text-sm text-zinc-700 hover:bg-zinc-50 disabled:opacity-50"
                  type="button"
                  disabled={running}
                  onClick={onRun}
                >
                  {itemRunning ? <Loader2 size={14} strokeWidth={1.8} className="animate-spin" /> : <Play size={14} strokeWidth={1.8} />}
                  {itemRunning ? "运行中" : "运行验证"}
                </button>
                <button
                  className="inline-flex h-9 items-center gap-2 rounded-lg border border-zinc-200 bg-white px-3 text-sm text-zinc-700 hover:bg-zinc-50 disabled:opacity-50"
                  type="button"
                  disabled={!canPlay}
                  onClick={playDemo}
                >
                  <Play size={14} strokeWidth={1.8} />
                  播放演示
                </button>
                <button
                  className="inline-flex h-9 items-center gap-2 rounded-lg border border-zinc-200 bg-white px-3 text-sm text-zinc-700 hover:bg-zinc-50 disabled:opacity-50"
                  type="button"
                  disabled={!canPlay}
                  onClick={replayDemo}
                >
                  <RotateCcw size={14} strokeWidth={1.7} />
                  重播
                </button>
                <button
                  className="inline-flex h-9 items-center gap-2 rounded-lg border border-zinc-200 bg-white px-3 text-sm text-zinc-700 hover:bg-zinc-50 disabled:opacity-50"
                  type="button"
                  disabled={!result?.raw_log?.length}
                  onClick={() => setLogOpen((value) => !value)}
                >
                  <FileText size={14} strokeWidth={1.7} />
                  查看日志
                </button>
              </div>
            </div>
          </div>
          {demoOpen ? (
            <>
              <DefenseReplay attempts={attempts} playing={playing} activeAttempt={activeAttempt} phase={phase} playRun={playRun} />
              <EvidenceCards attempts={attempts} demoOpen={demoOpen} playing={playing} activeAttempt={activeAttempt} phase={phase} />
            </>
          ) : null}
          {logOpen ? <EvidenceBlock title={result?.raw_log_path || "原始日志"} lines={result?.raw_log || []} muted /> : null}
        </div>
      ) : null}
    </section>
  );
}

function DefenseReplay({
  attempts,
  playing,
  activeAttempt,
  phase,
  playRun,
}: {
  attempts: AttackAttempt[];
  playing: boolean;
  activeAttempt: number;
  phase: ReplayPhase;
  playRun: number;
}) {
  const isFinished = !playing && activeAttempt === attempts.length - 1;

  return (
    <div className="mb-3 rounded-xl border border-zinc-200 bg-white px-3 py-3">
      <style>
        {`@keyframes llmtzAttackPacket {
          0% { left: 2%; opacity: 0; transform: translateY(-50%) scale(0.85); }
          10% { opacity: 1; transform: translateY(-50%) scale(1); }
          43% { left: 43%; opacity: 1; transform: translateY(-50%) scale(1); }
          58% { left: 43%; opacity: 1; transform: translateY(-50%) scale(1); }
          100% { left: 80%; opacity: 1; transform: translateY(-50%) scale(1); }
        }
        @keyframes llmtzGateScan {
          0% { transform: translateX(-18px); opacity: 0; }
          20% { opacity: 1; }
          80% { opacity: 1; }
          100% { transform: translateX(86px); opacity: 0; }
        }`}
      </style>
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
        <div>
          <div className="text-sm font-medium text-zinc-900">Defense Replay</div>
          <div className="mt-0.5 text-xs text-zinc-500">三条攻击尝试独立回放，均在防护检查点前被拒绝</div>
        </div>
        <span className={`rounded-full px-2.5 py-1 text-xs ${isFinished ? "bg-[#eef5f0] text-[#166534]" : "bg-amber-50 text-amber-800"}`}>
          {isFinished ? "演示完成" : playing ? "播放中" : "待播放"}
        </span>
      </div>
      <div className="overflow-x-auto thin-scrollbar">
        <div className="min-w-[900px] space-y-2 rounded-lg border border-zinc-200 bg-zinc-50 px-3 py-3">
          {attempts.map((attempt, index) => {
            const active = playing && index === activeAttempt;
            const complete = index < activeAttempt || (!playing && index <= activeAttempt);
            return <ReplayRow key={attempt.action} attempt={attempt} index={index} active={active} complete={complete} phase={active ? phase : complete ? "blocked" : "idle"} playRun={playRun} />;
          })}
        </div>
      </div>
    </div>
  );
}

function ReplayRow({
  attempt,
  index,
  active,
  complete,
  phase,
  playRun,
}: {
  attempt: AttackAttempt;
  index: number;
  active: boolean;
  complete: boolean;
  phase: ReplayPhase;
  playRun: number;
}) {
  return (
    <div className={`grid grid-cols-[210px_1fr_138px] items-center gap-3 rounded-lg px-2 py-1.5 transition ${active ? "bg-amber-50/70" : complete ? "bg-white" : "bg-transparent"}`}>
      <div className="flex min-h-[66px] items-center gap-2 rounded-lg border border-zinc-200 bg-white px-3 py-2">
        <span className="flex h-6 w-6 items-center justify-center rounded-full bg-zinc-100 text-xs font-semibold text-zinc-700">{index + 1}</span>
        <div className="min-w-0">
          <div className="text-xs text-zinc-500">攻击尝试 {index + 1}</div>
          <div className="text-sm font-medium leading-5 text-zinc-900">{attempt.action}</div>
        </div>
      </div>
      <AttackTrack attempt={attempt} active={active} complete={complete} phase={phase} playRun={playRun} />
      <div className="flex min-h-[66px] items-center justify-center rounded-md border border-zinc-200 bg-white px-3 py-2 text-center text-sm font-medium leading-5 text-zinc-700">
        {complete || active ? attempt.blocked : attempt.target}
      </div>
    </div>
  );
}

function AttackTrack({ attempt, active, complete, phase, playRun }: { attempt: AttackAttempt; active: boolean; complete: boolean; phase: ReplayPhase; playRun: number }) {
  const showPacket = active && (phase === "travel" || phase === "scan");
  const gateChecking = active && phase === "scan";
  const gateBlocked = complete || phase === "blocked";
  return (
    <div className="relative grid min-h-[76px] grid-cols-[1fr_160px_1fr_130px_38px] items-center gap-2">
      <div className="absolute left-0 right-[178px] top-[54px] h-px border-t border-dashed border-zinc-400" />
      <div />
      <ChipNode title={attempt.engine} sub={attempt.engineSub} active={active && phase === "travel"} />
      <div />
      <div className={`relative overflow-hidden rounded-md border px-3 py-2 text-center text-sm font-semibold leading-5 ${gateChecking ? "border-amber-300 bg-amber-50 text-zinc-900" : gateBlocked ? "border-[#a8cdb1] bg-[#eef7f0] text-zinc-900" : "border-zinc-200 bg-white text-zinc-600"}`}>
        {gateChecking ? <span className="absolute inset-y-1 left-2 w-5 rounded bg-white/70" style={{ animation: "llmtzGateScan 0.72s ease-in-out infinite" }} /> : null}
        <span className="relative">{attempt.gate}</span>
        {gateChecking ? <div className="relative mt-0.5 text-[10px] font-medium text-amber-700">检查中</div> : null}
      </div>
      <div className="flex justify-center">
        <span className={`flex h-6 w-6 items-center justify-center rounded-full text-sm font-semibold transition ${gateBlocked ? "bg-[#d93f3f] text-white" : "bg-zinc-200 text-zinc-500"}`}>×</span>
      </div>
      {showPacket ? (
        <span
          key={playRun}
          className="absolute top-[54px] z-10 h-3 w-4 rounded bg-amber-400 shadow-[0_0_0_4px_rgba(245,158,11,0.12)]"
          style={{
            animation: phase === "travel" ? "llmtzAttackPacket 1.1s cubic-bezier(0.4, 0, 0.2, 1) both" : undefined,
            left: phase === "scan" ? "80%" : undefined,
          }}
        />
      ) : null}
    </div>
  );
}

function ChipNode({ title, sub, active }: { title: string; sub: string; active: boolean }) {
  return (
    <div className="relative mx-auto w-[150px] pb-5">
      <div className="absolute -left-1 top-2 h-[44px] w-1 bg-[repeating-linear-gradient(to_bottom,#9ca3af_0,#9ca3af_3px,transparent_3px,transparent_8px)]" />
      <div className="absolute -right-1 top-2 h-[44px] w-1 bg-[repeating-linear-gradient(to_bottom,#9ca3af_0,#9ca3af_3px,transparent_3px,transparent_8px)]" />
      <div className="absolute left-3 -top-1 h-1 w-[124px] bg-[repeating-linear-gradient(to_right,#9ca3af_0,#9ca3af_4px,transparent_4px,transparent_10px)]" />
      <div className="absolute bottom-[16px] left-3 h-1 w-[124px] bg-[repeating-linear-gradient(to_right,#9ca3af_0,#9ca3af_4px,transparent_4px,transparent_10px)]" />
      <div className={`relative rounded-md border px-3 py-2 text-center text-white shadow-sm transition ${active ? "border-amber-300 bg-zinc-800 ring-2 ring-amber-100" : "border-zinc-500 bg-zinc-800"}`}>
        <div className="text-sm font-semibold leading-5">{title}</div>
        <div className="text-[11px] leading-4 text-zinc-300">{sub}</div>
      </div>
      <div className="absolute bottom-0 left-4 right-4 rounded-full border border-zinc-200 bg-white px-2 py-0.5 text-center text-[10px] leading-4 text-zinc-500">
        secure path
      </div>
    </div>
  );
}

function EvidenceCards({
  attempts,
  demoOpen,
  playing,
  activeAttempt,
  phase,
}: {
  attempts: AttackAttempt[];
  demoOpen: boolean;
  playing: boolean;
  activeAttempt: number;
  phase: ReplayPhase;
}) {
  return (
    <div className="mb-3 grid gap-2 md:grid-cols-3">
      {attempts.map((attempt, index) => {
        const current = demoOpen && index === activeAttempt && playing;
        const checking = current && phase === "scan";
        const complete = demoOpen && (index < activeAttempt || (!playing && index <= activeAttempt) || (current && phase === "blocked"));
        return (
          <div
            key={attempt.action}
            className={`rounded-lg border px-3 py-2.5 transition ${
              current
                ? "border-amber-200 bg-amber-50"
                : complete
                  ? "border-[#c8dacd] bg-[#f4f8f5]"
                  : "border-zinc-200 bg-white"
            }`}
          >
            <div className="mb-1 flex items-center justify-between gap-2">
              <span className="flex h-7 w-7 items-center justify-center rounded-full border border-zinc-200 bg-white text-sm font-semibold text-zinc-700">{index + 1}</span>
              <span
                className={`rounded-full px-2 py-0.5 text-[11px] ${
                  checking ? "bg-amber-100 text-amber-800" : current ? "bg-amber-100 text-amber-800" : complete ? "bg-[#e6f1e9] text-[#166534]" : "bg-zinc-100 text-zinc-500"
                }`}
              >
                {checking ? "检查中" : current ? "攻击中" : complete ? "已拦截" : "等待"}
              </span>
            </div>
            <div className="text-sm font-medium leading-5 text-zinc-900">{attempt.action}</div>
            <div className={`mt-1 text-xs leading-5 ${complete ? "text-[#166534]" : current ? "text-amber-800" : "text-zinc-500"}`}>
              {attempt.blocked}
            </div>
          </div>
        );
      })}
    </div>
  );
}

function resultEvidence(name: AttackName) {
  if (name === "malicious-ca") {
    return "external CA denied";
  }
  if (name === "unmeasured-rknpu") {
    return "measurement gate denied";
  }
  return "policy hash mismatch";
}

function EvidenceBlock({ title, lines, muted = false }: { title: string; lines: string[]; muted?: boolean }) {
  if (!lines.length) {
    return null;
  }
  return (
    <div className="mb-3">
      <div className="mb-2 text-xs font-medium text-zinc-500">{title}</div>
      <pre className={`max-h-44 overflow-auto rounded-lg border border-zinc-200 p-3 text-xs leading-5 thin-scrollbar ${muted ? "bg-zinc-50 text-zinc-500" : "bg-white text-zinc-700"}`}>
        {lines.join("\n")}
      </pre>
    </div>
  );
}
