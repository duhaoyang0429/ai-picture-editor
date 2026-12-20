import { useMemo } from 'react'

import type { PlanStep, Turn } from '@/api/agent'
import Button from '@/components/ui/Button'
import ProgressBar from '@/components/ui/ProgressBar'
import { FirstConfirmCard, ReconfirmCard } from '@/components/editor/GoalConfirmCard'
import GoalDeliverables from '@/components/editor/GoalDeliverables'
import { usePlanActions } from '@/hooks/useAgent'
import { useRun } from '@/hooks/useRun'
import { GOAL_STEP_STATUS, describeObservation } from '@/lib/goal'

export default function GoalTurn({ turn, sessionId }: { turn: Turn; sessionId: string }) {
  const actions = usePlanActions(sessionId)
  const phase = turn.goal_phase
  const steps = turn.steps ?? []
  const observations = turn.observations ?? []
  const showConfirm = phase === 'awaiting_confirm' && turn.status === 'queued'
  const showReconfirm = phase === 'awaiting_reconfirm' && turn.status === 'queued'
  const live =
    phase === 'running' ||
    phase === 'observing' ||
    phase === 'verifying' ||
    (phase === 'canceled' && turn.status === 'running')
  const finished =
    phase === 'completed' ||
    phase === 'needs_human_review' ||
    phase === 'canceled' ||
    phase === 'failed'
  const canceling = actions.cancelingTurnId === turn.id
  const retrying = actions.retryingTurnId === turn.id
  const canRetry = turn.status === 'failed' && turn.can_retry === true

  return (
    <div className="space-y-2.5">
      <p className="bg-brand-soft text-brand-strong ml-6 rounded-[12px] px-3 py-2 text-xs leading-relaxed">
        {turn.goal}
      </p>

      {showConfirm && <FirstConfirmCard turn={turn} actions={actions} />}
      {showReconfirm && <ReconfirmCard turn={turn} actions={actions} />}
      {live && <GoalProgress turn={turn} />}
      {finished && !showConfirm && !showReconfirm && <FinalOutcome turn={turn} />}
      {!showConfirm && <GoalDeliverables turn={turn} sessionId={sessionId} />}

      {!showConfirm && steps.length > 0 && <GoalSteps steps={steps} />}
      {!showConfirm && observations.length > 0 && (
        <ObservationTimeline turn={turn} observations={observations} />
      )}

      {live && phase !== 'canceled' && (
        <div className="mr-6">
          <Button
            variant="outline"
            size="sm"
            disabled={canceling}
            onClick={() => actions.cancel(turn.id)}
          >
            {canceling ? '取消中…' : '取消任务'}
          </Button>
        </div>
      )}

      {canRetry && (
        <div className="mr-6">
          <Button
            variant="outline"
            size="sm"
            disabled={retrying}
            onClick={() => actions.retry(turn.id)}
          >
            {retrying ? '重试中…' : '重试失败步骤'}
          </Button>
        </div>
      )}

      <TechnicalDetails turn={turn} />
    </div>
  )
}

function GoalProgress({ turn }: { turn: Turn }) {
  const phase = turn.goal_phase
  const activeStep = [...(turn.steps ?? [])]
    .reverse()
    .find((step) => step.status === 'running' || step.status === 'queued')
  const liveRunId =
    phase === 'running' && activeStep?.run_id ? activeStep.run_id : null
  const run = useRun(liveRunId)

  if (phase === 'observing') {
    return (
      <StatusCard
        title="正在检查刚完成的效果…"
        detail="看看这一步是否符合预期，必要时会调整后续做法。"
        live
      />
    )
  }
  if (phase === 'verifying') {
    return (
      <StatusCard
        title="正在做最终验收…"
        detail="对照你的目标检查成品，确认是否符合要求。"
        live
      />
    )
  }
  if (phase === 'canceled') {
    return (
      <StatusCard
        title="已取消本次任务"
        detail="正在等待当前步骤收尾，不会再继续后续步骤。"
      />
    )
  }
  if (phase === 'running') {
    const detail =
      (turn.plan_version ?? 1) > 1
        ? '方案已根据中途检查调整过，正在按新方案继续。'
        : ''
    return (
      <StatusCard
        title={activeStep ? `正在执行：${activeStep.label}` : '正在准备下一步…'}
        detail={detail}
        live
        progress={liveRunId ? run.progress : undefined}
        stage={liveRunId ? run.stage : undefined}
      />
    )
  }
  return null
}

function StatusCard({
  title,
  detail,
  live,
  progress,
  stage,
}: {
  title: string
  detail?: string
  live?: boolean
  progress?: number
  stage?: string
}) {
  return (
    <div className="border-line bg-soft/70 mr-6 rounded-[12px] border px-3 py-2">
      <div className="flex items-center gap-2">
        <span
          className={`size-1.5 shrink-0 rounded-full ${
            live ? 'bg-brand animate-pulse' : 'bg-faint'
          }`}
        />
        <span className="text-ink min-w-0 flex-1 text-xs font-medium">{title}</span>
        {progress !== undefined && (
          <span className="text-faint shrink-0 text-[10px] tabular-nums">
            {Math.round(progress)}%
          </span>
        )}
      </div>
      {detail && <p className="text-muted mt-1 text-[11px] leading-relaxed">{detail}</p>}
      {progress !== undefined && (
        <>
          <ProgressBar value={progress} tone="brand" className="mt-2 h-0.5 rounded-full" />
          {stage && <p className="text-faint mt-1 text-[10px]">{stage}</p>}
        </>
      )}
    </div>
  )
}

function GoalSteps({ steps }: { steps: PlanStep[] }) {
  return (
    <div className="mr-6">
      <p className="text-faint mb-1 text-[10px]">执行步骤</p>
      <ul className="space-y-1">
        {steps.map((step, index) => (
          <li key={step.id} className="flex items-center gap-2 text-[11px]">
            <span className={`size-1.5 shrink-0 rounded-full ${stepDot(step.status)}`} />
            <span
              className={`min-w-0 flex-1 truncate ${
                step.status === 'succeeded' ? 'text-muted' : 'text-ink'
              }`}
              title={step.label}
            >
              {index + 1}. {step.label}
            </span>
            <span className="text-faint shrink-0 text-[10px]">
              {GOAL_STEP_STATUS[step.status] ?? step.status}
            </span>
          </li>
        ))}
      </ul>
    </div>
  )
}

function stepDot(status: PlanStep['status']) {
  if (status === 'succeeded') return 'bg-success'
  if (status === 'failed') return 'bg-danger'
  if (status === 'running') return 'bg-brand animate-pulse'
  if (status === 'canceled') return 'bg-faint'
  return 'bg-line-strong'
}

function ObservationTimeline({
  turn,
  observations,
}: {
  turn: Turn
  observations: NonNullable<Turn['observations']>
}) {
  return (
    <div className="mr-6">
      <p className="text-faint mb-1.5 text-[10px]">过程观察</p>
      <ul className="space-y-1.5">
        {observations.map((obs, index) => {
          const view = describeObservation(obs, turn.steps ?? [])
          return (
            <li
              key={`${obs.at ?? 'obs'}-${index}`}
              className="border-line bg-soft/60 flex gap-2 rounded-[10px] border px-2.5 py-2"
            >
              <span
                className={`mt-1 size-1.5 shrink-0 rounded-full ${
                  view.tone === 'danger'
                    ? 'bg-danger'
                    : view.tone === 'warn'
                      ? 'bg-brand'
                      : 'bg-success'
                }`}
              />
              <div className="min-w-0">
                <p className="text-ink text-[11px] font-medium">
                  {view.title}
                  {view.stepLabel ? ` · ${view.stepLabel}` : ''}
                </p>
                {view.detail && (
                  <p className="text-muted mt-0.5 text-[11px] leading-relaxed whitespace-pre-wrap">
                    {view.detail}
                  </p>
                )}
              </div>
            </li>
          )
        })}
      </ul>
    </div>
  )
}

function FinalOutcome({ turn }: { turn: Turn }) {
  const phase = turn.goal_phase
  const verification = turn.verification
  const summary = (verification?.summary || turn.reply || '').trim()

  if (phase === 'completed' && turn.goal_achieved === true) {
    return (
      <section className="border-success/30 bg-success/5 mr-6 rounded-[12px] border px-3 py-2.5">
        <div className="flex items-center justify-between gap-2">
          <span className="text-success text-xs font-medium">验收通过</span>
          <span className="text-faint text-[10px]">已完成</span>
        </div>
        {summary && (
          <p className="text-ink mt-1 text-xs leading-relaxed whitespace-pre-wrap">{summary}</p>
        )}
      </section>
    )
  }

  if (phase === 'needs_human_review') {
    return (
      <section className="border-line bg-soft mr-6 rounded-[12px] border px-3 py-2.5">
        <div className="flex items-center justify-between gap-2">
          <span className="text-ink text-xs font-medium">待人工复核</span>
          <span className="text-faint text-[10px]">未确认通过</span>
        </div>
        {summary && (
          <p className="text-muted mt-1 text-xs leading-relaxed whitespace-pre-wrap">{summary}</p>
        )}
      </section>
    )
  }

  if (phase === 'canceled') {
    return (
      <section className="border-line bg-soft mr-6 rounded-[12px] border px-3 py-2.5">
        <div className="flex items-center justify-between gap-2">
          <span className="text-muted text-xs font-medium">已取消</span>
        </div>
        {turn.reply && (
          <p className="text-muted mt-1 text-xs leading-relaxed whitespace-pre-wrap">
            {turn.reply}
          </p>
        )}
      </section>
    )
  }

  if (phase === 'failed') {
    return (
      <section className="border-danger/30 bg-paper mr-6 rounded-[12px] border px-3 py-2.5">
        <div className="flex items-center justify-between gap-2">
          <span className="text-danger text-xs font-medium">未完成</span>
        </div>
        <p className="text-danger mt-1 text-xs leading-relaxed whitespace-pre-wrap">
          {turn.error || turn.reply}
        </p>
      </section>
    )
  }

  if (phase === 'completed') {
    return (
      <section className="border-line bg-soft mr-6 rounded-[12px] border px-3 py-2.5">
        <div className="flex items-center justify-between gap-2">
          <span className="text-ink text-xs font-medium">处理结束</span>
          <span className="text-faint text-[10px]">待确认验收结果</span>
        </div>
        {summary && (
          <p className="text-muted mt-1 text-xs leading-relaxed whitespace-pre-wrap">{summary}</p>
        )}
      </section>
    )
  }

  return null
}

function TechnicalDetails({ turn }: { turn: Turn }) {
  const data = useMemo(
    () => ({
      plan_version: turn.plan_version,
      scope: turn.scope,
      budget: turn.budget,
      steps: turn.steps,
      acceptance: turn.acceptance,
      deliverables: turn.deliverables,
      pending_reconfirm: turn.pending_reconfirm,
      observations: turn.observations,
      verification: turn.verification,
    }),
    [turn],
  )

  return (
    <details className="mr-6 text-[11px]">
      <summary className="text-faint hover:text-muted cursor-pointer list-none py-0.5 select-none">
        查看技术细节（参数、预算与逐项证据）
      </summary>
      <pre className="scrollbar-slim bg-soft border-line text-muted mt-1 max-h-72 overflow-auto rounded-[10px] border p-2 font-mono text-[10px] leading-relaxed break-all whitespace-pre-wrap">
        {JSON.stringify(data, null, 2)}
      </pre>
    </details>
  )
}
