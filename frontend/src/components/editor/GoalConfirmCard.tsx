import { useState } from 'react'

import type { Turn } from '@/api/agent'
import Button from '@/components/ui/Button'
import type { PlanActions } from '@/hooks/useAgent'
import {
  estimateGoal,
  extraQuota,
  quotaItemsText,
  reconfirmSuggestion,
  reconfirmTitle,
} from '@/lib/goal'

export function FirstConfirmCard({ turn, actions }: { turn: Turn; actions: PlanActions }) {
  const [allowRepair, setAllowRepair] = useState(false)
  const confirming = actions.confirmingTurnId === turn.id
  const canceling = actions.cancelingTurnId === turn.id
  const busy = confirming || canceling
  const estimate = estimateGoal(turn)
  const deliverables = (turn.deliverables ?? []).filter((item) => item.status !== 'superseded')

  const confirm = () => {
    if (busy) return
    actions.confirm(turn.id, {
      ...(allowRepair
        ? { extra_tool_calls: 1, extra_image_calls: 1, extra_revisions: 1 }
        : {}),
      confirm_token: turn.confirm_token ?? undefined,
    })
  }

  return (
    <section className="border-brand/35 bg-brand-soft/35 mr-6 space-y-2.5 rounded-[12px] border px-3 py-2.5">
      <div className="flex items-center justify-between gap-2">
        <span className="text-ink text-xs font-medium">确认修图方案</span>
        <span className="text-brand-strong text-[10px]">待你确认</span>
      </div>

      <div>
        <p className="text-faint text-[10px]">预期效果</p>
        <p className="text-ink mt-0.5 text-xs leading-relaxed whitespace-pre-wrap">{turn.reply}</p>
      </div>

      <div>
        <p className="text-faint text-[10px]">
          交付内容 · {estimate.deliverables || deliverables.length} 张
        </p>
        {deliverables.length > 0 ? (
          <ul className="mt-1 space-y-1">
            {deliverables.map((item) => (
              <li
                key={item.deliverable_id}
                className="bg-paper/85 border-line flex items-start gap-1.5 rounded-[10px] border px-2 py-1.5 text-[11px]"
              >
                <span className="bg-brand-soft text-brand-strong rounded-chip shrink-0 px-1.5 py-0.5 text-[10px] font-medium">
                  {item.deliverable_id}
                </span>
                <span className="text-ink min-w-0 flex-1 leading-relaxed">
                  {item.description}
                </span>
                {(item.ratio || (item.expected_width && item.expected_height)) && (
                  <span className="text-faint shrink-0 text-[10px] tabular-nums">
                    {item.ratio ??
                      `${item.expected_width}×${item.expected_height}`}
                  </span>
                )}
              </li>
            ))}
          </ul>
        ) : (
          <p className="text-muted mt-0.5 text-[11px]">完成后会在会话中给出成品。</p>
        )}
      </div>

      <div className="bg-paper/85 border-line rounded-chip flex items-center justify-between gap-2 border px-2.5 py-1.5 text-[11px]">
        <span className="text-muted">
          预计图片编辑{' '}
          <span className="text-ink font-medium tabular-nums">{estimate.imageCalls}</span> 次
        </span>
        <span className="bg-line-strong size-1 rounded-full" />
        <span className="text-muted">
          预计检查 <span className="text-ink font-medium tabular-nums">{estimate.checks}</span>{' '}
          次
        </span>
      </div>
      <p className="text-faint text-[10px] leading-relaxed">
        {estimate.midChecks > 0
          ? `检查含 ${estimate.midChecks} 次中途观察与最终验收`
          : '包含最终验收'}
        {estimate.toolCalls !== estimate.imageCalls
          ? ` · 共 ${estimate.toolCalls} 次工具调用`
          : ''}
      </p>

      <label
        className={`border-line bg-paper/70 flex gap-2 rounded-[10px] border px-2.5 py-2 ${
          busy ? 'opacity-60' : 'cursor-pointer'
        }`}
      >
        <input
          type="checkbox"
          checked={allowRepair}
          disabled={busy}
          onChange={(event) => setAllowRepair(event.target.checked)}
          className="accent-brand-strong mt-0.5 size-3.5 shrink-0"
        />
        <span className="min-w-0">
          <span className="text-ink block text-[11px] font-medium">允许额外 1 次自动修复</span>
          <span className="text-muted mt-0.5 block text-[10px] leading-relaxed">
            如果中途检查或验收发现可修复的小问题，允许自动再修复并复检一次。会同步增加 1 次工具调用、1 次生图/编辑和 1 次修订额度。
          </span>
        </span>
      </label>

      <div className="flex gap-1.5">
        <Button variant="solid" size="sm" disabled={busy} onClick={confirm}>
          {confirming ? '正在开始…' : '确认执行'}
        </Button>
        <Button variant="outline" size="sm" disabled={canceling} onClick={() => actions.cancel(turn.id)}>
          {canceling ? '取消中…' : '取消'}
        </Button>
      </div>
      {confirming && (
        <p className="text-brand-strong animate-pulse text-[10px] leading-relaxed">
          正在确认并开始执行，稍等片刻；如果耗时较长，可随时点「取消」中止。
        </p>
      )}
    </section>
  )
}

export function ReconfirmCard({ turn, actions }: { turn: Turn; actions: PlanActions }) {
  const pending = turn.pending_reconfirm
  if (!pending) return null

  const confirming = actions.confirmingTurnId === turn.id
  const canceling = actions.cancelingTurnId === turn.id
  const busy = confirming || canceling
  const hasResult = pending.canvas_conflict === 'before_apply'
  const suggestion = reconfirmSuggestion(pending)
  const quota = extraQuota(pending)
  const issue = (pending.reason || turn.reply || '').trim()

  const confirm = () => {
    if (busy) return
    actions.confirm(turn.id, {
      extra_tool_calls: pending.proposed_extra_tool_calls ?? 0,
      extra_image_calls: pending.proposed_extra_image_calls ?? 0,
      extra_revisions: pending.proposed_extra_revisions ?? 0,
      confirm_token: pending.confirm_token ?? turn.confirm_token ?? undefined,
    })
  }

  return (
    <section className="border-brand/35 bg-brand-soft/30 mr-6 space-y-2.5 rounded-[12px] border px-3 py-2.5">
      <div className="flex items-center justify-between gap-2">
        <span className="text-ink text-xs font-medium">{reconfirmTitle(pending.kind)}</span>
        <span className="text-brand-strong shrink-0 text-[10px]">
          {pending.from_verification ? '最终验收' : '待你确认'}
        </span>
      </div>

      <div>
        <p className="text-faint text-[10px]">发现的问题</p>
        <p className="text-ink mt-0.5 text-xs leading-relaxed whitespace-pre-wrap">{issue}</p>
      </div>

      <div>
        <p className="text-faint text-[10px]">建议处理方法</p>
        {suggestion.steps.length > 0 ? (
          <ol className="text-ink mt-1 space-y-1 text-[11px] leading-relaxed">
            {suggestion.steps.map((label, index) => (
              <li key={`${label}-${index}`} className="flex gap-1.5">
                <span className="text-brand-strong shrink-0 tabular-nums">{index + 1}.</span>
                <span>{label}</span>
              </li>
            ))}
          </ol>
        ) : null}
        <p className="text-muted mt-1 text-[11px] leading-relaxed">{suggestion.note}</p>
      </div>

      <div className="bg-paper/85 border-line rounded-[10px] border px-2.5 py-2">
        <p className="text-faint text-[10px]">需要追加的额度</p>
        {quota.length > 0 ? (
          <div className="mt-1 flex flex-wrap gap-1.5">
            {quota.map((item) => (
              <span
                key={item.label}
                className="bg-brand-soft text-brand-strong rounded-chip px-2 py-0.5 text-[11px] font-medium tabular-nums"
              >
                {item.label} +{item.value}
              </span>
            ))}
          </div>
        ) : (
          <p className="text-ink mt-0.5 text-[11px]">{quotaItemsText(quota)}</p>
        )}
      </div>

      <div className="flex gap-1.5">
        <Button variant="solid" size="sm" disabled={busy} onClick={confirm}>
          {confirming ? '正在继续…' : hasResult ? '采用结果并继续' : '同意并继续'}
        </Button>
        <Button variant="outline" size="sm" disabled={canceling} onClick={() => actions.cancel(turn.id)}>
          {canceling ? '取消中…' : hasResult ? '保留当前画布并结束' : '取消任务'}
        </Button>
      </div>
      {confirming && (
        <p className="text-brand-strong animate-pulse text-[10px] leading-relaxed">
          正在按确认的方案继续执行，可随时点「取消任务」中止。
        </p>
      )}
    </section>
  )
}
