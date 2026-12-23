import type { GoalObservation, PendingReconfirm, PlanStep, Turn } from '@/api/agent'
import { toolLabel } from '@/lib/tools'

export const AGENT_COPY = {
  placeholder: '描述你想要的效果，也可以先圈选需要修改的区域…… 回车发送',
  busy: '正在理解图片…',
  empty: '描述最终想得到的效果，例如「做成 1:1 干净白底主图」。我会先给出方案，确认后自动修图并验收。',
}

export function isGoalTurn(turn: Turn): boolean {
  return turn.goal_phase != null
}

export const GOAL_STEP_STATUS: Record<string, string> = {
  pending: '等待执行',
  waiting: '待确认',
  queued: '排队中',
  running: '进行中',
  succeeded: '已完成',
  failed: '未完成',
  canceled: '已取消',
}

export type GoalEstimate = {
  toolCalls: number
  imageCalls: number
  midChecks: number
  finalVerify: boolean
  checks: number
  deliverables: number
}

export function estimateGoal(turn: Turn): GoalEstimate {
  const steps = turn.steps ?? []
  const scope = turn.scope
  const budget = turn.budget
  const imageCalls = budget?.user_approved_image_calls ?? scope?.estimated_image_calls ?? 0
  const toolCalls = budget?.user_approved_tool_calls ?? scope?.tool_call_count ?? steps.length
  const midChecks = scope?.mid_checkpoints ?? steps.filter((step) => step.observe_after).length
  const finalVerify = scope?.final_verification ?? true
  return {
    toolCalls,
    imageCalls,
    midChecks,
    finalVerify,
    checks: midChecks + (finalVerify ? 1 : 0),
    deliverables:
      turn.deliverables?.filter((item) => item.status !== 'superseded').length ??
      scope?.estimated_deliverable_count ??
      0,
  }
}

export const RECONFIRM_TITLES: Record<string, string> = {
  budget_exceeded: '需要追加额度后才能继续',
  verification_reconfirm: '验收发现问题，请确认修复方案',
  canvas_changed: '画布已变化，请核对后继续',
  observer_reconfirm: '中途检查需要你确认',
  selection_incompatible: '原选区无法继续使用，请确认',
  goal_change: '调整方案偏离目标，请确认',
  observation_recovery_exhausted: '中途检查未完成，请确认',
  verification_recovery_exhausted: '最终验收未完成，请确认',
}

export function reconfirmTitle(kind: string): string {
  return RECONFIRM_TITLES[kind] ?? '需要你确认后继续'
}

export function reconfirmSuggestion(pending: PendingReconfirm): {
  steps: string[]
  note: string
} {
  const labels =
    pending.proposed_step_labels?.length
      ? pending.proposed_step_labels
      : (pending.proposed_steps ?? []).map((step) => toolLabel(step.tool) || step.tool)
  if (labels.length > 0) {
    return { steps: labels, note: '按以上建议步骤处理后继续执行。' }
  }
  if (pending.reconfirm_mode === 'apply_proposed_steps') {
    return { steps: [], note: '确认后按建议方案继续执行。' }
  }
  if (pending.reconfirm_mode === 'replan_after_auth') {
    return {
      steps: [],
      note: pending.from_verification
        ? '确认后会重新制定修复方案，修复后再复检成品。'
        : '确认后会重新制定修复方案并继续执行。',
    }
  }
  if (pending.canvas_conflict === 'before_apply') {
    return {
      steps: [],
      note: '采用会切回原任务的整张结果并继续后续步骤。这一步无需重新生成。保留当前画布则结束任务，图片墙中的候选仍可使用。',
    }
  }
  if (pending.canvas_conflict === 'before_execution') {
    return { steps: [], note: '继续会在当前画布和选区上执行这一步。请先核对图片和目标区域。' }
  }
  if (pending.kind === 'canvas_changed') {
    return { steps: [], note: '确认后会基于最新画布继续执行剩余步骤。' }
  }
  return { steps: [], note: '确认后继续执行剩余步骤。' }
}

export type QuotaItem = { label: string; value: number }

export function extraQuota(pending: PendingReconfirm): QuotaItem[] {
  return [
    { label: '工具调用', value: pending.proposed_extra_tool_calls ?? 0 },
    { label: '生图/编辑', value: pending.proposed_extra_image_calls ?? 0 },
    { label: '自动修订', value: pending.proposed_extra_revisions ?? 0 },
  ].filter((item) => item.value > 0)
}

export function quotaItemsText(items: QuotaItem[]): string {
  if (items.length === 0) return '无需追加额度'
  return items.map((item) => `${item.label} +${item.value}`).join(' · ')
}

export type ObservationView = {
  title: string
  detail: string
  tone: 'normal' | 'warn' | 'danger'
  stepLabel: string
}

export function describeObservation(obs: GoalObservation, steps: PlanStep[]): ObservationView {
  const stepLabel =
    obs.step_label || steps.find((step) => step.id === obs.step_id)?.label || ''
  const action = obs.action ?? ''
  const assessment = (obs.visual_assessment ?? '').trim()
  const reason = (obs.reason ?? '').trim()
  const message = (obs.user_message ?? '').trim()

  switch (action) {
    case 'continue':
      return {
        title: '中途检查通过',
        detail: assessment || reason || '这一步的效果符合预期，继续执行。',
        tone: 'normal',
        stepLabel,
      }
    case 'revise':
      return {
        title: '发现问题并调整后续做法',
        detail:
          [reason || assessment, message].filter(Boolean).join(' ') ||
          '根据当前效果调整了后续步骤。',
        tone: 'warn',
        stepLabel,
      }
    case 'reconfirm':
      return {
        title: '发现问题，需要你确认',
        detail: message || reason || assessment || '这一步需要确认后再继续。',
        tone: 'warn',
        stepLabel,
      }
    case 'stop':
      return {
        title: '发现问题，已停止自动处理',
        detail: message || reason || assessment || '当前问题无法安全自动修复。',
        tone: 'danger',
        stepLabel,
      }
    case 'skipped_vlm_budget':
      return {
        title: '跳过了中途检查',
        detail: reason || '检查额度不足，继续按计划执行。',
        tone: 'normal',
        stepLabel,
      }
    case 'skipped_no_image':
      return {
        title: '跳过中途检查',
        detail: reason || '这一步没有可检查的图片，继续执行。',
        tone: 'normal',
        stepLabel,
      }
    default:
      return {
        title: '中途观察',
        detail: assessment || reason || message || '',
        tone: 'normal',
        stepLabel,
      }
  }
}
