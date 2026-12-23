import { api, apiError } from '@/api/client'
import type { RunStatus } from '@/api/runs'
import { filenameFromDisposition, type DownloadFile } from '@/lib/download'

export type AgentMode = 'legacy' | 'multimodal'

export type StepStatus =
  | 'pending'
  | 'waiting'
  | 'queued'
  | 'running'
  | 'succeeded'
  | 'failed'
  | 'canceled'

export type PlanStep = {
  id: string
  tool: string
  label: string
  params?: Record<string, unknown>
  depends_on: string[]
  observe_after?: boolean
  run_id: string | null
  status: StepStatus
}

export type GoalPhase =
  | 'awaiting_confirm'
  | 'running'
  | 'observing'
  | 'verifying'
  | 'awaiting_reconfirm'
  | 'needs_human_review'
  | 'completed'
  | 'failed'
  | 'canceled'

export type ConfirmInput = {
  extra_tool_calls?: number
  extra_image_calls?: number
  extra_revisions?: number
  confirm_token?: string
}

export type GoalDeliverable = {
  deliverable_id: string
  artifact_ref: string
  description: string
  ratio: string | null
  expected_width: number | null
  expected_height: number | null
  background: string | null
  required_texts: string[]
  forbidden_texts: string[]
  status: 'pending' | 'ready' | 'superseded'
  resolved_asset_id: string | null
  history_refs: string[]
}

export type AcceptanceCriterion = {
  id: string
  description: string
  required: boolean
  check_by: 'metadata' | 'ocr' | 'visual'
  deliverable_ids: string[]
  expected_width?: number | null
  expected_height?: number | null
  background?: string | null
  expected_texts?: string[]
  forbidden_texts?: string[]
}

export type GoalScope = {
  tool_call_count: number
  estimated_image_calls: number
  estimated_deliverable_count: number
  mid_checkpoints: number
  final_verification: boolean
  max_auto_revisions: number
}

export type GoalBudget = {
  user_approved_tool_calls: number
  user_approved_image_calls: number
  user_approved_revisions: number
  system_hard_tool_calls: number
  system_hard_image_calls: number
  system_hard_vlm_calls: number
  system_hard_revisions: number
  reserved_final_verify_vlm_calls: number
  spent_tool_calls: number
  reserved_tool_calls: number
  spent_image_calls: number
  reserved_image_calls: number
  spent_vlm_calls: number
  reserved_vlm_calls: number
  used_revisions: number
  active_elapsed_seconds: number
  system_execution_timeout_seconds: number
}

export type GoalObservation = {
  step_id?: string
  step_label?: string
  trigger?: string
  post_auth_replan?: boolean
  action?: string
  visual_assessment?: string
  reason?: string
  user_message?: string
  at?: string
}

export type ProposedReconfirmStep = {
  id?: string
  tool: string
  params?: Record<string, unknown>
  status?: string
  depends_on?: string[]
}

export type PendingReconfirm = {
  kind: string
  reason: string
  reconfirm_mode: 'resume' | 'apply_proposed_steps' | 'replan_after_auth'
  step_id?: string | null
  source_run_id?: string | null
  source_trigger?: string | null
  from_verification?: boolean
  verification_round?: number
  canvas_key_at_pause?: string | null
  canvas_conflict?: 'before_execution' | 'before_apply' | null
  proposed_extra_tool_calls: number
  proposed_extra_image_calls: number
  proposed_extra_revisions: number
  proposed_steps: ProposedReconfirmStep[]
  proposed_step_labels?: string[]
  proposed_deliverables: Record<string, unknown>[]
  ref_remap?: Record<string, string>
  created_at?: string
  confirm_token?: string | null
}

export type CriterionResult = {
  criterion_id: string
  status: 'pass' | 'fail' | 'uncertain'
  evidence: string
  deliverable_ids?: string[]
}

export type DeliverableAssessment = {
  deliverable_id: string
  status: 'pass' | 'fail' | 'uncertain'
  evidence: string
  defects?: string[]
}

export type GoalVerification = {
  selected_version?: 'initial' | 'repaired' | null
  recommended_version?: 'initial' | 'repaired' | null
  selection_reason?: string
  rounds_completed: number
  repair_rounds_used: number
  max_repair_rounds: number
  latest_verdict: 'pass' | 'repair' | 'reconfirm' | 'uncertain' | null
  goal_achieved: boolean | null
  summary: string
  goal_direct_assessment: string
  criteria_results: CriterionResult[]
  deliverable_assessments: DeliverableAssessment[]
  deterministic_checks: Record<string, unknown>[]
  ocr_evidence: Record<string, unknown>[]
  uncertain_points: string[]
  guardrail_notes: string[]
  initial_deliverables_snapshot: Record<string, unknown>[]
  repaired_deliverables_snapshot: Record<string, unknown>[]
  history: Record<string, unknown>[]
}

export type Turn = {
  id: string
  revision: number
  goal: string
  reply: string
  status: RunStatus
  error: string | null
  created_at: string
  steps: PlanStep[]
  goal_phase?: GoalPhase | null
  goal_achieved?: boolean | null
  plan_version?: number | null
  deliverables?: GoalDeliverable[] | null
  acceptance?: AcceptanceCriterion[] | null
  scope?: GoalScope | null
  budget?: GoalBudget | null
  pending_reconfirm?: PendingReconfirm | null
  verification?: GoalVerification | null
  observations?: GoalObservation[] | null
  confirm_token?: string | null
  can_retry?: boolean
}

export const agentApi = {
  turns: (sessionId: string) => api.get<Turn[]>(`/sessions/${sessionId}/messages`),
  send: (sessionId: string, text: string, mode: AgentMode = 'multimodal') =>
    api.post<Turn>(`/sessions/${sessionId}/messages`, { text, mode }),
  confirm: (sessionId: string, turnId: string, input?: ConfirmInput) =>
    api.post<Turn>(
      `/sessions/${sessionId}/messages/${turnId}/confirm`,
      input ?? {},
    ),
  cancel: (sessionId: string, turnId: string) =>
    api.post<Turn>(`/sessions/${sessionId}/messages/${turnId}/cancel`),
  retry: (sessionId: string, turnId: string) =>
    api.post<Turn>(`/sessions/${sessionId}/messages/${turnId}/retry`),
  downloadDeliverable: (
    sessionId: string,
    turnId: string,
    deliverableId: string,
  ): Promise<DownloadFile> =>
    downloadDeliverable(sessionId, turnId, deliverableId),
  exportDeliverables: (sessionId: string, turnId: string): Promise<DownloadFile> =>
    exportDeliverables(sessionId, turnId),
}

async function downloadDeliverable(
  sessionId: string,
  turnId: string,
  deliverableId: string,
): Promise<DownloadFile> {
  const response = await fetch(
    `/api/sessions/${sessionId}/messages/${turnId}/deliverables/${encodeURIComponent(deliverableId)}`,
  )
  if (!response.ok) throw await apiError(response, '下载交付物失败')
  return {
    blob: await response.blob(),
    filename: filenameFromDisposition(
      response.headers.get('Content-Disposition'),
      `${deliverableId}.png`,
    ),
  }
}

async function exportDeliverables(sessionId: string, turnId: string): Promise<DownloadFile> {
  const response = await fetch(
    `/api/sessions/${sessionId}/messages/${turnId}/deliverables/export`,
  )
  if (!response.ok) throw await apiError(response, '打包交付物失败')
  return {
    blob: await response.blob(),
    filename: filenameFromDisposition(response.headers.get('Content-Disposition'), '交付物.zip'),
  }
}
