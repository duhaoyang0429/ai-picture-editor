import { useEffect, useRef } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'

import { agentApi, type AgentMode, type ConfirmInput, type Turn } from '@/api/agent'
import { activityKey, useAgentActivity } from '@/stores/agentActivity'
import { toast } from '@/stores/toasts'
import { errorMessage } from '@/hooks/useAuth'

const turnsKey = (sessionId: string) => ['session', sessionId, 'messages']

function useRefreshTurn(sessionId: string) {
  const queryClient = useQueryClient()
  return () => {
    void queryClient.invalidateQueries({ queryKey: turnsKey(sessionId) })
    void queryClient.invalidateQueries({ queryKey: ['session', sessionId] })
    void queryClient.invalidateQueries({ queryKey: ['session', sessionId, 'history'] })
  }
}

function turnSignature(turn: Turn): string {
  return [
    turn.id,
    turn.status,
    turn.goal_phase ?? '',
    turn.goal_achieved ?? '',
    turn.plan_version ?? '',
    turn.verification?.rounds_completed ?? '',
    turn.pending_reconfirm?.kind ?? '',
    (turn.steps ?? []).map((step) => `${step.id}:${step.status}`).join(','),
  ].join('|')
}

export function useTurns(sessionId: string) {
  const queryClient = useQueryClient()
  const pending = useAgentActivity((state) => state.pending)
  const cancelled = useAgentActivity((state) => state.cancelled)
  const prefix = `${sessionId}:`
  const query = useQuery({
    queryKey: turnsKey(sessionId),
    queryFn: () => agentApi.turns(sessionId),
    // 第一步 SSE 结束时下一步可能还没写进计划，整轮 running 时接着拉，避免卡片停在「等待中」
    refetchInterval: (current) => {
      const last = current.state.data?.at(-1)
      const suppressed = last ? Boolean(cancelled[activityKey(sessionId, last.id)]) : false
      const active =
        !suppressed &&
        (last?.status === 'running' ||
          last?.goal_phase === 'observing' ||
          last?.goal_phase === 'verifying')
      const pendingAction = Object.entries(pending).some(
        ([key, count]) => count > 0 && key.startsWith(prefix) && !cancelled[key],
      )
      return active || pendingAction ? 800 : false
    },
  })

  const lastTurn = query.data?.at(-1)
  const signature = lastTurn ? turnSignature(lastTurn) : ''
  const previous = useRef('')
  useEffect(() => {
    if (!signature) {
      previous.current = ''
      return
    }
    const before = previous.current
    previous.current = signature
    if (!before || before === signature) return
    void queryClient.invalidateQueries({ queryKey: ['session', sessionId] })
    void queryClient.invalidateQueries({ queryKey: ['session', sessionId, 'history'] })
  }, [signature, sessionId, queryClient])

  useEffect(() => {
    previous.current = ''
  }, [sessionId])

  return query
}

export function useSendMessage(sessionId: string) {
  const refresh = useRefreshTurn(sessionId)
  return useMutation({
    mutationFn: ({ text, mode }: { text: string; mode: AgentMode }) =>
      agentApi.send(sessionId, text, mode),
    onSuccess: refresh,
  })
}

export function usePlanActions(sessionId: string) {
  const refresh = useRefreshTurn(sessionId)
  const cancelRequested = useRef(new Set<string>())

  const begin = (turnId: string) => {
    useAgentActivity.getState().begin(sessionId, turnId)
  }
  const end = (turnId: string) => {
    useAgentActivity.getState().end(sessionId, turnId)
  }

  const confirm = useMutation({
    mutationFn: ({ turnId, input }: { turnId: string; input?: ConfirmInput }) =>
      agentApi.confirm(sessionId, turnId, input),
    onMutate: ({ turnId }) => {
      begin(turnId)
      refresh()
    },
    onSuccess: refresh,
    onError: (error, { turnId }) => {
      // 用户已点击取消时，被拦截或中断的确认请求不再弹错误提示
      if (!cancelRequested.current.has(turnId)) toast(errorMessage(error), 'danger')
    },
    onSettled: (_data, _error, { turnId }) => {
      end(turnId)
      cancelRequested.current.delete(turnId)
      refresh()
    },
  })

  const cancel = useMutation({
    mutationFn: (turnId: string) => {
      cancelRequested.current.add(turnId)
      return agentApi.cancel(sessionId, turnId)
    },
    onMutate: (turnId) => {
      begin(turnId)
      refresh()
    },
    onSuccess: (_data, turnId) => {
      // 取消已生效：即使此前并发发出的确认请求尚未返回，也立即停止该轮轮询
      useAgentActivity.getState().markCancelled(sessionId, turnId)
    },
    onError: (error) => toast(errorMessage(error), 'danger'),
    onSettled: (_data, _error, turnId) => {
      end(turnId)
      refresh()
    },
  })

  const retry = useMutation({
    mutationFn: (turnId: string) => agentApi.retry(sessionId, turnId),
    onMutate: (turnId) => {
      begin(turnId)
      refresh()
    },
    onSuccess: refresh,
    onError: (error) => toast(errorMessage(error), 'danger'),
    onSettled: (_data, _error, turnId) => {
      end(turnId)
      refresh()
    },
  })

  return {
    confirm: (turnId: string, input?: ConfirmInput) => confirm.mutate({ turnId, input }),
    cancel: (turnId: string) => cancel.mutate(turnId),
    retry: (turnId: string) => retry.mutate(turnId),
    busy: confirm.isPending || cancel.isPending || retry.isPending,
    confirmingTurnId: confirm.isPending ? (confirm.variables?.turnId ?? null) : null,
    cancelingTurnId: cancel.isPending ? (cancel.variables ?? null) : null,
    retryingTurnId: retry.isPending ? (retry.variables ?? null) : null,
  }
}

export type PlanActions = ReturnType<typeof usePlanActions>
