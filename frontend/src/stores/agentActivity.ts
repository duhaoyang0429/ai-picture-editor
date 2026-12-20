import { create } from 'zustand'

/**
 * 记录处于请求中的轮次，让消息轮询在首次确认/取消请求返回前就启动。
 * 计数按会话+轮次隔离并严格成对增减；取消成功的轮次单独标记，立即停止该轮轮询。
 */
type AgentActivityState = {
  pending: Record<string, number>
  cancelled: Record<string, true>
  begin: (sessionId: string, turnId: string) => void
  end: (sessionId: string, turnId: string) => void
  markCancelled: (sessionId: string, turnId: string) => void
}

export const activityKey = (sessionId: string, turnId: string) => `${sessionId}:${turnId}`

export const useAgentActivity = create<AgentActivityState>((set) => ({
  pending: {},
  cancelled: {},
  begin: (sessionId, turnId) =>
    set((state) => {
      const key = activityKey(sessionId, turnId)
      const cancelled = { ...state.cancelled }
      delete cancelled[key]
      return {
        pending: { ...state.pending, [key]: (state.pending[key] ?? 0) + 1 },
        cancelled,
      }
    }),
  end: (sessionId, turnId) =>
    set((state) => {
      const key = activityKey(sessionId, turnId)
      const next = { ...state.pending }
      const remaining = (next[key] ?? 0) - 1
      if (remaining > 0) next[key] = remaining
      else delete next[key]
      return { pending: next }
    }),
  markCancelled: (sessionId, turnId) =>
    set((state) => ({
      cancelled: { ...state.cancelled, [activityKey(sessionId, turnId)]: true },
    })),
}))
