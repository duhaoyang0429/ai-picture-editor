import { create } from 'zustand'

/** 记录处于请求中的轮次，让消息轮询在首次确认/取消请求返回前就启动。 */
type AgentActivityState = {
  pending: Record<string, number>
  begin: (turnId: string) => void
  end: (turnId: string) => void
}

export const useAgentActivity = create<AgentActivityState>((set) => ({
  pending: {},
  begin: (turnId) =>
    set((state) => ({
      pending: { ...state.pending, [turnId]: (state.pending[turnId] ?? 0) + 1 },
    })),
  end: (turnId) =>
    set((state) => {
      const next = { ...state.pending }
      const remaining = (next[turnId] ?? 0) - 1
      if (remaining > 0) next[turnId] = remaining
      else delete next[turnId]
      return { pending: next }
    }),
}))
