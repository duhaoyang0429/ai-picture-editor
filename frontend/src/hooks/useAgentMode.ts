import { useState } from 'react'

import type { AgentMode } from '@/api/agent'

const STORAGE_KEY = 'ai-picture-editor.agent-mode'

function readStoredMode(): AgentMode {
  try {
    return localStorage.getItem(STORAGE_KEY) === 'legacy' ? 'legacy' : 'multimodal'
  } catch {
    return 'multimodal'
  }
}

/** 首次默认智能修图，之后记住用户上次的选择。 */
export function useAgentMode() {
  const [mode, setModeState] = useState<AgentMode>(readStoredMode)

  const setMode = (next: AgentMode) => {
    setModeState(next)
    try {
      localStorage.setItem(STORAGE_KEY, next)
    } catch {
      // 隐私模式禁用存储时只在本页生效
    }
  }

  return [mode, setMode] as const
}
