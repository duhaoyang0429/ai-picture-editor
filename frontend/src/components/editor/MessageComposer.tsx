import { useState } from 'react'

import Button from '@/components/ui/Button'

export default function MessageComposer({
  pending,
  pendingLabel = '思考中…',
  error,
  placeholder = '描述你想要的效果，也可以先圈选需要修改的区域…… 回车发送',
  onSend,
}: {
  pending: boolean
  pendingLabel?: string
  error?: string | null
  placeholder?: string
  onSend: (text: string) => Promise<unknown>
}) {
  const [text, setText] = useState('')
  const [submitting, setSubmitting] = useState(false)
  const busy = pending || submitting
  const canSend = text.trim().length > 0 && !busy

  const submit = async () => {
    if (!canSend) return
    const value = text.trim()
    setSubmitting(true)
    try {
      await onSend(value)
      // 发送成功才清空；若期间用户又重新输入了内容则保留新输入
      setText((current) => (current.trim() === value ? '' : current))
    } catch {
      // 失败时保留草稿，错误文案由父组件根据发送状态展示
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <div className="border-line shrink-0 border-t p-3">
      <textarea
        rows={2}
        value={text}
        onChange={(event) => setText(event.target.value)}
        onKeyDown={(event) => {
          if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
            event.preventDefault()
            void submit()
          }
        }}
        placeholder={placeholder}
        aria-label="描述修图目标"
        className="border-line text-ink placeholder:text-faint rounded-control focus:border-line-strong w-full resize-none border px-3 py-2 text-xs leading-relaxed outline-none transition-colors"
      />
      <Button
        variant="solid"
        block
        className="mt-2 py-2"
        disabled={!canSend}
        onClick={() => void submit()}
      >
        {busy ? pendingLabel : '发送'}
      </Button>
      {error && <p className="text-danger mt-2 text-[11px] leading-relaxed">{error}</p>}
    </div>
  )
}
