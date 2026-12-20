import { useMutation } from '@tanstack/react-query'

import { agentApi } from '@/api/agent'
import { errorMessage } from '@/hooks/useAuth'
import { usePatchSession } from '@/hooks/useSessions'
import { saveDownload } from '@/lib/download'
import { toast } from '@/stores/toasts'

export function useGoalDeliverables(sessionId: string) {
  const patch = usePatchSession(sessionId)

  const single = useMutation({
    mutationFn: ({ turnId, deliverableId }: { turnId: string; deliverableId: string }) =>
      agentApi.downloadDeliverable(sessionId, turnId, deliverableId),
    onSuccess: ({ blob, filename }) => {
      saveDownload({ blob, filename })
      toast(`已下载 ${filename}`)
    },
    onError: (error) => toast(errorMessage(error), 'danger'),
  })

  const zip = useMutation({
    mutationFn: ({ turnId }: { turnId: string; count: number }) =>
      agentApi.exportDeliverables(sessionId, turnId),
    onSuccess: ({ blob, filename }, { count }) => {
      saveDownload({ blob, filename })
      toast(`已打包并下载 ${count} 张交付物`)
    },
    onError: (error) => toast(errorMessage(error), 'danger'),
  })

  const apply = useMutation({
    mutationFn: (assetId: string) => patch.mutateAsync({ current_asset_id: assetId }),
    onSuccess: () => toast('已应用到画布'),
    onError: (error) => toast(errorMessage(error), 'danger'),
  })

  return {
    downloadDeliverable: (turnId: string, deliverableId: string) =>
      single.mutate({ turnId, deliverableId }),
    downloadZip: (turnId: string, count: number) => zip.mutate({ turnId, count }),
    applyToCanvas: (assetId: string) => apply.mutate(assetId),
    downloadingId: single.isPending ? (single.variables?.deliverableId ?? null) : null,
    zippingTurnId: zip.isPending ? (zip.variables?.turnId ?? null) : null,
    applyingAssetId: apply.isPending ? (apply.variables ?? null) : null,
    busy: single.isPending || zip.isPending || apply.isPending,
  }
}
