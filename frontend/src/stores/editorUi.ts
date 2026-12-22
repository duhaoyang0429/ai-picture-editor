import { create } from 'zustand'

export type SelectMode = 'point' | 'brush'
export type Marker = { index: number; x: number; y: number }
export type CanvasSelection = {
  revision: number
  maskId: string
  maskUrl: string
  markers: Marker[]
}

type EditorUi = {
  compareOpen: boolean
  compareAt: number
  selectMode: SelectMode | null
  selection: CanvasSelection | null
  setCompareOpen: (open: boolean) => void
  setCompareAt: (value: number) => void
  setSelectMode: (mode: SelectMode | null) => void
  setSelection: (selection: CanvasSelection | null) => void
  dropStaleSelection: (revision: number) => void
}

export const useEditorUi = create<EditorUi>((set) => ({
  compareOpen: false,
  compareAt: 0.5,
  selectMode: null,
  selection: null,

  setCompareOpen: (compareOpen) =>
    set((state) => ({
      compareOpen,
      selectMode: compareOpen ? null : state.selectMode,
    })),

  setCompareAt: (compareAt) => set({ compareAt }),

  setSelectMode: (selectMode) =>
    set((state) => ({
      selectMode,
      compareOpen: selectMode ? false : state.compareOpen,
    })),

  setSelection: (selection) => set({ selection }),

  dropStaleSelection: (revision) =>
    set((state) =>
      state.selection && state.selection.revision !== revision ? { selection: null } : state,
    ),
}))
