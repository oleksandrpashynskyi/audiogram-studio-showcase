import { useEffect, useRef } from "react"
import { normalizeCuts, type CutSpan } from "@/lib/cuts"
import { commitProjectDrafts, getProjectSaveSnapshot, subscribeProjectSaves } from "@/lib/pending-saves"
import { useStore } from "@/lib/store"
import type { Project } from "@/lib/types"
import type { UndoEntry, UndoStack } from "@/lib/undo-stack"

/** The cuts to save: a list, or a change to apply to the cuts as they are when it runs. */
export type CutsChange = CutSpan[] | ((current: CutSpan[]) => CutSpan[])

/**
 * Keep a failed optimistic edit's original Undo step until its cumulative retry saves.
 * Edits run one after another: a second cut made while the first is saving
 * waits its turn (and applies to the cuts the first one left) instead of failing.
 */
export function useAudioEdits(project: Project, undoStack: UndoStack) {
  const updateProject = useStore((state) => state.updateProject)
  const queue = useRef<Promise<void>>(Promise.resolve())
  const history = useRef(new Map<number, UndoEntry>())
  const acknowledge = () => {
    const through = getProjectSaveSnapshot(project.id).persistedRevision
    for (const [revision, entry] of history.current) {
      if (revision > through) break
      history.current.delete(revision)
      undoStack.push(entry)
    }
  }
  useEffect(() => subscribeProjectSaves(acknowledge))
  const perform = async (change: CutsChange, label: string) => {
    if (undoStack.getState().busy) throw new Error("An audio edit is still saving. Try again in a moment.")
    {
      await commitProjectDrafts(project.id)
      const current = useStore.getState().currentProject
      if (current?.id !== project.id) throw new Error("This project is no longer open.")
      const before = normalizeCuts(current.settings.cuts)
      const next = typeof change === "function" ? change(before) : change
      const duration = current.audio.duration_seconds ?? Infinity
      const normalized = normalizeCuts(next.map((span) => ({ start: Math.min(duration, span.start), end: Math.min(duration, span.end) })))
      if (JSON.stringify(before) === JSON.stringify(normalized) && !getProjectSaveSnapshot(project.id).error) return
      const save = (value: CutSpan[]) => updateProject(project.id, { settings: { cuts: value } })
      const entry = { label, undo: () => save(before), redo: () => save(normalized) }
      const previousRevision = getProjectSaveSnapshot(project.id).revision
      const saving = save(normalized)
      const revision = getProjectSaveSnapshot(project.id).revision
      // Real store saves register synchronously; simple test/host adapters may not.
      if (revision > previousRevision) history.current.set(revision, entry)
      try { await saving }
      catch (error) {
        throw new Error(`${error instanceof Error ? error.message : "Audio edit could not be saved"}. Retry saving to keep this edit and its Undo step.`)
      }
      if (revision > previousRevision) acknowledge()
      else undoStack.push(entry)
    }
  }
  return (change: CutsChange, label: string): Promise<void> => {
    const run = queue.current.then(() => perform(change, label))
    queue.current = run.catch(() => undefined)
    return run
  }
}
