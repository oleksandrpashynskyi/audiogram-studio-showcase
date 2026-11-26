import { act, renderHook } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { apiUpdateProject } from "@/lib/api"
import { forgetProjectSaves, getProjectSaveSnapshot, retryProjectSaves } from "@/lib/pending-saves"
import { useStore } from "@/lib/store"
import { UndoStack } from "@/lib/undo-stack"
import { makeProject } from "@/test/fixtures"
import { useAudioEdits } from "./use-audio-edits"

vi.mock("@/lib/api", async (original) => ({ ...await original<typeof import("@/lib/api")>(), apiUpdateProject: vi.fn() }))
const initial = useStore.getState()

function setup() {
  const project = makeProject()
  project.audio.duration_seconds = 20
  project.settings.cuts = []
  useStore.setState({ ...initial, currentProject: project }, true)
  const stack = new UndoStack()
  const hook = renderHook(() => useAudioEdits(project, stack))
  return { ...hook, project, stack }
}

function successfulSaves() {
  vi.mocked(apiUpdateProject).mockImplementation(async (_id, patch) => {
    const current = useStore.getState().currentProject!
    return { ...current, settings: { ...current.settings, ...patch.settings,
      f14_by_aspect: current.settings.f14_by_aspect, thumbnail_by_aspect: current.settings.thumbnail_by_aspect } }
  })
}

describe("undoable audio range persistence", () => {
  beforeEach(() => { forgetProjectSaves(); vi.mocked(apiUpdateProject).mockReset() })
  it("keeps the durable before-state through a failed optimistic save and global retry", async () => {
    const { result, project, stack } = setup()
    vi.mocked(apiUpdateProject).mockRejectedValueOnce(new Error("offline"))
    await act(async () => { await expect(result.current([{ start: 2, end: 4 }], "Cut range")).rejects.toThrow("Retry saving") })
    expect(useStore.getState().currentProject!.settings.cuts).toEqual([{ start: 2, end: 4 }])
    expect(getProjectSaveSnapshot(project.id).status).toBe("failed")
    expect(stack.getState().canUndo).toBe(false)
    successfulSaves()
    await act(async () => { await retryProjectSaves(project.id) })
    expect(stack.getState().undoLabel).toBe("Cut range")
    await act(async () => { await stack.undo() })
    expect(useStore.getState().currentProject!.settings.cuts).toEqual([])
    await act(async () => { await stack.redo() })
    expect(useStore.getState().currentProject!.settings.cuts).toEqual([{ start: 2, end: 4 }])
  })
  it("a later settings save recovers the cut and its Undo without losing the other setting", async () => {
    const { result, project, stack } = setup()
    vi.mocked(apiUpdateProject).mockRejectedValueOnce(new Error("offline"))
    await act(async () => { await expect(result.current([{ start: 2, end: 4 }], "Cut range")).rejects.toThrow() })
    successfulSaves()
    await act(async () => { await useStore.getState().updateProject(project.id, { settings: { intro_title: "A title" } }) })
    await act(async () => { await stack.undo() })
    expect(useStore.getState().currentProject!.settings.cuts).toEqual([])
    expect(useStore.getState().currentProject!.settings.intro_title).toBe("A title")
  })
  it("clamps to source duration and ignores clean no-op cuts", async () => {
    const { result, stack } = setup()
    successfulSaves()
    await act(async () => { await result.current([], "No change") })
    expect(apiUpdateProject).not.toHaveBeenCalled()
    await act(async () => { await result.current([{ start: -1, end: 30 }], "Cut range") })
    expect(useStore.getState().currentProject!.settings.cuts).toEqual([{ start: 0, end: 20 }])
    expect(stack.getState().canUndo).toBe(true)
  })

  it("a second cut made while the first saves waits its turn and keeps both", async () => {
    const { result, stack } = setup()
    successfulSaves()
    await act(async () => {
      await Promise.all([
        result.current((current) => [...current, { start: 1, end: 2 }], "Cut a word"),
        result.current((current) => [...current, { start: 5, end: 6 }], "Cut another word"),
      ])
    })
    expect(useStore.getState().currentProject!.settings.cuts).toEqual([{ start: 1, end: 2 }, { start: 5, end: 6 }])
    expect(stack.getState().canUndo).toBe(true)
  })
})
