import { prepareRegions, type Frame, type Region } from './detector'
import { inferMask } from './segment'
import { createRuntime, type Backend } from './runtime'
import { combineRegions, restoreRegion } from './inpaint'
import { manualRegions, maskPreview, type EditableMask } from './editor-mask'

export type WorkerRequest = Frame & { base: string; threshold: number; forceWasm: boolean; edited?: EditableMask }
export type WorkerReply =
  | { kind: 'progress'; progress: number }
  | { kind: 'download'; received: number; total: number }
  | { kind: 'done'; rgba?: Uint8ClampedArray<ArrayBuffer>; mask?: EditableMask; regions: number; uncertain: boolean; restricted: boolean; backend: Backend }
  | { kind: 'error'; message: string }

const runtime = createRuntime((received, total) => report({ kind: 'download', received, total }))

function report(reply: WorkerReply, transfer: Transferable[] = []) {
  self.postMessage(reply, { transfer })
}

function restore(data: WorkerRequest, region: Region) {
  return runtime.run(data.base, 'lama_512_int8.onnx', session => restoreRegion(session, data, region))
}

self.onmessage = async ({ data }: MessageEvent<WorkerRequest>) => {
  try {
    await runtime.select(data.forceWasm)

    if (data.edited) {
      const { edited } = data
      if (!Number.isInteger(edited.width) || !Number.isInteger(edited.height) ||
          edited.width < 1 || edited.height < 1 || edited.width * edited.height !== edited.alpha.length) {
        throw new Error('Некорректная маска')
      }
      report({ kind: 'progress', progress: 35 })
      let regions = 0
      for (const region of manualRegions(data, edited)) {
        await restore(data, region)
        regions++
        report({ kind: 'progress', progress: Math.min(90, 35 + regions * 5) })
      }
      if (!regions) {
        report({ kind: 'done', regions: 0, uncertain: true, restricted: false, backend: runtime.backend })
        return
      }
      const rgba = data.rgba as Uint8ClampedArray<ArrayBuffer>
      report({ kind: 'done', rgba, mask: edited, regions, uncertain: false, restricted: false, backend: runtime.backend }, [rgba.buffer, edited.alpha.buffer])
      return
    }

    const { scores, width, height } = await runtime.run(data.base, 'watermark-mnv3-v1.onnx', model => inferMask(model, data))
    const prepared = prepareRegions(data, scores, width, height, data.threshold)
    const { count, uncertain, restricted } = prepared
    const regions = combineRegions(prepared.regions)
    if (regions.length === 0) {
      report({ kind: 'done', regions: 0, uncertain: true, restricted, backend: runtime.backend })
      return
    }

    report({ kind: 'progress', progress: 35 })
    for (const [index, region] of regions.entries()) {
      await restore(data, region)
      report({ kind: 'progress', progress: Math.round(35 + 55 * (index + 1) / regions.length) })
    }
    const rgba = data.rgba as Uint8ClampedArray<ArrayBuffer>
    const mask = maskPreview(data, regions)
    report({ kind: 'done', rgba, mask, regions: count, uncertain, restricted, backend: runtime.backend }, [rgba.buffer, mask.alpha.buffer])
  } catch (error) {
    report({
      kind: 'error',
      message: error instanceof Error ? error.message : String(error),
    })
  }
}
