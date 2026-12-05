import { env, InferenceSession } from 'onnxruntime-web/webgpu'
import wasmUrl from 'onnxruntime-web/ort-wasm-simd-threaded.asyncify.wasm?url'
import { readModel, type ModelFile } from './model-cache'

env.wasm.numThreads = 1
env.wasm.wasmPaths = { wasm: new URL(wasmUrl, self.location.href).href }

export type Backend = 'webgpu' | 'wasm'

export function createRuntime(download: (received: number, total: number) => void) {
  let backend: Backend | undefined
  let manifest: Record<string, ModelFile> | undefined
  const sessions = new Map<string, InferenceSession>()

  async function getSession(base: string, name: string) {
    const found = sessions.get(name)
    if (found) return found
    if (!manifest) {
      const response = await fetch(new URL('manifest.json', base), { cache: 'no-cache', credentials: 'omit' })
      if (!response.ok) throw new Error('Список моделей недоступен')
      manifest = await response.json() as Record<string, ModelFile>
    }
    const file = manifest[name]
    if (!file || !/^[a-f0-9]{64}$/.test(file.sha256) || !Number.isSafeInteger(file.size) || file.size <= 0 || file.size > 100_000_000) {
      throw new Error('Отсутствует проверенная версия модели')
    }
    const url = new URL(name, base)
    url.searchParams.set('v', file.sha256)
    const data = await readModel(url.href, file, received => download(received, file.size))
    const model = await InferenceSession.create(data, {
      executionProviders: backend === 'webgpu' ? ['webgpu'] : ['wasm'],
      enableCpuMemArena: false,
      enableMemPattern: false,
    })
    sessions.set(name, model)
    return model
  }

  async function withFallback<T>(base: string, name: string, run: (session: InferenceSession) => Promise<T>) {
    try {
      return await run(await getSession(base, name))
    } catch (error) {
      if (backend !== 'webgpu') throw error
      backend = 'wasm'
      const opened = [...sessions.values()]
      sessions.clear()
      await Promise.allSettled(opened.map(session => session.release()))
      return run(await getSession(base, name))
    }
  }

  async function select(forceWasm: boolean): Promise<Backend> {
    if (backend) return backend
    const gpu = (navigator as Navigator & { gpu?: { requestAdapter: () => Promise<object | null> } }).gpu
    backend = !forceWasm && await gpu?.requestAdapter().catch(() => null) ? 'webgpu' : 'wasm'
    return backend
  }

  return { select, run: withFallback, get backend() { return backend ?? 'wasm' } }
}
