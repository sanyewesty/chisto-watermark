const CACHE = 'chisto-models-v5'
const STORE = 'weights'

function openCache() {
  return new Promise<IDBDatabase>((resolve, reject) => {
    const request = indexedDB.open(CACHE, 1)
    request.onupgradeneeded = () => { request.result.createObjectStore(STORE) }
    request.onsuccess = () => resolve(request.result)
    request.onerror = () => reject(request.error)
  })
}

function useCache<T>(database: IDBDatabase, mode: IDBTransactionMode, operation: (store: IDBObjectStore) => IDBRequest<T>) {
  return new Promise<T>((resolve, reject) => {
    const transaction = database.transaction(STORE, mode)
    const request = operation(transaction.objectStore(STORE))
    transaction.oncomplete = () => resolve(request.result)
    transaction.onabort = () => reject(transaction.error ?? request.error)
  })
}
export type ModelFile = { sha256: string; size: number }

async function verified(bytes: Uint8Array<ArrayBuffer>, file: ModelFile) {
  if (bytes.length !== file.size) return false
  const hash = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes))
  return Array.from(hash, byte => byte.toString(16).padStart(2, '0')).join('') === file.sha256
}

export async function readModel(url: string, file: ModelFile, progress: (received: number) => void) {
  const cache = await openCache().catch(() => undefined)
  const hit: unknown = await (cache && useCache(cache, 'readonly', store => store.get(url)).catch(() => undefined))
  if (hit instanceof ArrayBuffer) {
    const bytes = new Uint8Array(hit)
    if (await verified(bytes, file)) {
      progress(file.size)
      cache?.close()
      return bytes
    }
    if (cache) await useCache(cache, 'readwrite', store => store.delete(url)).catch(() => undefined)
  }
  for (let attempt = 0; attempt < 2; attempt++) {
    try {
      const response = await fetch(url, { credentials: 'omit', cache: attempt ? 'reload' : 'default' })
      if (!response.ok || !response.body) throw new Error(`Модель недоступна (HTTP ${response.status})`)
      const bytes = new Uint8Array(file.size)
      const reader = response.body.getReader()
      let offset = 0
      try {
        for (;;) {
          const chunk = await reader.read()
          if (chunk.done) break
          if (offset + chunk.value.length > bytes.length) throw new Error('Неверный размер модели')
          bytes.set(chunk.value, offset)
          offset += chunk.value.length
          progress(offset)
        }
      } catch (error) {
        await reader.cancel().catch(() => undefined)
        throw error
      } finally {
        reader.releaseLock()
      }
      if (offset !== file.size || !await verified(bytes, file)) throw new Error('Модель повреждена')
      if (cache) await useCache(cache, 'readwrite', store => store.put(bytes.buffer, url)).catch(() => undefined)
      cache?.close()
      return bytes
    } catch (error) {
      if (attempt) {
        cache?.close()
        throw error
      }
      progress(0)
    }
  }
  throw new Error('Не удалось загрузить модель')
}
