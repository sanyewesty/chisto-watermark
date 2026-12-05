import { useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { Brush, Download, FileImage, ImagePlus, LoaderCircle, RefreshCw, ShieldCheck, Sparkles, Trash2, UploadCloud, Undo2, X } from 'lucide-react'
import { createCleaner, type EditableMask } from './cleaner'
import { MaskEditor } from './mask-editor'
import './styles.css'

type Status = 'queued' | 'analyzing' | 'processing' | 'ready' | 'review' | 'error'
type Item = {
  id: string
  file: File
  url: string
  status: Status
  progress: number
  output?: Blob
  outputUrl?: string
  note?: string
  mask?: EditableMask
  manualQueued?: boolean
}
type Job = { item: Item; mask?: EditableMask }

const statusText: Record<Status, string> = {
  queued: 'В очереди',
  analyzing: 'Анализ',
  processing: 'Обработка',
  ready: 'Готово',
  review: 'Нужна проверка',
  error: 'Ошибка',
}

const terminal = new Set<Status>(['ready', 'review', 'error'])

async function droppedFiles(data: DataTransfer): Promise<File[]> {
  const entries = Array.from(data.items, item => item.webkitGetAsEntry?.()).filter(entry => entry != null)
  if (!entries.length) return Array.from(data.files)
  const files: File[] = []
  for (let i = 0; i < entries.length; i++) {
    const entry = entries[i]
    if (entry.isFile) {
      files.push(await new Promise<File>((resolve, reject) => (entry as FileSystemFileEntry).file(resolve, reject)))
    } else if (entry.isDirectory) {
      const reader = (entry as FileSystemDirectoryEntry).createReader()
      for (;;) {
        const batch = await new Promise<FileSystemEntry[]>((resolve, reject) => reader.readEntries(resolve, reject))
        if (!batch.length) break
        entries.push(...batch)
      }
    }
  }
  return files
}

function cleanedName(name: string, suffix = '') {
  const base = name.replace(/\.[^.]+$/, '').replace(/[\\/:*?"<>|\x00-\x1f]/g, '_')
  return `${base || 'image'}${suffix}_cleaned.png`
}

function download(blob: Blob, name: string) {
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = name
  document.body.append(link)
  link.click()
  link.remove()
  window.setTimeout(() => URL.revokeObjectURL(url), 60_000)
}

function App() {
  const [items, setItems] = useState<Item[]>([])
  const [isRunning, setIsRunning] = useState(false)
  const [isZipping, setIsZipping] = useState(false)
  const [threshold, setThreshold] = useState(.65)
  const [loading, setLoading] = useState<{ received: number; total: number }>()
  const [selectedId, setSelectedId] = useState<string>()
  const [editorId, setEditorId] = useState<string>()
  const [message, setMessage] = useState('')
  const [activeId, setActiveId] = useState<string>()
  const lock = useRef<'processing' | 'zip'>()
  const queue = useRef<Job[]>([])
  const manualJobs = useRef(new Set<string>())
  const drafts = useRef(new Map<string, EditableMask>())
  const outputUrls = useRef(new Map<string, string>())
  const nextId = useRef(0)
  const inputRef = useRef<HTMLInputElement>(null)
  const folderRef = useRef<HTMLInputElement | null>(null)
  const busy = isRunning || isZipping
  const selected = items.find(item => item.id === selectedId)
  const active = items.find(item => item.id === activeId)
  const finished = items.filter(item => terminal.has(item.status)).length
  const pending = items.filter(item => (item.status === 'queued' || item.status === 'error') && !item.manualQueued)
  const resultCount = items.filter(item => item.status === 'ready' && item.output).length
  const progress = items.length ? Math.round(items.reduce((sum, item) => sum + item.progress, 0) / items.length) : 0

  function update(id: string, changes: Partial<Item>) {
    setItems(previous => previous.map(item => item.id === id ? { ...item, ...changes } : item))
  }

  function replaceOutputUrl(id: string, output?: Blob) {
    const previous = outputUrls.current.get(id)
    if (previous) URL.revokeObjectURL(previous)
    if (!output) {
      outputUrls.current.delete(id)
      return undefined
    }
    const url = URL.createObjectURL(output)
    outputUrls.current.set(id, url)
    return url
  }

  function addFiles(files: FileList | File[]) {
    if (lock.current) return
    const input = Array.from(files)
    const accepted = input.filter(file => /^(image\/jpeg|image\/png|image\/webp)$/i.test(file.type)
      || ((!file.type || file.type === 'application/octet-stream') && /\.(jpe?g|png|webp)$/i.test(file.name)))
    const incoming: Item[] = accepted.map(file => ({
      id: String(nextId.current++),
      file,
      url: URL.createObjectURL(file),
      status: 'queued',
      progress: 0,
    }))
    setMessage(accepted.length === input.length ? '' : `Пропущено файлов с неподдерживаемым форматом: ${input.length - accepted.length}`)
    setItems(previous => [...previous, ...incoming])
    setSelectedId(previous => previous ?? incoming[0]?.id)
  }

  async function run(batch: Item[], editedMask?: EditableMask) {
    if (batch.length === 0 || lock.current === 'zip') return
    if (editedMask) {
      const item = batch[0]
      if (manualJobs.current.has(item.id)) return
      manualJobs.current.add(item.id)
      update(item.id, { manualQueued: true })
      queue.current = [{ item, mask: editedMask }, ...queue.current.filter(job => job.item.id !== item.id)]
    } else {
      if (lock.current) return
      queue.current = batch.map(item => ({ item }))
    }
    if (lock.current) return
    lock.current = 'processing'
    setMessage('')
    setIsRunning(true)
    const cleaner = createCleaner(threshold, (received, total) => setLoading(received < total ? { received, total } : undefined))
    const mobile = window.matchMedia('(pointer: coarse), (max-width: 800px)').matches
    const maxPixels = mobile ? 16_000_000 : 32_000_000
    try {
      while (queue.current.length) {
        const { item, mask } = queue.current.shift()!
        setActiveId(item.id)
        update(item.id, { status: mask ? 'processing' : 'analyzing', progress: 10, note: undefined })
        try {
          const progress = (value: number) => update(item.id, { status: 'processing', progress: value })
          const result = mask
            ? await cleaner.restore(item.file, maxPixels, mask, progress)
            : await cleaner.clean(item.file, maxPixels, progress)
          const note = result.output
            ? mask
              ? 'Восстановлено по исправленной маске.'
              : result.restricted
              ? 'Обработана подпись TikTok. Другие водяные знаки могли остаться.'
              : `Найдено областей: ${result.regions}. ${result.backend === 'webgpu' ? 'WebGPU' : 'WASM'}.`
            : result.restricted
              ? 'Маска могла задеть детали фотографии. Сохранён оригинал.'
              : 'Уверенной маски нет. Доступен оригинал.'
          const outputUrl = replaceOutputUrl(item.id, result.output)
          if (mask && result.output && drafts.current.get(item.id) === mask) drafts.current.delete(item.id)
          update(item.id, {
            output: result.output,
            outputUrl,
            mask: result.mask,
            note,
            status: result.uncertain ? 'review' : 'ready',
            progress: 100,
          })
        } catch (error) {
          setLoading(undefined)
          const note = error instanceof Error ? error.message : 'Не удалось обработать файл'
          setItems(previous => previous.map(current => current.id === item.id ? {
            ...current, status: mask && current.output ? 'ready' : 'error', progress: 100, note,
          } : current))
        } finally {
          if (mask) {
            manualJobs.current.delete(item.id)
            update(item.id, { manualQueued: false })
          }
        }
      }
    } finally {
      cleaner.dispose()
      setLoading(undefined)
      setActiveId(undefined)
      setIsRunning(false)
      lock.current = undefined
    }
  }

  async function downloadZip() {
    if (lock.current) return
    lock.current = 'zip'
    setIsZipping(true)
    setMessage('')
    try {
      const { BlobReader, BlobWriter, ZipWriter } = await import('@zip.js/zip.js/lib/zip-core-custom.js')
      const zip = new ZipWriter(new BlobWriter('application/zip'), { level: 0, useWebWorkers: false })
      const used = new Set<string>()
      for (const item of items) {
        if (item.status !== 'ready' || !item.output) continue
        let name = cleanedName(item.file.name)
        for (let count = 2; used.has(name.toLowerCase()); count++) {
          name = cleanedName(item.file.name, ` (${count})`)
        }
        used.add(name.toLowerCase())
        await zip.add(name, new BlobReader(item.output))
      }
      download(await zip.close(), 'images_cleaned.zip')
    } catch {
      setMessage('Не удалось собрать ZIP. Результаты можно скачать по одному.')
    } finally {
      setIsZipping(false)
      lock.current = undefined
    }
  }

  function reset(item: Item) {
    if (lock.current) return
    replaceOutputUrl(item.id)
    drafts.current.delete(item.id)
    update(item.id, { output: undefined, outputUrl: undefined, mask: undefined, status: 'queued', progress: 0, note: undefined })
  }

  function clearAll() {
    if (lock.current) return
    for (const item of items) {
      URL.revokeObjectURL(item.url)
      replaceOutputUrl(item.id)
    }
    drafts.current.clear()
    setItems([])
    setSelectedId(undefined)
    setEditorId(undefined)
    setMessage('')
  }

  return (
    <main className="app-shell">
      <header className="topbar">
        <div className="brand"><div className="brand-mark"><Sparkles size={18} /></div><div className="brand-name">Чисто</div></div>
        <div className="privacy-pill"><ShieldCheck size={16} /><span>Файлы остаются на устройстве</span></div>
      </header>
      <section className="hero">
        <div>
          <h1>Удаление <em>водяных знаков</em></h1>
          <p className="hero-copy">Загрузите изображения, запустите поиск и скачайте обработанные файлы одним ZIP-архивом.</p>
        </div>
        <p className="hero-note">Приложение автоматически ищет водяные знаки и восстанавливает отмеченные области. Браузер загружает модели при первой обработке и хранит их в кеше.</p>
      </section>
      <section className="workspace" aria-label="Обработка изображений">
        <div className="control-row">
          <div className="dropzone" onDragOver={event => event.preventDefault()} onDrop={event => {
            event.preventDefault()
            if (!lock.current) void droppedFiles(event.dataTransfer).then(addFiles, () => setMessage('Не удалось прочитать папку'))
          }}>
            <input ref={inputRef} type="file" aria-label="Изображения для обработки" accept=".jpg,.jpeg,.png,.webp,image/jpeg,image/png,image/webp" multiple hidden disabled={busy} onChange={event => {
              if (event.currentTarget.files) addFiles(event.currentTarget.files)
              event.currentTarget.value = ''
            }} />
            <input ref={element => { folderRef.current = element; element?.setAttribute('webkitdirectory', '') }}
              type="file" aria-label="Папка изображений" multiple hidden disabled={busy} onChange={event => {
                if (event.currentTarget.files) addFiles(event.currentTarget.files)
                event.currentTarget.value = ''
              }} />
            <div className="drop-icon"><UploadCloud size={24} /></div>
            <div><strong>Перетащите изображения сюда</strong><span>JPG, JPEG, PNG, WEBP</span></div>
            <button type="button" className="secondary" disabled={busy} onClick={() => inputRef.current?.click()}><ImagePlus size={16} /> Выбрать файлы</button>
            <button type="button" className="secondary folder-button" disabled={busy} onClick={() => folderRef.current?.click()}>Выбрать папку</button>
          </div>
          <button type="button" className="primary" disabled={!pending.length || busy} onClick={() => void run(pending)}>
            {isRunning ? <LoaderCircle className="spin" size={18} /> : <Sparkles size={18} />}
            {isRunning ? 'Идёт обработка' : 'Найти и удалить'}
          </button>
        </div>
        <label className="quality-option">
          <span>Порог уверенности {Math.round(threshold * 100)}%</span>
          <input type="range" min=".25" max=".85" step=".05" value={threshold} disabled={busy}
            onChange={event => setThreshold(event.currentTarget.valueAsNumber)} />
        </label>
        {loading && <div role="status">Загрузка модели <progress max={loading.total} value={loading.received} aria-label="Загрузка модели" /> {Math.floor(loading.received / loading.total * 100)}%</div>}
        {message && <p className="feedback" role="alert">{message}</p>}
        {items.length > 0 && <>
          <div className="batch-head">
            <div className="batch-progress">
              <strong>Обработано {finished} из {items.length}</strong>
              <progress max={100} value={progress} aria-label="Прогресс пакета" />
            </div>
            <div className="batch-actions">
              <button type="button" className="secondary" onClick={() => void downloadZip()} disabled={busy || resultCount === 0}>
                <Download size={16} /> {isZipping ? 'Собираю ZIP…' : `Скачать ZIP (${resultCount})`}
              </button>
              <button type="button" className="icon-btn" onClick={clearAll} disabled={busy} aria-label="Очистить список" title="Очистить список"><Trash2 size={17} /></button>
            </div>
          </div>
          <p className="sr-only" role="status">{active ? `${active.file.name}. ${statusText[active.status]} ${active.progress}%` : `Обработано ${finished} из ${items.length}`}</p>
          <div className="content-grid">
            <div className="file-list" aria-label="Файлы пакета">
              {items.map(item => <button key={item.id} type="button" className={`file-card ${selectedId === item.id ? 'active' : ''}`} aria-pressed={selectedId === item.id} onClick={() => setSelectedId(item.id)}>
                <span className="file-icon"><FileImage size={20} /></span>
                <span className="file-meta"><strong>{item.file.name}</strong><span>{Math.max(1, Math.round(item.file.size / 1024)).toLocaleString('ru')} КБ</span></span>
                <span className={`status status-${item.status}`}><span className="status-dot" />{item.manualQueued && item.id !== activeId ? 'Маска в очереди' : statusText[item.status]}{item.id === activeId ? ` · ${item.progress}%` : ''}</span>
              </button>)}
            </div>
            <div className="preview-panel">
              {selected ? <>
                <div className="preview-head">
                  <h2>{selected.file.name}</h2>
                  <button type="button" className="icon-btn" aria-label="Закрыть предпросмотр" onClick={() => setSelectedId(undefined)}><X size={17} /></button>
                </div>
                {editorId === selected.id ? <MaskEditor key={selected.id} url={selected.url}
                  initialMask={drafts.current.get(selected.id) ?? selected.mask} pending={isZipping || Boolean(selected.manualQueued)}
                  onChange={mask => drafts.current.set(selected.id, mask)} onClose={() => setEditorId(undefined)}
                  onApply={mask => { setEditorId(undefined); void run([selected], mask) }}
                /> : <div className="preview-stage">
                  <div className={`compare ${selected.outputUrl ? '' : 'single'}`}>
                    <div><span>Оригинал</span><img src={selected.url} alt="Оригинал" decoding="async" /></div>
                    {selected.outputUrl && <div><span>После обработки</span><img src={selected.outputUrl} alt="После обработки" decoding="async" /></div>}
                  </div>
                </div>}
                <div className="result-note">
                  <div className={`note-icon ${selected.status === 'review' || selected.status === 'error' ? 'warn' : ''}`}><FileImage size={16} /></div>
                  <div><strong>{statusText[selected.status]}</strong>{selected.note && <span>{selected.note}</span>}</div>
                </div>
                {editorId !== selected.id && <div className="preview-actions">
                  {selected.outputUrl && <>
                    {selected.status === 'ready' && <a className="secondary link-btn" href={selected.outputUrl} download={cleanedName(selected.file.name)}><Download size={16} /> Скачать PNG</a>}
                    <button className="secondary" type="button" disabled={busy} onClick={() => reset(selected)}><Undo2 size={16} /> Вернуть оригинал</button>
                  </>}
                  {terminal.has(selected.status) && <button className="secondary" type="button" disabled={busy} onClick={() => void run([selected])}><RefreshCw size={15} /> Повторить</button>}
                  <button className="secondary" type="button" onClick={() => setEditorId(selected.id)}><Brush size={16} /> Исправить маску</button>
                </div>}
              </> : <div className="empty-preview"><FileImage size={32} /><span>Выберите файл для просмотра</span></div>}
            </div>
          </div>
        </>}
      </section>
      <footer><span>Обрабатывайте изображения, которыми владеете или на которые получили разрешение.</span></footer>
    </main>
  )
}

createRoot(document.getElementById('root')!).render(<App />)
