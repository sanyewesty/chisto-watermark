import { createHash } from 'node:crypto'
import { readFile, writeFile } from 'node:fs/promises'

const detector = 'watermark-mnv3-v1.onnx'
const lama = 'lama_512_int8.onnx'
const lamaHash = 'cab19978adc306622fe37ef60d4a52103b99c98141d499c2a2366a7ed1255dbe'
const root = new URL('../public/models/', import.meta.url)
const digest = data => createHash('sha256').update(data).digest('hex')

if (process.argv.includes('--download')) {
  const target = new URL(lama, root)
  const cached = await readFile(target).catch(error => {
    if (error.code !== 'ENOENT') throw error
  })
  if (!cached || digest(cached) !== lamaHash) {
    const url = `https://huggingface.co/g-ronimo/lama/resolve/386a67cedf9b8bb4fe76798c10c8d77abc0a5cc8/${lama}`
    const response = await fetch(url)
    if (!response.ok) throw new Error(`LaMa download failed: HTTP ${response.status}`)
    const data = Buffer.from(await response.arrayBuffer())
    if (digest(data) !== lamaHash) throw new Error('Downloaded LaMa SHA-256 does not match the pinned export')
    await writeFile(target, data)
  }
}

const models = {}
for (const name of [detector, lama]) {
  const data = await readFile(new URL(name, root)).catch(error => {
    if (name === lama && error.code === 'ENOENT') throw new Error('LaMa weights missing. Run pnpm models:download.')
    throw error
  })
  models[name] = { size: data.length, sha256: digest(data) }
}
if (models[lama].sha256 !== lamaHash) {
  throw new Error('LaMa SHA-256 does not match the pinned export. Run pnpm models:download.')
}
await writeFile(new URL('manifest.json', root), JSON.stringify(models, null, 2) + '\n')
