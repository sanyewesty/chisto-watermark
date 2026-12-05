import type { BrowserContext } from '@playwright/test'
import { createHash } from 'node:crypto'
import { readFile } from 'node:fs/promises'

export async function useCandidateDetector(context: BrowserContext) {
  const candidate = process.env.CHISTO_DETECTOR_ONNX
  if (!candidate) return

  const weights = await readFile(candidate)
  const sha256 = createHash('sha256').update(weights).digest('hex')
  await context.route(/\/models\/watermark-mnv3-v1\.onnx\?v=/, route =>
    route.fulfill({ body: weights, contentType: 'application/octet-stream' }),
  )
  await context.route('**/models/manifest.json', async route => {
    const original = await route.fetch()
    const manifest = await original.json()
    manifest['watermark-mnv3-v1.onnx'] = { size: weights.length, sha256 }
    await route.fulfill({ json: manifest })
  })
  return sha256
}
