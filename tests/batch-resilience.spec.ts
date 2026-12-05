import { expect, test } from '@playwright/test'
import { readFile } from 'node:fs/promises'
import JSZip from 'jszip'

test('active worker progress can extend a job beyond four minutes and Unicode ZIP names are retained', async ({ page }) => {
  await page.addInitScript(() => {
    class TestWorker {
      onmessage?: (event: MessageEvent) => void

      postMessage(input: { rgba: Uint8ClampedArray }) {
        window.addEventListener('test-progress', () => this.reply({ kind: 'progress', progress: 50 }), { once: true })
        window.addEventListener('test-done', () => this.reply({
          kind: 'done', rgba: input.rgba, regions: 1, uncertain: false, restricted: false, backend: 'wasm',
        }), { once: true })
        this.reply({ kind: 'progress', progress: 35 })
      }

      reply(data: object) {
        this.onmessage?.(new MessageEvent('message', { data }))
      }

      terminate() {}
    }

    Object.defineProperty(window, 'Worker', { value: TestWorker })
  })
  await page.clock.install()
  await page.goto('/watermark/')
  await expect(page.getByRole('slider')).toHaveCount(0)
  const buffer = await readFile(new URL('./fixtures/logo-50-marked.png', import.meta.url))
  const image = { name: 'Файл.png', mimeType: 'image/png', buffer }
  await page.getByLabel('Изображения для обработки', { exact: true }).setInputFiles([image, image])
  await page.getByRole('button', { name: 'Найти и удалить' }).click()
  await expect(page.getByRole('status')).toContainText('35%')
  await page.clock.fastForward(210_000)
  await page.evaluate(() => window.dispatchEvent(new Event('test-progress')))
  await expect(page.getByRole('status')).toContainText('50%')
  await page.clock.fastForward(45_000)
  await expect(page.getByRole('status')).toContainText('50%')
  await page.evaluate(() => window.dispatchEvent(new Event('test-done')))
  await expect(page.getByRole('status')).toContainText('35%')
  await page.evaluate(() => window.dispatchEvent(new Event('test-done')))
  await expect(page.getByText('Обработано 2 из 2', { exact: true }).first()).toBeVisible()

  await page.evaluate(() => {
    const wholeBlob = Blob.prototype.arrayBuffer
    Blob.prototype.arrayBuffer = function () {
      if (this.type === 'image/png') throw new Error('ZIP read a complete PNG into memory')
      return wholeBlob.call(this)
    }
  })
  const pending = page.waitForEvent('download')
  await page.getByRole('button', { name: 'Скачать ZIP (2)' }).click()
  const zip = await JSZip.loadAsync(await readFile(await (await pending).path()), { checkCRC32: true })
  expect(Object.keys(zip.files)).toEqual(['Файл_cleaned.png', 'Файл (2)_cleaned.png'])
})
