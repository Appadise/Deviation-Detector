import { execSync } from 'node:child_process'
import { copyFileSync, existsSync, mkdirSync, readdirSync, rmSync } from 'node:fs'
import { resolve } from 'node:path'

const root = resolve('.')
const distDir = resolve(root, 'dist')
const assetsDir = resolve(distDir, 'assets')
const indexFile = resolve(root, 'index.html')
const stylesFile = resolve(root, 'styles.css')
const tsconfigFile = resolve(root, 'tsconfig.json')

console.log('[FlowGuard Frontend] build started')
console.log(`[FlowGuard Frontend] root=${root}`)
console.log(`[FlowGuard Frontend] distDir=${distDir}`)
console.log(`[FlowGuard Frontend] assetsDir=${assetsDir}`)

rmSync(distDir, { recursive: true, force: true })
mkdirSync(assetsDir, { recursive: true })

console.log('[FlowGuard Frontend] running TypeScript compiler')
execSync(`npx tsc -p "${tsconfigFile}" --outDir "${assetsDir}"`, { stdio: 'inherit' })

if (!existsSync(indexFile)) {
  throw new Error('frontend/index.html is missing')
}

copyFileSync(indexFile, resolve(distDir, 'index.html'))

if (existsSync(stylesFile)) {
  copyFileSync(stylesFile, resolve(assetsDir, 'styles.css'))
}

const builtFiles = readdirSync(assetsDir)
console.log(`[FlowGuard Frontend] assets files=${JSON.stringify(builtFiles)}`)

const candidateFiles = [
  resolve(assetsDir, 'main.js'),
  resolve(assetsDir, 'src', 'main.js'),
  resolve(assetsDir, 'app.js')
]

let foundEntry = null
for (const file of candidateFiles) {
  if (existsSync(file)) {
    foundEntry = file
    break
  }
}

if (!foundEntry) {
  throw new Error(`No compiled frontend entry file found in ${assetsDir}`)
}

if (resolve(assetsDir, 'app.js') !== foundEntry) {
  copyFileSync(foundEntry, resolve(assetsDir, 'app.js'))
  console.log(`[FlowGuard Frontend] copied entry ${foundEntry} -> ${resolve(assetsDir, 'app.js')}`)
}

console.log('[FlowGuard Frontend] dist created successfully')
console.log(`[FlowGuard Frontend] dist=${distDir}`)