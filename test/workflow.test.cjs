const { test } = require('node:test')
const assert = require('node:assert/strict')
const fs = require('node:fs')
const path = require('node:path')

test('PR verification has read-only permissions; publishing is a separate gated job', () => {
  const workflow = fs.readFileSync(path.join(__dirname, '../.github/workflows/deploy.yml'), 'utf8').replace(/\r\n/g, '\n')
  const build = workflow.match(/^  build-and-test:\n([\s\S]*?)(?=^  deploy:)/m)?.[1]
  assert.ok(build, 'separate build-and-test job is required')
  assert.match(build, /permissions:\n\s+contents: read/)
  assert.doesNotMatch(build, /contents: write/)
  const deploy = workflow.match(/^  deploy:\n([\s\S]*)/m)?.[1]
  assert.ok(deploy, 'separate deploy job is required')
  assert.match(deploy, /needs: build-and-test/)
  assert.match(deploy, /if: github\.event_name != 'pull_request' && github\.ref == 'refs\/heads\/source'/)
  assert.match(deploy, /permissions:\n\s+contents: write/)
})
