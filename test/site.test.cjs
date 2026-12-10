const { test } = require('node:test')
const assert = require('node:assert/strict')
const fs = require('node:fs')
const path = require('node:path')
const root = path.resolve(__dirname, '..')

test('generated home page uses the custom domain, not example.com', () => {
  const html = fs.readFileSync(path.join(root, 'public/index.html'), 'utf8')
  assert.match(html, /<link[^>]*rel=["']?canonical["']?[^>]*href=["']?https:\/\/tech\.touchsky\.site\//)
  assert.doesNotMatch(html, /https?:\/\/example\.com/)
})

test('deployment article, math markup and custom domain survive generation', () => {
  const article = fs.readFileSync(path.join(root, 'public/2026/03/01/deploy-blog-with-github-action/index.html'), 'utf8')
  assert.match(article, /Hexo 自动化部署/)
  const tensor = fs.readFileSync(path.join(root, 'public/2025/04/10/deeplearning-note-part2/index.html'), 'utf8')
  assert.match(tensor, /<span[^>]+class=["']?katex(?:["'\s>])/)
  assert.match(tensor, /<math\b/)
  assert.equal(fs.readFileSync(path.join(root, 'public/CNAME'), 'utf8').trim(), 'tech.touchsky.site')
})
