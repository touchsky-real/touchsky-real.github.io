# 博客构建与自动部署

参考：https://tech.touchsky.site/2026/03/01/deploy-blog-with-github-action/

## 分支与环境

- `source` 保存源码；GitHub Actions 生成 `public/` 后发布至 `main`。
- Node.js 使用 `.nvmrc` 中的 26.15.0（从官方发布索引核对的 LTS）；不依赖本机全局 Hexo。
- 开发工具优先用 Scoop 安装；项目依赖使用 npm，提交 `package-lock.json`。
- `public/`、`node_modules/`、`db.json` 不提交。自定义域名保留为 `tech.touchsky.site`。

## 本地验证

```sh
npm ci
npm run clean
npm run build
npm test
```

测试覆盖首页 canonical URL、文章生成、数学标记和 CNAME。源码原先 `url: http://example.com` 会生成错误 canonical/分享链接，现已修正为真实 HTTPS 域名。

## GitHub 配置（需仓库管理员核对）

1. Settings → Actions → General 允许工作流写入仓库。
2. Settings → Pages 选择从 `main` 分支根目录发布，保留自定义域名。
3. 推送 `source` 将构建并发布；PR 仅构建测试，不发布。手动运行也仅允许 `source` 发布。
4. 日常不运行 `hexo deploy`：只推送源码，让 Actions 发布生成文件。

当前工作流使用已核对存在的 checkout/setup-node v7 和 actions-gh-pages v4，安装采用 `npm ci`；开启完整历史、递归子模块、依赖缓存和并发取消。

## 依赖升级与已知风险

所有直接依赖已按 npm `latest` 稳定版本核对；重点为 Hexo 8.1.2、Butterfly 5.7.3、NexT 8.29.1、KaTeX 0.19.1。锁文件重新安装及构建验证，不使用 `--force` 或 `--legacy-peer-deps`。

`npm audit fix` 已应用非破坏性修复，但上游旧插件的传递依赖仍存在漏洞（最后一次审计：47 项，含 2 critical、18 high）。主要涉及 `hexo-all-minifier` 的旧图片优化工具链，以及 Markdown/数学渲染插件。直接依赖最新不代表传递依赖无漏洞。未使用 `npm audit fix --force`：npm 建议将部分插件降级，既不符合最新版要求也不能证明兼容。替换这些插件需要单独的渲染、图片压缩和数学公式回归验证。

构建还存在旧 CSS 压缩器对 `scrollbar-color` 的警告，不能宣称完全无警告。线上部署尚未触发，本地通过不代表 GitHub Pages 设置已验证。
