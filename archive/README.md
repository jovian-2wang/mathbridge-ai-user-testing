# 已删除旧代码的恢复记录

2026-11-30 以 `b1f0dd7363e12e5f530ef82f5ec37681f09ec55a` 为基线重新检查：`app.py` 可达 68 个 Python 模块；非归档 Python 模块没有导入 `archive`，实际入口、条件导入、动态引用、测试、脚本和 Actions 也没有使用这些旧路径。

按本次清理请求，已删除 `unused/` 下 19 个旧模块、5 个归档包初始化文件和 `legacy_migration/` 下 2 个旧迁移脚本，共 26 个文件、10,289 行。清单和每份源文件哈希见 [cleanup-audit.json](../docs/handover/cleanup-audit.json)。这些实现仍可从 Git 历史恢复，没有改写历史。

在新分支恢复一个具体文件，例如旧 Hint Agent：

```sh
git restore --source=b1f0dd7363e12e5f530ef82f5ec37681f09ec55a -- archive/unused/hints/hint_agent.py
```

`docs/code-layout.json` 中指向这些路径的记录属于 2026-11-23 的历史搬迁清单。当前调用关系以 [PROJECT_HANDOVER.md](../docs/PROJECT_HANDOVER.md) 为准。
