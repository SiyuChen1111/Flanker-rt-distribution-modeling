# 结果目录总览

这个目录用于查找文件和追溯迁移，不承载新的模型结果。

| 文件 | 用途 |
|---|---|
| [experiments.csv](experiments.csv) | 按研究问题整理的主要实验入口和状态 |
| [paths.csv](paths.csv) | 每个旧目录和旧文件对应的新位置 |
| [files.csv](files.csv) | 迁移后文件的大小与 SHA-256 哈希 |
| [content_changes.csv](content_changes.csv) | 因路径或中文导航更新而发生内容变化的文本文件 |
| [docs.csv](docs.csv) | 迁移前建立的 Markdown 文档分类清单 |
| [migration_report.md](migration_report.md) | 本次整理的数量核对结果 |

旧的详细技术索引完整保存在 [artifact_docs_index.md](../archive/legacy/artifact_docs_index.md)。它记录的是迁移前路径，阅读时应通过 `paths.csv` 查找新位置。

当前阅读入口以 [结果目录首页](../README.md) 为准。
