# 迁移记录 · 2026-11-25

> 把 `low-precision-fft` 从开发目录迁移到当前工作区，并在新位置重建、验证。
> 原始目录**未删除**，随时可回退（见 §7）。

---

## 1. 迁移概况

| 项 | 内容 |
|---|---|
| 迁移前（代码） | `D:\cc\low-precision-fft`（Git 仓库，310 个提交） |
| 迁移前（资料） | `D:\桌面\低精度fft`（任务书、论文分析、组会 PPT、参考文献） |
| 迁移后 | `D:\桌面\fft`（本目录，即工作区根） |
| 迁移方式 | 复制（非移动），保留完整 Git 历史 |
| 完成时间 | 2026-11-25 14:50 (UTC+8) |

两份来源的关系：`D:\cc\low-precision-fft` 是**代码仓库**，`D:\桌面\低精度fft` 是**项目文档**；任务书、申报书、参考文献 PDF 在两个地方各有一份（哈希一致），论文分析只在桌面那份里有。迁移时合并到同一目录。

---

## 2. 变更清单

### 2.1 复制进来的

| 内容 | 来源 | 去向 |
|---|---|---|
| 代码、测试、数据、文档、Git 历史 | `D:\cc\low-precision-fft` 全仓库 | 本目录根 |
| BCA 论文 5 轮分析（md + docx） | `D:\桌面\低精度fft\论文分析\` | `论文分析/`（新增目录） |

`论文分析\temp.docx` 与 `Block Circulant Adapter for LLMs.docx` 内容相同（同一份导出），**未复制**。

### 2.2 新写的

| 文件 | 作用 |
|---|---|
| `docs/PROJECT-SUMMARY.md` | 项目总结：背景、路线、实现、数据、完成度、问题、下一步 |
| `MIGRATION.md` | 本文件 |
| `scripts/migration_smoke.py` | 迁移后冒烟测试：三种精度路径 + SQNR 复现 + 计时 |
| `verification-logs/migration-2026-11-25-pytest.log` | 迁移后全量 pytest 输出 |
| `verification-logs/migration-2026-11-25-env.txt` | 迁移后环境快照 |

### 2.3 没有复制的（在新位置重新生成）

| 排除项 | 原因 |
|---|---|
| `__pycache__/`、`.pytest_cache/` | 缓存；且原目录的 `.pytest_cache` 本身有 Windows 权限异常 |
| `lowp_fft/_cufft_ext.cp314-win_amd64.pyd` | 编译产物，`.gitignore` 已忽略 → 重新编译 |
| `src/cuda/hello_fp16_fft.exe` | 同上 |
| `build/` | 同上 |

---

## 3. 新环境（同一台机器，环境未变）

| 组件 | 版本 |
|---|---|
| OS | Windows 11 |
| Python | 3.14.4（`C:\Python314`） |
| PyTorch | 2.11.0+cu128 |
| CUDA Toolkit | 13.3.33（`C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3`） |
| MSVC | Visual Studio BuildTools 18 / MSVC 14.50 |
| GPU / 驱动 | RTX 5070 Ti Laptop 12 GB / 621.14 |

---

## 4. 在新位置重建

```powershell
cd D:\桌面\fft

# 1) 编译 PyTorch CUDA 扩展（cufft_fp16.cu → lowp_fft/_cufft_ext.*.pyd）
python setup.py build_ext --inplace

# 2) 把可编辑安装指向新目录（旧指向会被卸载）
python -m pip install -e . --no-build-isolation --no-deps

# 3) 编译独立的 BFP FP8 CUDA 基准程序（test_bfp_cuda.py 会用到）
#    需要 MSVC 环境，最简单是从 VS 环境里调用
cmd /c "call ""C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat"" && nvcc -arch=sm_120 -O3 -o build\bfp_fft.exe src\cuda\bfp_fft.cu"
```

全部成功。**中文路径（`D:\桌面`）不影响 nvcc/MSVC 编译**——已实际验证，只是会多出一批 `C4819` 编码警告（见 §6）。

> `pip install` 需要写用户 site-packages，因此需要一次沙箱授权；`build_ext --inplace` 与 `nvcc` 只写工作区内的 `build/`、`lowp_fft/`。

---

## 5. 验证结果

### 5.1 全量测试

```
python -m pytest tests -q
→ 108 passed, 4 skipped, 2 xfailed (114 collected), ~30 s
```

| 项 | 迁移前（仓库记录） | 迁移后（本次） |
|---|---|---|
| passed | 94 | **108** |
| failed | 1（`test_exe_exists`：BFP exe 未编译） | **0** |
| skipped | 17（含 13 项因 exe 缺失） | 4（全部为 gradcheck 半精度噪声，属预期） |
| xfailed | 2（PlanCache 竞态，已知） | 2 |

差异原因：本次补编了 `build/bfp_fft.exe`，`test_bfp_cuda.py` 的 13 个用例与 `test_exe_exists` 从 skip/fail 变成 pass。

> 迁移当天下午完成 API 契约修复后又新增 31 个用例，总数变为 145（139 passed），见 §7；本表保留迁移当时的快照。

### 5.2 精度复现（N=1024, batch=8, FP64 参考）

| 模式 | 输出 dtype | SQNR (dB) | 仓库文档记录 |
|---|---|---|---|
| fp32 | complex64 | 134.92 | 135 左右 ✅ |
| fp16 | complex32 | 60.13 | 59.9–61.6 ✅ |
| bf16 | complex64 | 52.63 | 53.1 ✅ |
| fp8（1-D） | complex128 | 20.73 | 20.4–21.2 ✅ |
| fp8 roundtrip | complex128 | 16.88 | 文档 19.5（参考信号不同）⚠️ |

复现命令：`python scripts/migration_smoke.py`

---

## 6. 迁移后要注意的事

1. **源码编码**：`src/cuda/bfp_fft.cu`、`bfp_fft.h` 里有 UTF-8 全角符号（`—`、`───`），MSVC 在 GBK(936) 代码页下会报 `C4819` 警告。不影响结果（都在注释里），如要彻底消除：给 nvcc 加 `-Xcompiler /utf-8`，或把这些注释改成 ASCII。
2. **两个文件是 GBK 编码**：`data/sqn-fp16-stats.md`、`data/sqn-bf16-stats.md`；`verification-logs/README.md` 则是"二次编码"乱码（UTF-8 里存着 GBK 文本）。用 UTF-8 打开会花屏，建议统一转 UTF-8。
3. **可编辑安装已改指向**：现在任何目录 `import lowp_fft` 都会加载 `D:\桌面\fft\lowp_fft`。旧目录 `D:\cc\low-precision-fft` 不再被导入，若删除它不会影响环境。
4. **Git 远程未改**：仍保留 `github`（GitHub）与 `n2920`（内网 `lin@n2920:git-repos/...`）两个远程。如果本机已连不上 N2920，`git fetch` 会失败，可执行 `git remote remove n2920`（本地提交不受影响）。
5. **`.tmp/` 是本机构建临时目录**，已加入 `.gitignore`，可随时删除。
6. **fp8 路径已放宽**（迁移当天后续修复）：现在支持 batch / `n` / `dim`，返回 `complex64`；仍是 CPU 上的 NumPy 原型（约 0.1–0.25 s/次），长度必须为 2 的幂。详见 `docs/PROJECT-SUMMARY.md` 第 7、8 节。

---

## 7. 迁移当天的后续改动（2026-11-25 下午）

迁移验证通过后，紧接着做了 API 契约修复，仓库状态因此变化：

| 改动 | 文件 |
|---|---|
| 实数输入支持、fp8 返回 complex64、batch/`n`/`dim` 支持、非 2 的幂明确报错 | `lowp_fft/__init__.py` |
| 新增 31 个 API 契约测试 | `tests/test_api_contract.py` |
| 补 MIT 许可证 | `LICENSE` |
| 补 GitHub Actions CPU CI（Python 3.10 / 3.12 矩阵） | `.github/workflows/ci.yml` |
| 更正精度表 / 用法示例 / 测试数 | `README.md` |
| 更新 API 契约与返回 dtype | `DESIGN.md` |
| 台账状态校正（M7–M14）+ 新增 A1–A7、M15/M16、N5/N6 | `ISSUES.md` |

**测试结果**：145 个用例 → `139 passed, 4 skipped, 2 xfailed`（`verification-logs/migration-2026-11-25-pytest.log` 已更新）。

---

## 8. 回退方法

```powershell
# 1) 把可编辑安装指回旧目录（如果旧目录还在）
cd D:\cc\low-precision-fft
python -m pip install -e . --no-build-isolation --no-deps

# 2) 旧目录原样保留，代码、数据、Git 历史都在；本次迁移没有对旧目录做任何删除
```

本次迁移对来源目录是**只读**操作，唯一的环境改动是 §4 第 2 步重新指向可编辑安装。

---

*迁移执行者：DeepSeek Harness · 验证日志见 `verification-logs/migration-2026-11-25-*`*
