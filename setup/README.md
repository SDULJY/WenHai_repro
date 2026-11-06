# WenHai 第一步：官方文件与环境

已完成官方九个文件下载、独立环境配置及 GPU 模型加载验证。未执行预报。

## 使用环境

```bash
cd /root/autodl-tmp/WenHai
source envs/wenhai/bin/activate
```

必须在项目根目录运行原始推理脚本，因为权重、掩码和归一化参数使用相对路径。

环境位置：`/root/autodl-tmp/WenHai/envs/wenhai`。官方环境包经过 `gzip -t` 检查、解压和 `conda-unpack` 路径修复。没有修改 base 环境或系统 CUDA。

主要版本：Python 3.10.14、CUDA toolkit 11.8.0、cuDNN 8.9.7.29、ONNX Runtime 1.18.1、NumPy 1.26.4、AeroBulk 0.4.0、MetPy 1.6.2、xarray 2024.7.0。

官方包自带 NumPy 2.1.0，与 AeroBulk 二进制包要求的 NumPy <2 不兼容。经过依赖求解后，仅将 NumPy 调整为 1.26.4 并添加 AeroBulk 0.4.0；其余 Conda 包保持不变。两个安装包的 SHA256 已与 conda-forge 元数据核对，包文件保留于本目录。

## 验证结果与重新检查

```bash
python setup/verify_setup.py
sha256sum -c setup/SHA256SUMS
```

验收内容：

- 九个文件总计 5,680,438,360 字节，与官方目录文件大小逐一匹配。
- NumPy 参数可读取，93 个海洋通道和 8 个通量通道的范围有效。
- 初始场、10 天驱动和海陆掩码的形状及实际经纬度一致。
- MetPy 湿度换算和 AeroBulk `noskin_np` 小数组计算输出有限数值。
- 官方 ONNX 模型成功加载，首选后端为 `CUDAExecutionProvider`。
- 模型输入为 float16：`[1,93,2041,4320]` 和 `[1,8,2041,4320]`。

这只证明依赖、文件结构与 GPU 模型加载可用；完整预报的显存峰值和数值结果仍需下一步单日运行验证。

`SHA256SUMS` 是本次下载后的本地完整性基准，不是作者发布的校验值。`verification.json` 和 `verification.log` 保存验收结果；`conda-packages.json`、`python-packages.json` 保存环境清单。

## 样例注意事项

大气样例通过 `lat/lon` 保存实际经纬度，`latitude/longitude` 是整数索引。海洋初始场标记为 2019-01-01 12:00，大气日平均标记为每天 11:00；按日期对齐，未修改原始数据。

原始 `inference.py` 和 `README.md` 未改动。网盘附带代码另存于 `setup/official_reference/`；其推理输入比仓库版本多一处 `.clip(0,1)`，本步骤未采用该改动。

官方来源：https://drive.google.com/drive/folders/1YqxIg23Glmb80A4FVG2Ee6_8T2cLXBTH

`official-files.json` 记录文件 ID 和官方大小。`download_official.py` 是可续传下载工具，需要额外的 `gdown` 和 `requests`；本次下载工具安装在临时独立环境 `/tmp/wenhai-download-tools`，没有加入模型环境。模型、样例、环境目录与下载中间文件已加入 Git 忽略规则。

第二步（官方样例单日推理）已于 2026-11-05 完成，记录见 `step2_1day/README.md`；第三步（10 天推理与首日一致性）记录见 `step3_10day/README.md`；第四步（GLORYS 真值检验）记录见 `step4_eval/REPORT.md`。
