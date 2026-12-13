# 数据说明

`processed/` 是按酒款键整理的建模输入。 `chemical_model_matrix.csv` 保留 225 个建模字段，内标和派生总量已排除，原有空值留空。预测中的按秩变换、填补和标准化均在各开发折内估计。 `sensory_means.csv` 保存 40 项酒款级原量尺均分，`beer_metadata.csv` 对应细风格和品评人数，`schema.json` 对应感官规则与缺陷代理口径。带 `chemical` 标识的参考超值与品评代理标签各按自身口径解释。

`extra/zenodo_v5_raw_sensory.csv` 用于从逐人品评计算酒款均分。 `input_metadata/PANEL_ID_CROSSWALK.csv` 保存酒款键核对结果。数据作者为 Schreurs 等，原研究发表于 Nature Communications。 [研究论文](https://doi.org/10.1038/s41467-024-46346-0) · [Zenodo v5 数据与许可](https://zenodo.org/records/23765927)

`extra/followup_research_data.csv` 来自 Schreurs 等后续公开队列，用于问题一可比端点的外部排序分析。 [Zenodo v7 数据与许可](https://zenodo.org/records/23353985)

`input_metadata/BUNDLED_SHA256.json` 同时记录原始附件和已入包补充数据的文件指纹。原件从比赛公告获取，在 `src/prepare_workspace.py` 中用 `--official` 指定。 [复赛赛题来源](https://m.saikr.com/contest/notice_detail/51126)

